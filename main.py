import os
import re
from collections import defaultdict

import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from sklearn.feature_extraction.text import TfidfVectorizer

PDF_URL = "https://arxiv.org/pdf/2408.09869"


class TfidfEmbeddings(Embeddings):
    def __init__(self):
        self.vectorizer = TfidfVectorizer()
        self._fitted = False

    def _fit(self, texts):
        if not self._fitted:
            self.vectorizer.fit(texts)
            self._fitted = True

    def embed_documents(self, texts):
        self._fit(texts)
        return self.vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text):
        self._fit([text])
        return self.vectorizer.transform([text]).toarray()[0].tolist()


def load_pdf(url: str):
    loader = PyPDFLoader(url)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from {url}")
    return documents


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks


class BM25:
    """BM25 sparse retrieval implemented from scratch with numpy."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = documents
        self.n = len(documents)
        self.avgdl = 0.0
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []
        self.term_index = defaultdict(set)
        self._build()

    def _tokenize(self, text):
        return re.findall(r"\w+", text.lower())

    def _build(self):
        df = defaultdict(int)
        self.doc_len = []
        self.doc_freqs = []

        for doc in self.documents:
            tokens = self._tokenize(doc.page_content if hasattr(doc, "page_content") else str(doc))
            self.doc_len.append(len(tokens))
            freqs = defaultdict(int)
            for t in tokens:
                freqs[t] += 1
            self.doc_freqs.append(freqs)
            for t in freqs:
                df[t] += 1
                self.term_index[t].add(len(self.doc_freqs) - 1)

        self.avgdl = sum(self.doc_len) / max(self.n, 1)

        for t, dft in df.items():
            self.idf[t] = np.log((self.n - dft + 0.5) / (dft + 0.5) + 1.0)

    def search(self, query, top_k=10):
        tokens = self._tokenize(query)
        scores = np.zeros(self.n)
        for t in tokens:
            if t not in self.idf:
                continue
            idf = self.idf[t]
            for i, freqs in enumerate(self.doc_freqs):
                freq = freqs.get(t, 0)
                if freq == 0:
                    continue
                dl = self.doc_len[i]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[i] += idf * (freq * (self.k1 + 1)) / denom

        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((int(idx), float(scores[idx])))
        return results


def build_vectorstore(chunks):
    embeddings = TfidfEmbeddings()
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    vectorstore = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    print("Dense vector store (FAISS) built successfully")
    return vectorstore


def build_bm25(chunks):
    bm25 = BM25(chunks)
    print("Sparse index (BM25) built successfully")
    return bm25


def reciprocal_rank_fusion(dense_results, sparse_results, k=60, top_k=4):
    """Fuse dense and sparse ranked results using Reciprocal Rank Fusion."""
    fused = defaultdict(float)
    rank_maps = {}

    for rank, (doc_idx, score) in enumerate(dense_results, start=1):
        fused[doc_idx] += 1.0 / (k + rank)
        rank_maps[doc_idx] = doc_idx

    for rank, (doc_idx, score) in enumerate(sparse_results, start=1):
        fused[doc_idx] += 1.0 / (k + rank)
        rank_maps[doc_idx] = doc_idx

    ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [(doc_idx, score) for doc_idx, score in ranked]


class HybridRetriever(BaseRetriever):
    chunks: list
    vectorstore: object
    bm25: object
    dense_k: int = 4
    sparse_k: int = 4
    top_k: int = 4
    rrf_k: int = 60

    def _find_chunk_index(self, text):
        for i, c in enumerate(self.chunks):
            if c.page_content == text:
                return i
        return None

    def _dense_search(self, query):
        docs = self.vectorstore.similarity_search_with_score(query, k=self.dense_k)
        results = []
        for doc, score in docs:
            idx = self._find_chunk_index(doc.page_content)
            if idx is not None:
                results.append((idx, float(score)))
        return results

    def _sparse_search(self, query):
        return self.bm25.search(query, top_k=self.sparse_k)

    def _get_relevant_documents(self, query):
        dense_results = self._dense_search(query)
        sparse_results = self._sparse_search(query)
        fused = reciprocal_rank_fusion(
            dense_results, sparse_results, k=self.rrf_k, top_k=self.top_k
        )
        return [self.chunks[idx] for idx, _ in fused]


def build_rag_chain(chunks, vectorstore, bm25):
    llm = ChatNVIDIA(model="nvidia/nemotron-3.5-super-vl-120b-a12b")
    retriever = HybridRetriever(
        chunks=chunks,
        vectorstore=vectorstore,
        bm25=bm25,
        dense_k=4,
        sparse_k=4,
        top_k=4,
        rrf_k=60,
    )

    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the context below.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}\n"
    )

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain


def main():
    if not os.environ.get("NVIDIA_API_KEY"):
        print("WARNING: NVIDIA_API_KEY environment variable is not set.")
        print("Get one at: https://build.nvidia.com/")
        print("Set it with: export NVIDIA_API_KEY=your-key")
        return

    documents = load_pdf(PDF_URL)
    chunks = split_documents(documents)
    vectorstore = build_vectorstore(chunks)
    bm25 = build_bm25(chunks)
    rag_chain = build_rag_chain(chunks, vectorstore, bm25)

    print("\nHybrid RAG system ready (dense FAISS + sparse BM25 + RRF).")
    print("Ask questions about the paper.")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if question.lower() in ("exit", "quit"):
            break
        if not question:
            continue

        result = rag_chain.invoke(question)
        print(f"\n{result}\n")


if __name__ == "__main__":
    main()
