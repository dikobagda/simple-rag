import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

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


def build_vectorstore(chunks):
    embeddings = TfidfEmbeddings()
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    vectorstore = FAISS.from_texts(texts, embeddings, metadatas=metadatas)
    print("Vector store built successfully")
    return vectorstore


def build_rag_chain(vectorstore):
    llm = ChatNVIDIA(model="nvidia/nemotron-3.5-super-vl-120b-a12b")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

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
    rag_chain = build_rag_chain(vectorstore)

    print("\nRAG system ready. Ask questions about the paper.")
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
