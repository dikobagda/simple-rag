# t-rags — Simple NVIDIA RAG System

A minimal Retrieval-Augmented Generation (RAG) system that uses **NVIDIA Nemotron** as the LLM with a hardcoded arXiv PDF as the source document.

## Overview

t-rags implements a standard RAG pipeline: a PDF document is loaded, split into chunks, embedded into vectors, stored in a vector database, and retrieved at query time to ground an NVIDIA LLM's answers in the source text.

### Data Flow

```
PDF Source (arXiv) → PyPDFLoader → Text Chunks → TF-IDF Embeddings → FAISS Vector Store
                                                                            ↑
                                                                           Query
                                                                            ↓
NVIDIA Nemotron LLM ← Prompt (Context + Question) ← Retriever (Top-k chunks)
```

### Architecture Diagram

```text
┌─────────────────┐      ┌──────────────────┐      ┌─────────────────────┐
│   arXiv PDF     │─────▶│   PyPDFLoader    │─────▶│   Text Chunks       │
│  (hardcoded)    │      │   (PyPDF2)       │      │  58 chunks × 1000   │
└─────────────────┘      └──────────────────┘      │   chars + 100 ovl   │
                                                   └──────────┬──────────┘
                                                              │
                                                              ▼
                                                   ┌─────────────────────┐
                                                   │  TF-IDF Embeddings  │
                                                   │   (scikit-learn)    │
                                                   └──────────┬──────────┘
                                                              │
                                                              ▼
                                                   ┌─────────────────────┐
                                                   │   FAISS Vector      │
                                                   │     Store (index)   │
                                                   └──────────┬──────────┘
                                                              │
                  ┌───────────────────────────────────────────┘
                  │
                  ▼
        ┌──────────────────────┐      ┌────────────────────────────┐
        │   User Question      │─────▶│   Hybrid Retriever         │
        └──────────────────────┘      │   (BaseRetriever)          │
                                      │   ├─▶ Dense: FAISS (k=4)   │
                                      │   ├─▶ Sparse: BM25 (k=4)   │
                                      │   └─▶ Fuse: RRF (top-k=4)  │
                                      └──────────┬─────────────────┘
                                                 │
                                                 ▼
                                    ┌─────────────────────┐
                                    │   Prompt Template   │
                                    │ (Context + Question)│
                                    └──────────┬──────────┘
                                               │
                                               ▼
                                    ┌─────────────────────┐
                                    │   NVIDIA Nemotron   │
                                    │   LLM (ChatNVIDIA)  │
                                    └──────────┬──────────┘
                                               │
                                               ▼
                                    ┌─────────────────────┐
                                    │   Final Answer      │
                                    │  (StrOutputParser)  │
                                    └─────────────────────┘
```

### Key Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| PDF Loader | `PyPDFLoader` | Loads text from the arXiv PDF URL |
| Text Splitting | `RecursiveCharacterTextSplitter` | Splits pages into 1000-char chunks with 100-char overlap |
| Embeddings | Custom `TfidfEmbeddings` (scikit-learn) | Converts text chunks into numerical vectors |
| Vector Store | `FAISS` | Dense vector similarity search |
| Sparse Index | `BM25` (custom, numpy) | Keyword-based sparse retrieval |
| Fusion | `Reciprocal Rank Fusion (RRF)` | Combines dense + sparse ranked results |
| Retriever | `HybridRetriever` (BaseRetriever) | Dense + sparse → RRF → top-k chunks |
| Prompt | `ChatPromptTemplate` | Combines retrieved context with the user question |
| LLM | NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` | Generates the final answer grounded in context |
| RAG Chain | LangChain LCEL | Wires retriever → prompt → LLM → output parser |

### Hybrid Retrieval Architecture

The system uses **hybrid search** — combining two retrieval strategies and fusing them with Reciprocal Rank Fusion:

1. **Dense retrieval** — FAISS similarity search over TF-IDF embeddings (captures semantic meaning)
2. **Sparse retrieval** — BM25 keyword search over raw text (captures exact term matches)
3. **RRF fusion** — For each document, score = Σ 1 / (k + rank) across both systems; top-k results are passed to the LLM

This improves recall over either method alone: dense finds semantically related chunks, while sparse finds chunks containing exact query terms.

### Why TF-IDF Embeddings?

NVIDIA's embedding API models are not available on all accounts (returning 404/410 errors). The system uses local scikit-learn TF-IDF embeddings for dense retrieval while still using NVIDIA Nemotron as the LLM for generation.

## Features

- Loads a PDF from a hardcoded URL (`https://arxiv.org/pdf/2408.09869` — the Docling paper)
- Splits text into overlapping chunks
- **Hybrid retrieval**: dense FAISS + sparse BM25 fused with Reciprocal Rank Fusion
- Answers questions using **NVIDIA Nemotron** LLM via RAG
- Interactive CLI: type questions at the `>` prompt

## Project Structure

```
t-rags/
├── main.py      # RAG system entry point
├── requirements.txt
├── .gitignore   # Excludes __pycache__, .env, etc.
└── README.md
```

## Installation

1. Clone or navigate to the project directory:
   ```bash
   cd /Users/dikobagda/Development/t-rags
   ```

2. Install dependencies:
   ```bash
   pip3 install -r requirements.txt
   ```

3. Set your NVIDIA API key:
   ```bash
   export NVIDIA_API_KEY="your-nvidia-api-key"
   ```
   Get a free API key at: https://build.nvidia.com/

## Usage

Run the interactive RAG system:

```bash
python3 main.py
```

### Configuration

Edit constants in `main.py` to customize behavior:

| Constant | Default | Description |
|----------|---------|-------------|
| `PDF_URL` | `https://arxiv.org/pdf/2408.09869` | Source PDF URL |
| `chunk_size` | `1000` | Characters per text chunk |
| `chunk_overlap` | `100` | Overlap between adjacent chunks |
| `dense_k` / `sparse_k` | `4` | Top-k results from each retriever |
| `top_k` | `4` | Final chunks passed to the LLM after RRF |
| `rrf_k` | `60` | RRF smoothing constant |
| LLM model | `nvidia/nemotron-3.5-super-vl-120b-a12b` | NVIDIA chat model |

### Example session

```
Loaded 9 pages from https://arxiv.org/pdf/2408.09869
Split into 58 chunks
Dense vector store (FAISS) built successfully
Sparse index (BM25) built successfully

Hybrid RAG system ready (dense FAISS + sparse BM25 + RRF).
Ask questions about the paper.
Type 'exit' to quit.

> What is the main contribution of this paper?

Based on the provided context, the paper introduces **Docling**, an open-source
document conversion toolkit featuring a fully customizable model pipeline. Users
can subclass the abstract `BaseModelPipeline` class (or clone the default
pipeline) to fully customize the chain of models, add or replace models, and
introduce additional pipeline configuration parameters.

> What models are evaluated in the paper?

The paper evaluates Mask R-CNN, Faster R-CNN, and Yolov5x on the DocLayNet
dataset using mean average precision (mAP@0.5–0.95).

> exit
```

Type `exit` or `quit` to stop. Press `Ctrl-C` or `Ctrl-D` to interrupt.

## Requirements

- Python 3.10+
- NVIDIA API key (for the LLM)
- Internet access (to download the PDF and call NVIDIA API)

## Notes

- The PDF URL is hardcoded in `main.py` as `PDF_URL`. Edit this constant to change the source document.
- The LLM model is `nvidia/nemotron-3.5-super-vl-120b-a12b`. You can change it in `build_rag_chain()`.
- Never commit your `NVIDIA_API_KEY` to version control. Set it as an environment variable only.

## Troubleshooting

| Issue | Cause | Fix |
|-------|-------|-----|
| `NVIDIA_API_KEY` warning | API key not set | `export NVIDIA_API_KEY=your-key` |
| `ModuleNotFoundError` | Missing dependencies | `pip3 install -r requirements.txt` |
| LLM returns generic answer | Poor retrieval | Increase `dense_k`/`sparse_k` or check PDF text extraction |
| Slow first run | Model download / warmup | Subsequent runs are faster |

## License

MIT
