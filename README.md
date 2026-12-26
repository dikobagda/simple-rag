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
        │   User Question      │─────▶│   Retriever (top-k=4)      │
        └──────────────────────┘      └────────────────────────────┘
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
| Vector Store | `FAISS` | Stores chunk embeddings for fast similarity search |
| Retriever | FAISS retriever (top-k=4) | Finds the most relevant chunks for a question |
| Prompt | `ChatPromptTemplate` | Combines retrieved context with the user question |
| LLM | NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` | Generates the final answer grounded in context |
| RAG Chain | LangChain LCEL | Wires retriever → prompt → LLM → output parser |

### Why TF-IDF Embeddings?

NVIDIA's embedding API models are not available on all accounts (returning 404/410 errors). The system uses local scikit-learn TF-IDF embeddings for retrieval while still using NVIDIA Nemotron as the LLM for generation.

## Features

- Loads a PDF from a hardcoded URL (`https://arxiv.org/pdf/2408.09869` — the Docling paper)
- Splits text into overlapping chunks
- Embeds chunks and stores them in a **FAISS** vector store
- Answers questions using **NVIDIA Nemotron** LLM via RAG
- Interactive CLI: type questions at the `>` prompt

## Project Structure

```
t-rags/
├── main.py      # RAG system entry point
├── requirements.txt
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

### Example session

```
Loaded 9 pages from https://arxiv.org/pdf/2408.09869
Split into 58 chunks
Vector store built successfully

RAG system ready. Ask questions about the paper.
Type 'exit' to quit.

> What is the main contribution of this paper?

Based on the provided context, the paper introduces Docling, an open-source
document conversion framework released under the MIT license. Its central
contribution is a fully customizable model pipeline...

> What models are evaluated in the paper?

The paper evaluates Mask R-CNN, Faster R-CNN, and Yolov5x on the DocLayNet
dataset using mean average precision (mAP@0.5–0.95).

> exit
```

Type `exit` or `quit` to stop. Press `Ctrl-C` or `Ctrl-D` to interrupt.

## How It Works

| Component | Technology |
|-----------|-----------|
| PDF Loader | `PyPDFLoader` |
| Text Splitting | `RecursiveCharacterTextSplitter` |
| Embeddings | Custom `TfidfEmbeddings` (scikit-learn TF-IDF) |
| Vector Store | `FAISS` |
| LLM | NVIDIA `nvidia/nemotron-3.5-super-vl-120b-a12b` via `ChatNVIDIA` |
| RAG Chain | LangChain LCEL (`retriever → prompt → LLM → parser`) |

### Why TF-IDF embeddings?

NVIDIA's embedding API models are not available on all accounts (returning 404/410 errors). The system falls back to local scikit-learn TF-IDF embeddings for retrieval while still using NVIDIA Nemotron as the LLM for generation.

## Requirements

- Python 3.10+
- NVIDIA API key (for the LLM)
- Internet access (to download the PDF and call NVIDIA API)

## Notes

- The PDF URL is hardcoded in `main.py` as `PDF_URL`. Edit this constant to change the source document.
- The LLM model is `nvidia/nemotron-3.5-super-vl-120b-a12b`. You can change it in `build_rag_chain()`.

## License

MIT
