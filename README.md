# RAG-Based Document Q&A System

## Problem Statement
Large documents like research papers, reports, and manuals are difficult to query efficiently.
This project builds a Retrieval-Augmented Generation (RAG) pipeline that allows users to ask
natural language questions about any PDF document and get accurate, context-grounded answers
— without hallucination.

## Tech Stack
Python | LangChain | Groq API (LLaMA 3.1) | FAISS | HuggingFace Embeddings | PyPDF

## Architecture
```
PDF Document
     ↓
PDF Loader (PyPDF)
     ↓
Text Chunking (RecursiveCharacterTextSplitter — 500 chars, 50 overlap)
     ↓
Embeddings (all-MiniLM-L6-v2 — HuggingFace, free, local)
     ↓
Vector Store (FAISS — local index)
     ↓
Retriever (top-8 similarity search)
     ↓
LLM (LLaMA 3.1 8B via Groq API)
     ↓
Answer
```

## Results
- Document: Astrophysics research paper (17 pages, 162 chunks)
- 5 evaluation questions tested
- Pipeline correctly answered questions on system purpose, edge computing usage,
  and key findings
- Unanswerable questions handled gracefully with "I don't have enough information"

## How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Add your Groq API key to .env file
GROQ_API_KEY=your_key_here

# Launch Jupyter
jupyter notebook notebooks/rag_pipeline.ipynb
```

## Project Structure
```
rag-document-qa/
├── data/
│   ├── your_document.pdf
│   └── faiss_index/
├── notebooks/
│   └── rag_pipeline.ipynb
├── results/
│   └── evaluation_results.json
├── .gitignore
├── requirements.txt
└── README.md
```

## Key Concepts Demonstrated
- Retrieval-Augmented Generation (RAG) pipeline end-to-end
- Document chunking and overlap strategy
- Free local embeddings with HuggingFace sentence-transformers
- FAISS vector store for fast similarity search
- LLM integration via Groq API (LLaMA 3.1)
- Graceful handling of unanswerable questions
