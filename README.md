# 📚 RAG-Powered Study Assistant

A Retrieval-Augmented Generation (RAG) system that lets students 
upload study materials (PDFs) and ask questions with AI-powered answers 
grounded in their actual documents.

## Architecture
PDF Upload → Text Extraction → Chunking → Embedding (HuggingFace)
→ FAISS Vector Store → Similarity Search → LLM (GPT-3.5)
→ Grounded Answer + Source Citations

text


## Features
- Upload multiple PDFs as knowledge base
- Semantic search using FAISS + sentence-transformers
- Grounded answers with source document citations
- Streamlit web interface
- Persistent vector store (no re-processing needed)

## Setup
pip install -r requirements.txt
streamlit run rag_app.py

## Tech Stack
Python, LangChain, OpenAI, FAISS, HuggingFace Embeddings, 
Streamlit, PyPDF, RAG Architecture
