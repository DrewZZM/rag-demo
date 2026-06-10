# AI RAG Demo — Document Q&A System

A production-ready RAG (Retrieval-Augmented Generation) demo that lets you upload documents and ask questions about them.

## Quick Start

### 1. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Run the app

```bash
python main.py
```

### 3. Open in browser

Visit http://localhost:8000

Set your OpenAI API key in the app, upload a PDF or TXT file, then start asking questions!

## Deploy to cloud (free)

### Option A: Railway.app
1. Push this repo to GitHub
2. Create a Railway project from the GitHub repo
3. Set the root directory to `backend`
4. Start command: `python main.py`

### Option B: Render.com
1. Push to GitHub
2. Create a Web Service
3. Root directory: `backend`
4. Start command: `python main.py`

## Tech Stack
- FastAPI (Python backend)
- LangChain (RAG pipeline)
- FAISS (vector search)
- OpenAI (embeddings + GPT-4o-mini)
- Vanilla HTML/CSS/JS (frontend)

## Project Structure

```
demo-rag/
├── backend/
│   ├── main.py          # FastAPI server
│   ├── rag_engine.py    # RAG pipeline logic
│   └── requirements.txt
├── frontend/
│   └── index.html       # Chat UI
├── data/                # Uploads + vector store
└── README.md
```
