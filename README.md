# Traditional RAG

A traditional Retrieval-Augmented Generation (RAG) application built using Python and LangChain.

## Tech Stack

- Python
- LangChain
- Jina AI Embeddings API
- Groq API
- ChromaDB
- PyPDF

## Features

- PDF and TXT document ingestion
- Recursive text splitting
- Cloud-based embedding generation
- Persistent vector storage
- Semantic similarity retrieval
- LLM-based answer generation
- Interactive CLI

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd RAG
```

### 2. Create virtual environment

```bash
python -m venv .venv
```

Activate it:

Windows:
```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure API keys

Create a `.env` file using `.env.example`.

Add your Jina and Groq API keys.

### 5. Add documents

Place PDF or TXT files inside:

`data/documents/`

### 6. Run

```bash
python -m src.main
```