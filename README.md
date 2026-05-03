# RAG — Iteration 1: Core Pipeline

LangChain · Groq · HuggingFace Embeddings · PGVector (Docker)

## Architecture

```
Source (file / URL / dir)
        │
        ▼
   [LangChain Loader]         loader.py
   PDF · TXT · URL · Dir
        │
        ▼
   [RecursiveTextSplitter]    chunker.py
   chunk_size=500, overlap=50
        │
        ▼
   [HuggingFace Embeddings]   vector_store.py
   all-MiniLM-L6-v2 (local)
        │
        ▼
   [PGVector / PostgreSQL]    vector_store.py   ◄─── Docker
   IVFFlat cosine index
        │  ▲
        │  │ top-k similarity search
        ▼  │
   [Groq LLM]                 generator.py
   llama3-8b-8192
        │
        ▼
      Answer
```

## Quick Start

### 1. Start PGVector

```bash
docker compose up -d
# Waits for Postgres to be healthy before proceeding
docker compose ps   # confirm db is "healthy"
```

### 2. Set up Python environment

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY
# Get a free key at: https://console.groq.com
```

### 4. Ingest documents

```bash
# A whole folder (PDFs + TXT files)
python main.py ingest ./data/raw/

# A single PDF
python main.py ingest ./data/raw/report.pdf

# A web page
python main.py ingest https://en.wikipedia.org/wiki/Retrieval-augmented_generation
```

### 5. Query

```bash
# One-shot (prints retrieved chunks + answer)
python main.py query "What is retrieval-augmented generation?"

# Streaming chat loop
python main.py chat

# Reset the vector store
python main.py clear
```

## Using as a library

```python
from src.pipeline import RAGPipeline

rag = RAGPipeline()

# Ingest
rag.ingest("./data/raw/")

# Query (returns string)
answer = rag.query("Summarise the key points.", verbose=True)
print(answer)

# Stream
for token in rag.stream("What does the document say about X?"):
    print(token, end="", flush=True)

# Filter by source file
answer = rag.query("What are the risks?", filter={"source": "report.pdf"})
```

## Configuration (.env)

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | **Required.** From console.groq.com |
| `GROQ_MODEL` | `llama3-8b-8192` | Groq model name |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | HuggingFace model |
| `PGVECTOR_CONNECTION_STRING` | `postgresql+psycopg://rag:rag_secret@localhost:5432/rag_db` | PGVector DSN |
| `TOP_K` | `5` | Chunks retrieved per query |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |

## Available Groq models

| Model | Context | Notes |
|---|---|---|
| `llama3-8b-8192` | 8k | Fast, good default |
| `llama3-70b-8192` | 8k | Stronger reasoning |
| `mixtral-8x7b-32768` | 32k | Large context window |
| `gemma2-9b-it` | 8k | Google Gemma 2 |

## Project layout

```
rag_iter1/
├── main.py               CLI
├── requirements.txt
├── .env.example
├── docker-compose.yml    PGVector container
├── init.sql              DB schema + index
├── data/raw/             Drop source documents here
└── src/
    ├── loader.py         LangChain document loaders
    ├── chunker.py        RecursiveCharacterTextSplitter
    ├── vector_store.py   HuggingFace embeddings + PGVector
    ├── generator.py      Groq LLM via LangChain LCEL chain
    └── pipeline.py       Orchestrator
```

## What's next — Iteration 2

- LangGraph agentic RAG
- Query rewriting + multi-step reasoning
- Tool-calling with Groq function calling
- Self-correcting retrieval loop
