"""
pipeline.py — orchestrates loader → chunker → vector store → generator.

This is the single entry point your application code should import.

    from src.pipeline import RAGPipeline

    rag = RAGPipeline()
    rag.ingest("./data/raw/")
    answer = rag.query("What are the key findings?")
    print(answer)
"""

import os
import sys
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv

# Load .env before importing modules that read env vars
load_dotenv()

# Make src importable when running pipeline.py directly
sys.path.insert(0, str(Path(__file__).parent))

from loader import load
from chunker import chunk_documents
from vector_store import VectorStore
from generator import Generator


class RAGPipeline:
    """
    End-to-end RAG pipeline backed by:
      - LangChain document loaders  (PDF, TXT, URL, directory)
      - LangChain RecursiveCharacterTextSplitter
      - HuggingFace sentence-transformers  (local embeddings)
      - PGVector  (PostgreSQL vector store via Docker)
      - Groq LLM  (llama3 / mixtral)
    """

    def __init__(self):
        self.store     = VectorStore()
        self.generator = Generator()

    # ── Ingestion ─────────────────────────────────────────────────────

    def ingest(self, source: str) -> None:
        """
        Load, chunk, embed and store documents.

        Args:
            source: file path (.txt/.pdf), directory, or http(s) URL
        """
        print(f"\n{'='*50}")
        print(f"[Pipeline] Ingesting: {source}")
        print(f"{'='*50}")

        docs   = load(source)
        chunks = chunk_documents(docs)
        self.store.add_documents(chunks)

        print(f"[Pipeline] Ingestion complete — {len(chunks)} chunks stored.\n")

    def clear(self) -> None:
        """Drop and recreate the vector collection."""
        self.store.delete_collection()

    # ── Querying ──────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        k: int | None = None,
        verbose: bool = False,
        filter: dict | None = None,
    ) -> str:
        """
        Retrieve relevant chunks and generate a grounded answer.

        Args:
            question: Natural language question
            k:        Number of chunks to retrieve (default: TOP_K env var)
            verbose:  Print retrieved chunks before answering
            filter:   Metadata filter e.g. {"source": "report.pdf"}

        Returns:
            Answer string
        """
        k = k or int(os.getenv("TOP_K", 5))
        docs = self.store.similarity_search(question, k=k, filter=filter)

        if verbose:
            print(f"\n[Pipeline] Retrieved {len(docs)} chunk(s):")
            for i, doc in enumerate(docs, 1):
                score  = doc.metadata.get("relevance_score", "—")
                source = doc.metadata.get("source", "unknown")
                print(f"  [{i}] score={score} | {source}")
                print(f"       {doc.page_content[:120].strip()}...")
            print()

        return self.generator.generate(question, docs)

    def stream(
        self,
        question: str,
        k: int | None = None,
        filter: dict | None = None,
    ) -> Iterator[str]:
        """
        Stream the answer token-by-token.

        Usage:
            for token in rag.stream("What is X?"):
                print(token, end="", flush=True)
        """
        k    = k or int(os.getenv("TOP_K", 5))
        docs = self.store.similarity_search(question, k=k, filter=filter)
        yield from self.generator.stream(question, docs)
