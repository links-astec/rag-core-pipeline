"""
generator.py — RAG answer generation using Groq via LangChain.

Uses a LangChain LCEL chain:
    prompt | groq_llm | output_parser
"""

import os
from typing import List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq


# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_TEMPLATE = """You are a helpful assistant that answers questions \
using only the provided context.

Rules:
- Answer ONLY from the context below. Do not use prior knowledge.
- If the context is insufficient, say so clearly.
- Cite source filenames when relevant.
- Be concise and factual.

Context:
{context}"""

HUMAN_TEMPLATE = "{question}"


def _format_context(docs: List[Document]) -> str:
    """Format retrieved chunks into a single context string."""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        score  = doc.metadata.get("relevance_score", "—")
        parts.append(f"[{i}] (source: {source}, score: {score})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


# ── Generator ─────────────────────────────────────────────────────────────────

class Generator:
    """
    Wraps a LangChain LCEL chain: context + question → Groq → answer string.

    Supported Groq models (free tier):
        llama3-8b-8192        fast, capable
        llama3-70b-8192       slower, stronger
        mixtral-8x7b-32768    large context window
        gemma2-9b-it          Google Gemma 2
    """

    def __init__(self):
        model = os.getenv("GROQ_MODEL", "llama3-8b-8192")
        print(f"[Generator] Using Groq model: {model}")

        self.llm = ChatGroq(
            model=model,
            temperature=0.0,          # deterministic for RAG
            groq_api_key=os.getenv("GROQ_API_KEY"),
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_TEMPLATE),
            ("human",  HUMAN_TEMPLATE),
        ])

        self.chain = (
            {
                "context":  RunnablePassthrough(),
                "question": RunnablePassthrough(),
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def generate(self, question: str, docs: List[Document]) -> str:
        """
        Generate an answer grounded in the retrieved docs.

        Args:
            question: User's query string
            docs:     Retrieved Document chunks

        Returns:
            Answer string from Groq
        """
        if not docs:
            return "No relevant documents found to answer your question."

        context = _format_context(docs)
        return self.chain.invoke({"context": context, "question": question})

    def stream(self, question: str, docs: List[Document]):
        """
        Stream the answer token-by-token (generator).
        Usage: for token in rag.stream(q, docs): print(token, end="", flush=True)
        """
        if not docs:
            yield "No relevant documents found."
            return
        context = _format_context(docs)
        for chunk in self.chain.stream({"context": context, "question": question}):
            yield chunk
