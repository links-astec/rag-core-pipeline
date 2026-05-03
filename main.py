#!/usr/bin/env python3
"""
main.py — CLI for the RAG pipeline (Iteration 1).

Commands:
    python main.py ingest <source>         Load & index a file, folder, or URL
    python main.py query  "<question>"     One-shot Q&A
    python main.py chat                    Interactive chat loop (streaming)
    python main.py clear                   Drop and recreate the vector collection
"""

import sys
from pathlib import Path

# Ensure src/ is on the path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import RAGPipeline


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1].lower()
    rag = RAGPipeline()

    if command == "ingest":
        if len(sys.argv) < 3:
            print("Usage: python main.py ingest <source>")
            sys.exit(1)
        rag.ingest(sys.argv[2])

    elif command == "query":
        if len(sys.argv) < 3:
            print('Usage: python main.py query "<question>"')
            sys.exit(1)
        question = " ".join(sys.argv[2:])
        answer = rag.query(question, verbose=True)
        print(f"\nAnswer:\n{answer}\n")

    elif command == "chat":
        print("RAG Chat (streaming) — type 'quit' to exit.\n")
        while True:
            try:
                question = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not question or question.lower() in ("quit", "exit"):
                print("Goodbye!")
                break
            print("\nAssistant: ", end="", flush=True)
            for token in rag.stream(question):
                print(token, end="", flush=True)
            print("\n")

    elif command == "clear":
        rag.clear()
        print("Vector store cleared.")

    else:
        print(f"Unknown command: '{command}'")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
