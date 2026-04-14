"""
main.py
CLI entrypoint for the RAG Document Q&A Agent.
Run: python src/main.py
"""

import os
from dotenv import load_dotenv
from src.agent import build_agent, ask

load_dotenv()


def main():
    print("\n🤖 RAG Document Q&A Agent")
    print("Type your question, or 'exit' to quit.\n")

    chain = build_agent()

    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        response = ask(chain, query)
        print(f"\nAgent: {response['answer']}")

        if response["sources"]:
            print("\nSources:")
            for s in response["sources"]:
                print(f"  [{s['source']}] {s['excerpt']}...")
        print()


if __name__ == "__main__":
    main()
