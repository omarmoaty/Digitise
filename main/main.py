"""Chat with the system in the terminal. Build the index first: python main/build_index.py <csv>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.rag_pipeline import RAGPipeline


if __name__ == "__main__":
    rag = RAGPipeline()

    while True:
        q = input("\nAsk a question: ")
        result = rag.ask(q)

        print("\nAnswer:\n", result["answer"])
