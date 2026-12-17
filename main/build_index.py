"""Clean the dataset, split it into chunks, embed them and save the FAISS index to data/.

    python main/build_index.py path/to/Natural-Questions-Base.csv

A GPU is strongly recommended for the full dataset (about 525,000 chunks).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.chunker import TextChunker
from app.data_loader import QADataProcessor
from app.embeddings import FAISSIndexer


def main():
    parser = argparse.ArgumentParser(description="Build the FAISS index.")
    parser.add_argument("csv", help="dataset with question, short_answers and long_answers columns")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    df = QADataProcessor(args.csv).process()
    docs = TextChunker(chunk_size=400, overlap=50).create_documents(df)

    indexer = FAISSIndexer(batch_size=args.batch_size)
    indexer.build_from_documents(docs)
    indexer.save()


if __name__ == "__main__":
    main()
