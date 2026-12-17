import unittest

import pandas as pd

from app.chunker import TextChunker


class ChunkerTests(unittest.TestCase):
    def test_create_documents_tags_each_chunk(self):
        df = pd.DataFrame([{"question": "who directed the movie", "answer": "x" * 500}])
        docs = TextChunker(chunk_size=400, overlap=50).create_documents(df)
        self.assertEqual(len(docs), 2)
        self.assertTrue(docs[0]["text"].startswith("Question: who directed the movie\nAnswer: "))
        self.assertEqual(docs[0]["metadata"], {
            "question": "who directed the movie", "type": "person", "domain": "movies", "difficulty": "hard",
        })

    def test_chunks_overlap(self):
        chunks = TextChunker(chunk_size=4, overlap=1)._split_text("abcdefg")
        self.assertEqual(chunks, ["abcd", "defg", "g"])


if __name__ == "__main__":
    unittest.main()
