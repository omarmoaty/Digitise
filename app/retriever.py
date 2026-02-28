import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


class Retriever:

    def __init__(
        self,
        index_path="data/faiss.index",
        texts_path="data/texts.pkl",
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ):
        print("Loading FAISS index...")
        self.index = faiss.read_index(index_path)

        print("Loading stored texts...")
        with open(texts_path, "rb") as f:
            self.texts = pickle.load(f)

        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, top_k: int = 5):

        query_vec = self.model.encode([query])
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            results.append(
                {
                    "text": self.texts[idx],
                    "score": float(score),
                }
            )

        return results