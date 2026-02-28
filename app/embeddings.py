from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle
from tqdm import tqdm


class FAISSIndexer:

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        batch_size: int = 64,
    ):
        print("Loading embedding model...")
        self.model = SentenceTransformer(model_name)
        self.batch_size = batch_size
        self.index = None
        self.texts = None

    def embed_texts(self, documents):
        texts = [doc["text"] for doc in documents]
        embeddings = []

        for i in tqdm(range(0, len(texts), self.batch_size)):
            batch = texts[i : i + self.batch_size]
            emb = self.model.encode(batch, show_progress_bar=False)
            embeddings.append(emb)

        embeddings = np.vstack(embeddings)
        return embeddings, texts

    def build_index(self, embeddings):
        dim = embeddings.shape[1]

        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(dim) 
        index.add(embeddings)

        self.index = index
        print(f"FAISS index built with {index.ntotal} vectors")

    def save(self, index_path="data/faiss.index", texts_path="data/texts.pkl"):
        faiss.write_index(self.index, index_path)
        with open(texts_path, "wb") as f:
            pickle.dump(self.texts, f)

        print("Index and texts saved")

    def load(self, index_path="data/faiss.index", texts_path="data/texts.pkl"):
        self.index = faiss.read_index(index_path)
        with open(texts_path, "rb") as f:
            self.texts = pickle.load(f)

        print("Index and texts loaded")

    def build_from_documents(self, documents):
        embeddings, texts = self.embed_texts(documents)
        self.build_index(embeddings)
        self.texts = texts