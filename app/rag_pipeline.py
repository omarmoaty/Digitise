import re
import os
from app.retriever import Retriever
from app.generator import Generator
from dotenv import load_dotenv
load_dotenv()

class RAGPipeline:

    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator(api_key=os.getenv("GROQ_API_KEY"))
        self.history = []

    def ask(self, query: str, top_k: int = 3):

        query = query.lower().strip()
        query = re.sub(r"\s+", " ", query)
        query = re.sub(r"[^\w\s]", "", query)
        context_query = " ".join(self.history[-2:] + [query])
        results = self.retriever.search(context_query, top_k=top_k)
        contexts = [r["text"] for r in results]

        answer = self.generator.generate(query, contexts)

        self.history.append(query)
        return {
            "query": query,
            "answer": answer,
            "sources": contexts
        }