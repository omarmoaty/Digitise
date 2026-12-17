import re
import os
from collections import OrderedDict
from threading import Lock
from app.retriever import Retriever
from app.generator import Generator
from dotenv import load_dotenv
load_dotenv()

class RAGPipeline:

    def __init__(self):
        self.retriever = Retriever()
        self.generator = Generator(api_key=os.getenv("GROQ_API_KEY"))
        self.histories = OrderedDict()
        self._lock = Lock()

    def ask(self, query: str, top_k: int = 3, conversation_id: str = "cli"):
        # Serialize turns so concurrent requests cannot overwrite conversation state.
        with self._lock:
            return self._ask(query, top_k, conversation_id)

    def _ask(self, query: str, top_k: int, conversation_id: str):

        query = query.lower().strip()
        query = re.sub(r"\s+", " ", query)
        query = re.sub(r"[^\w\s]", "", query)
        history = self.histories.get(conversation_id, [])
        context_query = " ".join(
            [message["content"] for message in history[-4:]] + [query]
        )
        results = self.retriever.search(context_query, top_k=top_k)
        contexts = [r["text"] for r in results]

        answer = self.generator.generate(query, contexts, history=history)

        self.histories[conversation_id] = (history + [
            {"role": "user", "content": query},
            {"role": "assistant", "content": answer},
        ])[-12:]
        self.histories.move_to_end(conversation_id)
        if len(self.histories) > 100:
            self.histories.popitem(last=False)
        return {
            "query": query,
            "answer": answer,
            "sources": contexts
        }
