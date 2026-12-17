from typing import List, Dict
import pandas as pd


class TextChunker:

    def __init__(self, chunk_size: int = 400, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def _split_text(self, text: str) -> List[str]:
        chunks = []
        start = 0
        length = len(text)

        while start < length:
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start += self.chunk_size - self.overlap

        return chunks

    @staticmethod
    def infer_question_type(question: str):
        q = question.lower()

        if q.startswith(("who", "whom")):
            return "person"
        if q.startswith(("when", "year", "date")):
            return "time"
        if q.startswith(("where", "location")):
            return "location"
        if q.startswith(("why")):
            return "reason"
        if q.startswith(("how")):
            return "process"
        return "fact"

    @staticmethod
    def infer_domain(question: str):
        q = question.lower()

        domains = {
            "movies": ["film", "movie", "actor", "director"],
            "sports": ["team", "match", "league", "score"],
            "science": ["cell", "atom", "chemical", "physics"],
            "history": ["war", "king", "empire", "ancient"],
            "technology": ["software", "computer", "internet"],
        }

        for domain, keywords in domains.items():
            if any(k in q for k in keywords):
                return domain

        return "general"

    @staticmethod
    def infer_difficulty(answer: str):
        length = len(answer)

        if length < 50:
            return "easy"
        if length < 300:
            return "medium"
        return "hard"

    def create_documents(self, df: pd.DataFrame) -> List[Dict]:
        docs = []

        for _, row in df.iterrows():
            question = row["question"]
            answer = row["answer"]

            chunks = self._split_text(answer)

            for chunk in chunks:
                docs.append(
                    {
                        "text": f"Question: {question}\nAnswer: {chunk}",
                        "metadata": {
                            "question": question,
                            "type": self.infer_question_type(question),
                            "domain": self.infer_domain(question),
                            "difficulty": self.infer_difficulty(answer),
                        },
                    }
                )

        print(f"Created {len(docs)} chunks")
        return docs
