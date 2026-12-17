from fastapi import FastAPI
from pydantic import BaseModel
from uuid import UUID, uuid4
from app.rag_pipeline import RAGPipeline

app = FastAPI()
rag = RAGPipeline()


class Query(BaseModel):
    question: str
    conversation_id: UUID | None = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask-question")
def ask(q: Query):
    conversation_id = str(q.conversation_id or uuid4())
    result = rag.ask(q.question, conversation_id=conversation_id)
    result["conversation_id"] = conversation_id
    return result
