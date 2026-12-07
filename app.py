from fastapi import FastAPI
from pydantic import BaseModel
from answer import answer

app = FastAPI(title="RegWatch RAG")

class Ask(BaseModel):
    question: str

@app.post("/ask")
def ask(body: Ask):
    return answer(body.question)

@app.get("/health")
def health():
    return {"status": "ok"}
