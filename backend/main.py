from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from rag import process_document, answer_question
from models import AskRequest
import os

from dotenv import load_dotenv
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {
        "status": "OK",
        "llm": "gpt-3.5-turbo",
        "embedding": "all-MiniLM-L6-v2"
    }


@app.post("/upload")
async def upload(file: UploadFile):
    if not file.filename.endswith(".txt"):
        raise HTTPException(status_code=415, detail="Only .txt files allowed")

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="File is empty")

    text = content.decode("utf-8")

    doc_id, total_chunks = process_document(text)

    return {
        "document_id": doc_id,
        "filename": file.filename,
        "total_chunks": total_chunks
    }


@app.post("/ask")
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question is empty")

    answer, sources = answer_question(req.document_id, req.question)

    if answer is None:
        raise HTTPException(status_code=404, detail="Document not found")

    return {
        "answer": answer,
        "sources": sources
    }