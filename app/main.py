import ssl
import urllib3
import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from app.ingestion import extract_and_chunk_pdf
from app.retrieval import HybridRetriever
from app.generator import generate_grounded_answer, RAGResponse

app = FastAPI(title="Production Hybrid RAG & Citation Engine", version="1.0.0")
retriever = HybridRetriever()

os.makedirs("data", exist_ok=True)

class QueryRequest(BaseModel):
    question: str
    top_k: int = 4

@app.post("/ingest")
async def ingest_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    file_path = os.path.join("data", file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks = extract_and_chunk_pdf(file_path)
    retriever.add_chunks(chunks)

    return {
        "status": "success",
        "filename": file.filename,
        "chunks_indexed": len(chunks)
    }

@app.post("/ask", response_model=RAGResponse)
async def ask_question(request: QueryRequest):
    chunks = retriever.search(request.question, top_k=request.top_k)
    response = generate_grounded_answer(request.question, chunks)
    return response