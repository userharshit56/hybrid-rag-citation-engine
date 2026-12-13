import os
import json
import urllib.request
import urllib.error
from pydantic import BaseModel, Field
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

class Citation(BaseModel):
    source: str = Field(description="Exact PDF filename")
    page: int = Field(description="Exact page number")

class RAGResponse(BaseModel):
    answer: str = Field(description="Factual answer grounded strictly in context, or 'Not in document.'")
    citations: List[Citation] = Field(description="List of sources used. Empty if answer is 'Not in document.'")
    confidence: str = Field(description="HIGH, MEDIUM, or NONE")

def generate_grounded_answer(query: str, retrieved_chunks: List[Dict]) -> RAGResponse:
    if not retrieved_chunks:
        return RAGResponse(answer="Not in document.", citations=[], confidence="NONE")

    api_key = os.getenv("GEMINI_API_KEY")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent?key={api_key}"

    context_blocks = []
    for chunk in retrieved_chunks:
        src = chunk["metadata"]["source"]
        pg = chunk["metadata"]["page"]
        context_blocks.append(f"[Source: {src} | Page: {pg}]\n{chunk['text']}")
    
    formatted_context = "\n\n---\n\n".join(context_blocks)

    system_instruction = (
        "You are a strict enterprise SOP assistant. Answer the user's question using ONLY the provided context.\n"
        "RULES:\n"
        "1. Every claim in your answer MUST be directly supported by the context.\n"
        "2. Include inline citations like [filename.pdf, Page X] in your answer text.\n"
        "3. If the context does not contain enough information to answer the question completely, "
        "output ONLY: 'Not in document.' with an empty citations list and NONE confidence.\n"
        "4. Do NOT use outside knowledge, guess, or extrapolate."
    )

    payload = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": f"CONTEXT:\n{formatted_context}\n\nQUESTION: {query}"}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "answer": {"type": "STRING"},
                    "citations": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "source": {"type": "STRING"},
                                "page": {"type": "INTEGER"}
                            },
                            "required": ["source", "page"]
                        }
                    },
                    "confidence": {"type": "STRING", "enum": ["HIGH", "MEDIUM", "NONE"]}
                },
                "required": ["answer", "citations", "confidence"]
            }
        }
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            raw_text = result["candidates"][0]["content"]["parts"][0]["text"]
            return RAGResponse.model_validate_json(raw_text)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8")
        raise RuntimeError(f"Gemini Generate API Error {e.code}: {err_body}")