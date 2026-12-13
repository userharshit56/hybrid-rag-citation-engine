# Production Hybrid RAG & Citation Engine

An enterprise-grade Retrieval-Augmented Generation (RAG) microservice built with **FastAPI**, **Hybrid Search (Dense Embeddings + BM25)**, **Reciprocal Rank Fusion (RRF)**, and **Gemini API**. Designed for high-stakes Q&A over multi-page documents and SOPs where exact page citations and zero hallucination are mandatory.

## Architecture
1. **Page-Aware Ingestion (`app/ingestion.py`):** Extracts PDF text page-by-page using sliding-window chunking while preserving exact filename and page metadata.
2. **Hybrid Retrieval & Reranking (`app/retrieval.py`):** Combines dense semantic cosine similarity (`gemini-embedding-001`) with sparse lexical keyword matching (`BM25Okapi`), merged via Reciprocal Rank Fusion (RRF) and semantic score reranking.
3. **Deterministic Grounded Generation (`app/generator.py`):** Enforces schema-validated JSON responses via Gemini API (`temperature=0.0`) with inline `[Source, Page X]` citations and a strict `"Not in document."` anti-hallucination fallback.
4. **Automated Evaluation (`eval/evaluate.py`):** Benchmarks retrieval accuracy using Hit Rate@K and Mean Reciprocal Rank (MRR).

## Evaluation Benchmark
Evaluated on a 6-query multi-page document benchmark (`py -m eval.evaluate`):
- **Hit Rate@4:** 100.00%
- **Mean Reciprocal Rank (MRR):** 1.000

## Quickstart

### Local Setup
```bash
pip install -r requirements.txt
# Add GEMINI_API_KEY=your_key to .env
uvicorn app.main:app --reload