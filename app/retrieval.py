import os
import json
import urllib.request
import urllib.error
import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

class HybridRetriever:
    def __init__(self, persist_dir: str = "./vector_store"):
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)
        self.emb_path = os.path.join(persist_dir, "embeddings.npy")
        self.docs_path = os.path.join(persist_dir, "docs.json")
        self.api_key = os.getenv("GEMINI_API_KEY")

        self.corpus_docs: List[Dict] = []
        self.embeddings: np.ndarray = np.empty((0, 3072), dtype="float32")
        self.bm25 = None
        self._load_store()

    def _get_embedding(self, text: str) -> np.ndarray:
        """Calls Gemini gemini-embedding-001 via standard library urllib."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={self.api_key}"
        payload = {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]}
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
                vec = np.array(result["embedding"]["values"], dtype="float32")
                norm = np.linalg.norm(vec)
                return vec / norm if norm > 0 else vec
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8")
            raise RuntimeError(f"Gemini Embedding API Error {e.code}: {err_body}")

    def _load_store(self):
        if os.path.exists(self.emb_path) and os.path.exists(self.docs_path):
            self.embeddings = np.load(self.emb_path)
            with open(self.docs_path, "r", encoding="utf-8") as f:
                self.corpus_docs = json.load(f)
            self._rebuild_bm25()

    def _save_store(self):
        np.save(self.emb_path, self.embeddings)
        with open(self.docs_path, "w", encoding="utf-8") as f:
            json.dump(self.corpus_docs, f, ensure_ascii=False, indent=2)

    def _rebuild_bm25(self):
        if self.corpus_docs:
            tokenized_corpus = [doc["text"].lower().split() for doc in self.corpus_docs]
            self.bm25 = BM25Okapi(tokenized_corpus)

    def add_chunks(self, chunks: List[Dict]):
        if not chunks:
            return
        new_embs = np.array([self._get_embedding(c["text"]) for c in chunks], dtype="float32")
        if self.embeddings.size == 0:
            self.embeddings = new_embs
        else:
            self.embeddings = np.vstack([self.embeddings, new_embs])

        self.corpus_docs.extend(chunks)
        self._save_store()
        self._rebuild_bm25()

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if not self.corpus_docs:
            return []

        # 1. Dense Semantic Search (Cosine Similarity over Gemini Embeddings)
        q_emb = self._get_embedding(query)
        dense_scores = self.embeddings @ q_emb
        k_search = min(10, len(self.corpus_docs))
        top_dense_indices = np.argsort(dense_scores)[::-1][:k_search]
        dense_ids = [self.corpus_docs[i]["id"] for i in top_dense_indices]

        # 2. Sparse Keyword Search (BM25)
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:10]
        sparse_ids = [self.corpus_docs[i]["id"] for i in top_bm25_indices]

        # 3. Reciprocal Rank Fusion (RRF) + Semantic Score Reranking
        rrf_scores = {}
        k = 60
        for rank, doc_id in enumerate(dense_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)
        for rank, doc_id in enumerate(sparse_ids):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k + rank + 1)

        doc_map = {doc["id"]: (idx, doc) for idx, doc in enumerate(self.corpus_docs)}
        candidates = []
        for doc_id, rrf in rrf_scores.items():
            idx, doc = doc_map[doc_id]
            combined_score = rrf + 0.1 * float(dense_scores[idx])
            doc_copy = dict(doc)
            doc_copy["rerank_score"] = round(combined_score, 4)
            candidates.append(doc_copy)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]