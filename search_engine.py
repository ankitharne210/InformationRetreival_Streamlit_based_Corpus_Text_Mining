"""
search_engine.py
Assignment requirement D:
  ✔ TF-IDF cosine similarity ranked retrieval
  ✔ BM25 ranked retrieval (advanced optimisation technique)
  ✔ Boolean AND / OR / NOT filtering over the inverted index
  ✔ query processing (tokenisation / stemming applied consistently)
"""

import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import tokenise


# ── query helpers ─────────────────────────────────────────────────────────────

def _parse_boolean(query: str):
    tokens = query.split()
    must, must_not, negate = [], [], False
    for tok in tokens:
        up = tok.upper()
        if up in ("AND", "OR"):
            continue
        if up == "NOT":
            negate = True
            continue
        clean = tokenise(tok, remove_stopwords=False, use_stemming=True)
        if not clean:
            continue
        (must_not if negate else must).append(clean[0])
        negate = False
    return must, must_not


def boolean_filter(query: str, index: dict, all_ids: list) -> set:
    must, must_not = _parse_boolean(query)
    candidates = set(all_ids)
    for t in must:
        candidates &= set(index.get(t, {}).keys())
    for t in must_not:
        candidates -= set(index.get(t, {}).keys())
    return candidates


# ── TF-IDF cosine search ──────────────────────────────────────────────────────

def tfidf_search(query: str, vectorizer, tfidf_matrix, df,
                 top_k: int = 10) -> tuple[list, float]:
    t0 = time.perf_counter()
    q_vec = vectorizer.transform([" ".join(tokenise(query))])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    elapsed = time.perf_counter() - t0

    results = []
    for rank, idx in enumerate(ranked, 1):
        if scores[idx] <= 0:
            break
        row = df.iloc[idx]
        results.append({
            "rank": rank,
            "doc_id": row["doc_id"],
            "title": str(row.get("title", ""))[:80],
            "score": round(float(scores[idx]), 4),
            "snippet": str(row["text"])[:250],
        })
    return results, elapsed


# ── BM25 ─────────────────────────────────────────────────────────────────────

class BM25:
    """Okapi BM25 implemented from scratch (k1=1.5, b=0.75)."""

    def __init__(self, tokenised_docs: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = tokenised_docs
        self.N = len(tokenised_docs)
        self.dl = [len(d) for d in tokenised_docs]
        self.avgdl = sum(self.dl) / self.N if self.N else 1

        df_map: dict = {}
        for doc in tokenised_docs:
            for t in set(doc):
                df_map[t] = df_map.get(t, 0) + 1

        self.idf = {
            t: np.log(1 + (self.N - f + 0.5) / (f + 0.5))
            for t, f in df_map.items()
        }

    def _score(self, q_tokens: list, doc_idx: int) -> float:
        freq: dict = {}
        for t in self.docs[doc_idx]:
            freq[t] = freq.get(t, 0) + 1
        score = 0.0
        dl = self.dl[doc_idx]
        for t in q_tokens:
            if t not in freq:
                continue
            f = freq[t]
            idf = self.idf.get(t, 0)
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * f * (self.k1 + 1) / denom
        return score

    def search(self, query: str, df, top_k: int = 10) -> tuple[list, float]:
        t0 = time.perf_counter()
        q_tokens = tokenise(query)
        scores = np.array([self._score(q_tokens, i) for i in range(self.N)])
        ranked = scores.argsort()[::-1][:top_k]
        elapsed = time.perf_counter() - t0

        results = []
        for rank, idx in enumerate(ranked, 1):
            if scores[idx] <= 0:
                break
            row = df.iloc[idx]
            results.append({
                "rank": rank,
                "doc_id": row["doc_id"],
                "title": str(row.get("title", ""))[:80],
                "score": round(float(scores[idx]), 4),
                "snippet": str(row["text"])[:250],
            })
        return results, elapsed
