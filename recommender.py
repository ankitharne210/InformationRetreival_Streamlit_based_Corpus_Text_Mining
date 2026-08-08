"""
recommender.py
Assignment requirement E:
  ✔ Content-based recommendation  (TF-IDF cosine similarity)
  ✔ Collaborative filtering       (item-based CF on user-item-rating matrix)
  ✔ Hybrid                        (weighted blend)
  ✔ Top-K results with similarity scores
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ── content-based ─────────────────────────────────────────────────────────────

def content_recommend(doc_idx: int, tfidf_matrix, df: pd.DataFrame,
                      top_k: int = 5) -> pd.DataFrame:
    sims = cosine_similarity(tfidf_matrix[doc_idx], tfidf_matrix).flatten()
    ranked = [i for i in sims.argsort()[::-1] if i != doc_idx][:top_k]
    return pd.DataFrame([{
        "doc_id": df.iloc[i]["doc_id"],
        "title": str(df.iloc[i].get("title", ""))[:70],
        "similarity_score": round(float(sims[i]), 4),
    } for i in ranked])


# ── collaborative ─────────────────────────────────────────────────────────────

def detect_cf_columns(df: pd.DataFrame):
    lc = {c.lower(): c for c in df.columns}
    user_col = next((lc[c] for c in lc if "user" in c), None)
    item_col = next((lc[c] for c in lc
                     if c in ("item", "product", "movie", "book", "doc_id", "item_id")), None)
    rate_col = next((lc[c] for c in lc if "rating" in c or "score" in c), None)
    return user_col, item_col, rate_col


def collab_recommend(df: pd.DataFrame, user_col: str, item_col: str,
                     rating_col: str, target_user, top_k: int = 5) -> pd.DataFrame:
    pivot = df.pivot_table(index=user_col, columns=item_col,
                           values=rating_col, fill_value=0)
    if target_user not in pivot.index:
        return pd.DataFrame(columns=["item", "predicted_score"])

    item_sim = pd.DataFrame(
        cosine_similarity(pivot.T),
        index=pivot.columns, columns=pivot.columns
    )
    user_vec = pivot.loc[target_user]
    rated = user_vec[user_vec > 0].index

    scores: dict = {}
    for item in pivot.columns:
        if item in rated:
            continue
        sv = item_sim[item][rated]
        w = (sv * user_vec[rated]).sum()
        n = sv.abs().sum()
        scores[item] = w / n if n else 0

    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return pd.DataFrame(top, columns=["item", "predicted_score"]).round(4)


# ── hybrid ────────────────────────────────────────────────────────────────────

def hybrid_recommend(doc_idx: int, tfidf_matrix, df: pd.DataFrame,
                     collab_df: pd.DataFrame = None,
                     alpha: float = 0.6, top_k: int = 5) -> pd.DataFrame:
    """alpha controls weight of content score (1-alpha → collaborative)."""
    cb = content_recommend(doc_idx, tfidf_matrix, df, top_k=top_k * 3)
    if collab_df is None or collab_df.empty:
        return cb.head(top_k)

    collab_df = collab_df.copy()
    collab_df.columns = ["doc_id", "collab_score"]
    merged = cb.merge(collab_df, on="doc_id", how="left").fillna(0)
    mx = merged["collab_score"].max() or 1
    merged["collab_norm"] = merged["collab_score"] / mx
    merged["hybrid_score"] = alpha * merged["similarity_score"] + (1 - alpha) * merged["collab_norm"]
    return (merged.sort_values("hybrid_score", ascending=False)
            .head(top_k)[["doc_id", "title", "similarity_score", "collab_norm", "hybrid_score"]]
            .round(4).reset_index(drop=True))
