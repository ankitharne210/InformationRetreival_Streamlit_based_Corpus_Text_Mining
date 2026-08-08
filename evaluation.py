"""
evaluation.py
Assignment requirement F — all required IR metrics:
  Precision, Recall, F1, Precision@K, Recall@K, MAP, MRR, NDCG
"""

import numpy as np
import pandas as pd


def _hits(ranked: list, relevant: set) -> int:
    return sum(1 for d in ranked if d in relevant)


def precision_recall_f1(ranked: list, relevant: set) -> tuple:
    if not ranked:
        return 0.0, 0.0, 0.0
    p = _hits(ranked, relevant) / len(ranked)
    r = _hits(ranked, relevant) / len(relevant) if relevant else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def precision_at_k(ranked: list, relevant: set, k: int) -> float:
    top = ranked[:k]
    return round(_hits(top, relevant) / len(top), 4) if top else 0.0


def recall_at_k(ranked: list, relevant: set, k: int) -> float:
    return round(_hits(ranked[:k], relevant) / len(relevant), 4) if relevant else 0.0


def average_precision(ranked: list, relevant: set) -> float:
    if not relevant:
        return 0.0
    hits = score = 0
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            hits += 1
            score += hits / i
    return round(score / len(relevant), 4)


def reciprocal_rank(ranked: list, relevant: set) -> float:
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return round(1.0 / i, 4)
    return 0.0


def _dcg(ranked: list, relevant: set, k: int) -> float:
    return sum((2 ** (1 if d in relevant else 0) - 1) / np.log2(i + 1)
               for i, d in enumerate(ranked[:k], 2))


def ndcg_at_k(ranked: list, relevant: set, k: int) -> float:
    ideal = list(relevant)[:k] + [d for d in ranked if d not in relevant]
    idcg = _dcg(ideal, relevant, k)
    return round(_dcg(ranked, relevant, k) / idcg, 4) if idcg else 0.0


def map_score(list_ranked: list, list_relevant: list) -> float:
    return round(float(np.mean([average_precision(r, rel)
                                for r, rel in zip(list_ranked, list_relevant)])), 4)


def mrr_score(list_ranked: list, list_relevant: list) -> float:
    return round(float(np.mean([reciprocal_rank(r, rel)
                                for r, rel in zip(list_ranked, list_relevant)])), 4)


def full_report(ranked: list, relevant: set,
                k_values: tuple = (3, 5, 10)) -> pd.DataFrame:
    p, r, f1 = precision_recall_f1(ranked, relevant)
    row = {"Precision": p, "Recall": r, "F1-score": f1,
           "AP": average_precision(ranked, relevant),
           "RR": reciprocal_rank(ranked, relevant)}
    for k in k_values:
        row[f"P@{k}"]    = precision_at_k(ranked, relevant, k)
        row[f"R@{k}"]    = recall_at_k(ranked, relevant, k)
        row[f"NDCG@{k}"] = ndcg_at_k(ranked, relevant, k)
    return pd.DataFrame([row])
