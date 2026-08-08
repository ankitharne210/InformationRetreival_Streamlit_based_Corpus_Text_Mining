"""
ranking.py
Assignment requirement D: PageRank and HITS algorithms.

Two graph modes:
  • Crawled corpus  → approximate hyperlink graph (depth-order edges)
  • Plain dataset   → document similarity graph (cosine threshold)
Both modes expose the same compute_pagerank / compute_hits interface.
"""

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity


def build_similarity_graph(tfidf_matrix, doc_ids: list,
                            threshold: float = 0.15,
                            max_edges_per_node: int = 10) -> nx.DiGraph:
    sim = cosine_similarity(tfidf_matrix)
    G = nx.DiGraph()
    G.add_nodes_from(doc_ids)
    n = len(doc_ids)
    for i in range(n):
        row = sim[i]
        top = row.argsort()[::-1]
        added = 0
        for j in top:
            if j == i or row[j] < threshold:
                continue
            G.add_edge(doc_ids[i], doc_ids[j], weight=float(row[j]))
            added += 1
            if added >= max_edges_per_node:
                break
    return G


def build_crawl_graph(crawl_metadata: list) -> nx.DiGraph:
    """Approximate link graph from crawl depth ordering."""
    G = nx.DiGraph()
    by_depth: dict = {}
    for row in crawl_metadata:
        if row.get("doc_id"):
            G.add_node(row["doc_id"])
            by_depth.setdefault(row["depth"], []).append(row["doc_id"])
    for d in sorted(by_depth)[:-1]:
        for src in by_depth[d]:
            for dst in by_depth.get(d + 1, []):
                G.add_edge(src, dst)
    return G


def compute_pagerank(G: nx.DiGraph, alpha: float = 0.85) -> dict:
    if G.number_of_nodes() == 0:
        return {}
    try:
        return nx.pagerank(G, alpha=alpha)
    except nx.PowerIterationFailedConvergence:
        return nx.pagerank(G, alpha=alpha, max_iter=1000, tol=1e-3)


def compute_hits(G: nx.DiGraph) -> tuple[dict, dict]:
    if G.number_of_nodes() == 0:
        return {}, {}
    try:
        hubs, auth = nx.hits(G, max_iter=500, normalized=True)
    except nx.PowerIterationFailedConvergence:
        z = {n: 0.0 for n in G.nodes()}
        hubs, auth = z, dict(z)
    return hubs, auth


def ranking_table(pr: dict, auth: dict, hubs: dict, meta: dict, top_n: int = 15) -> pd.DataFrame:
    rows = []
    for doc_id in set(pr) | set(auth):
        rows.append({
            "doc_id": doc_id,
            "title": meta.get(doc_id, {}).get("title", "")[:60],
            "pagerank": round(pr.get(doc_id, 0), 6),
            "hits_authority": round(auth.get(doc_id, 0), 6),
            "hits_hub": round(hubs.get(doc_id, 0), 6),
        })
    df = pd.DataFrame(rows).sort_values("pagerank", ascending=False)
    return df.head(top_n).reset_index(drop=True)
