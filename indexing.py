"""
indexing.py
Builds an inverted index and a separate metadata store.
Assignment requirement B: metadata stored separately from document content.
"""

from collections import defaultdict
import pandas as pd


def build_inverted_index(df_proc: pd.DataFrame) -> dict:
    """
    Returns dict: term -> {doc_id: term_frequency}
    Only token data is used; raw text is NOT stored in the index.
    """
    index = defaultdict(dict)
    for _, row in df_proc.iterrows():
        freq: dict = defaultdict(int)
        for tok in row["tokens"]:
            freq[tok] += 1
        for tok, f in freq.items():
            index[tok][row["doc_id"]] = f
    return dict(index)


def build_metadata_store(df: pd.DataFrame) -> dict:
    """
    Metadata kept SEPARATE from content: doc_id -> {title, source, depth, length}
    """
    cols = [c for c in ["doc_id", "title", "source", "depth"] if c in df.columns]
    meta = df[cols].copy()
    if "tokens" in df.columns:
        meta = meta.copy()
        meta["length"] = df["tokens"].apply(len).values
    return meta.set_index("doc_id").to_dict(orient="index")


def index_stats(index: dict, meta: dict) -> dict:
    n_docs = len(meta)
    vocab = len(index)
    postings = sum(len(v) for v in index.values())
    lengths = [m.get("length", 0) for m in meta.values()]
    return {
        "Documents": n_docs,
        "Vocabulary size": vocab,
        "Total postings": postings,
        "Avg postings / term": round(postings / vocab, 2) if vocab else 0,
        "Avg document length": round(sum(lengths) / len(lengths), 2) if lengths else 0,
    }


def lookup(index: dict, term: str) -> dict:
    return index.get(term, {})
