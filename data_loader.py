"""
data_loader.py
Handles dataset ingestion via:
  1. Direct file upload  (.txt / .csv / .xlsx)
  2. URL pointing to a dataset file (.txt / .csv / .xlsx)

Normalises everything into a DataFrame with columns:
  doc_id | text | title | source
Duplicate documents are detected by MD5 hash of normalised text and removed.
Metadata (source, title) is kept separate from raw text content.
"""

import io
import hashlib
from urllib.parse import urlparse

import pandas as pd
import requests

SUPPORTED_EXT = (".txt", ".csv", ".xlsx", ".xls")


# ── helpers ─────────────────────────────────────────────────────────────────

def _guess_ext(url: str, content_type: str = "") -> str:
    path = urlparse(url).path.lower()
    for ext in SUPPORTED_EXT:
        if path.endswith(ext):
            return ext
    if "csv" in content_type:
        return ".csv"
    if "excel" in content_type or "spreadsheet" in content_type:
        return ".xlsx"
    if "text/plain" in content_type:
        return ".txt"
    return ""


def _pick_text_column(df: pd.DataFrame) -> str:
    """Return the column most likely to hold free-text content."""
    priority = ["text", "content", "body", "review", "description",
                "abstract", "article", "comment", "sentence"]
    lower_map = {c.lower(): c for c in df.columns}
    for p in priority:
        if p in lower_map:
            return lower_map[p]
    # fall back: object column with highest average string length
    obj_cols = df.select_dtypes(include="object").columns
    if len(obj_cols) == 0:
        raise ValueError("No text column found. Make sure the dataset has a text/content column.")
    avg_len = {c: df[c].astype(str).str.len().mean() for c in obj_cols}
    return max(avg_len, key=avg_len.get)


def _normalise(df: pd.DataFrame, source_hint: str = "uploaded") -> tuple[pd.DataFrame, int]:
    """
    Enforces schema: doc_id, text, title, source (+ any extra original cols).
    Returns (normalised_df, n_duplicates_removed).
    Metadata (title, source) stays in the DataFrame but separate from 'text'.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    text_col = _pick_text_column(df)
    if text_col != "text":
        df = df.rename(columns={text_col: "text"})
    df["text"] = df["text"].astype(str)

    if "title" not in df.columns:
        df["title"] = df["text"].str.slice(0, 70).str.strip()
    df["source"] = source_hint

    # ── duplicate-document removal via content hash ──────────────────────
    df["_hash"] = (df["text"].str.strip().str.lower()
                   .apply(lambda t: hashlib.md5(t.encode("utf-8")).hexdigest()))
    before = len(df)
    df = df.drop_duplicates(subset="_hash").drop(columns="_hash").reset_index(drop=True)
    removed = before - len(df)

    df.insert(0, "doc_id", [f"doc_{i}" for i in range(len(df))])

    # keep schema cols first, then any extra columns from the original dataset
    lead = ["doc_id", "text", "title", "source"]
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest], removed


def _bytes_to_df(raw: bytes, ext: str, source_hint: str) -> tuple[pd.DataFrame, int]:
    if ext == ".csv":
        df = pd.read_csv(io.BytesIO(raw))
    elif ext in (".xlsx", ".xls"):
        df = pd.read_excel(io.BytesIO(raw))
    elif ext == ".txt":
        text = raw.decode("utf-8", errors="ignore")
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        if not chunks:
            chunks = [text.strip()]
        df = pd.DataFrame({"text": chunks})
    else:
        raise ValueError(f"Unsupported format: {ext}")
    return _normalise(df, source_hint)


# ── public API ───────────────────────────────────────────────────────────────

def load_from_upload(uploaded_file) -> tuple[pd.DataFrame, int]:
    """Load from a Streamlit UploadedFile. Returns (df, n_duplicates_removed)."""
    name = uploaded_file.name
    ext = "." + name.rsplit(".", 1)[-1].lower()
    if ext not in SUPPORTED_EXT:
        raise ValueError(f"Unsupported file type '{ext}'. Please upload .txt, .csv, or .xlsx")
    return _bytes_to_df(uploaded_file.read(), ext, source_hint=name)


def load_from_url(url: str, timeout: int = 25) -> tuple[pd.DataFrame, int]:
    """
    Download a dataset file (.txt/.csv/.xlsx) from a URL.
    Returns (df, n_duplicates_removed).
    Raises ValueError for un-recognisable URLs; caller should route
    those to the crawler module instead.
    """
    resp = requests.get(url.strip(), timeout=timeout)
    resp.raise_for_status()
    ext = _guess_ext(url, resp.headers.get("Content-Type", ""))
    if not ext:
        raise ValueError(
            "Could not identify a .txt / .csv / .xlsx file at that URL.\n"
            "If this is a webpage to be crawled, use the Crawling Interface tab."
        )
    return _bytes_to_df(resp.content, ext, source_hint=url)


def is_direct_file_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(e) for e in SUPPORTED_EXT)
