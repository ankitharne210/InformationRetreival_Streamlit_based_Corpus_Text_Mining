"""
preprocessing.py
Scalable text mining framework (assignment requirement C):
  ✔ configurable cleaning pipeline (case, stopwords, stemming)
  ✔ TF-IDF feature matrix (uni/bigrams)
  ✔ keyword extraction per document
  ✔ document profiling
  ✔ document classification (supervised NB + unsupervised KMeans)
  ✔ comparative analysis of preprocessing strategies
  ✔ corpus-level visualisation data
"""

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans

try:
    from nltk.stem import PorterStemmer
    _stemmer = PorterStemmer()
except Exception:
    _stemmer = None

_ALPHA_RE = re.compile(r"[a-zA-Z]+")


# ── tokenisation ─────────────────────────────────────────────────────────────

def tokenise(text: str,
             remove_stopwords: bool = True,
             use_stemming: bool = True,
             min_len: int = 2) -> list[str]:
    tokens = _ALPHA_RE.findall(text.lower())
    tokens = [t for t in tokens if len(t) >= min_len]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    if use_stemming and _stemmer:
        tokens = [_stemmer.stem(t) for t in tokens]
    return tokens


def preprocess_corpus(df: pd.DataFrame,
                      remove_stopwords: bool = True,
                      use_stemming: bool = True) -> pd.DataFrame:
    df = df.copy()
    df["tokens"] = df["text"].apply(
        lambda t: tokenise(t, remove_stopwords, use_stemming))
    df["clean_text"] = df["tokens"].apply(" ".join)
    return df


# ── TF-IDF ───────────────────────────────────────────────────────────────────

def build_tfidf(clean_texts, max_features: int = 5000,
                ngram_range: tuple = (1, 1)):
    vec = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    mat = vec.fit_transform(clean_texts)
    return vec, mat


# ── keyword extraction ────────────────────────────────────────────────────────

def top_keywords(vectorizer, tfidf_matrix, doc_idx: int, top_n: int = 10):
    names = np.array(vectorizer.get_feature_names_out())
    row = tfidf_matrix[doc_idx].toarray().flatten()
    idx = row.argsort()[::-1][:top_n]
    return [(names[i], round(float(row[i]), 4)) for i in idx if row[i] > 0]


# ── document profiling ────────────────────────────────────────────────────────

def profile_document(tokens: list, raw_text: str) -> dict:
    wc = len(tokens)
    uw = len(set(tokens))
    avg_wl = float(np.mean([len(t) for t in tokens])) if tokens else 0.0
    return {
        "char_count": len(raw_text),
        "word_count": wc,
        "unique_words": uw,
        "avg_word_length": round(avg_wl, 2),
        "lexical_diversity": round(uw / wc, 3) if wc else 0.0,
        "top_5_terms": Counter(tokens).most_common(5),
    }


# ── corpus distributions ──────────────────────────────────────────────────────

def corpus_distributions(df_proc: pd.DataFrame) -> dict:
    wc = df_proc["tokens"].apply(len)
    all_tok = [t for toks in df_proc["tokens"] for t in toks]
    vocab = Counter(all_tok)
    return {
        "word_counts": wc,
        "vocab_size": len(vocab),
        "total_tokens": len(all_tok),
        "most_common_20": vocab.most_common(20),
    }


# ── comparative strategy analysis ────────────────────────────────────────────

def compare_strategies(df: pd.DataFrame) -> pd.DataFrame:
    strategies = {
        "Raw (no cleaning)":              dict(remove_stopwords=False, use_stemming=False),
        "Stopword removal only":          dict(remove_stopwords=True,  use_stemming=False),
        "Stopwords + Stemming":           dict(remove_stopwords=True,  use_stemming=True),
    }
    rows = []
    for name, kwargs in strategies.items():
        toks = df["text"].apply(lambda t: tokenise(t, **kwargs))
        flat = [t for ts in toks for t in ts]
        rows.append({
            "Strategy": name,
            "Total tokens": len(flat),
            "Vocab size": len(set(flat)),
            "Avg tokens/doc": round(len(flat) / max(len(df), 1), 1),
        })
    return pd.DataFrame(rows)


# ── classification ────────────────────────────────────────────────────────────

def kmeans_cluster(tfidf_matrix, n_clusters: int = 4, seed: int = 42):
    n = min(n_clusters, tfidf_matrix.shape[0])
    km = KMeans(n_clusters=max(2, n), random_state=seed, n_init=10)
    return km.fit_predict(tfidf_matrix), km


def naive_bayes_classify(tfidf_matrix, labels, test_size: float = 0.25, seed: int = 42):
    from sklearn.model_selection import train_test_split
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import classification_report
    X_tr, X_te, y_tr, y_te = train_test_split(
        tfidf_matrix, labels, test_size=test_size,
        random_state=seed, stratify=labels if len(set(labels)) > 1 else None
    )
    clf = MultinomialNB()
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    report = classification_report(y_te, preds, output_dict=True, zero_division=0)
    return clf, pd.DataFrame(report).transpose().round(3)
