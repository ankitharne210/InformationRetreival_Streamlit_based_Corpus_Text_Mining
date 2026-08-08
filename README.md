# IR Assignment 2 — End-to-End Information Retrieval System
### AIMLCZG537 / DSECLZG537 (S2-25)

A complete, single-file Streamlit application covering the full IR lifecycle.

---

## Project structure

```
ir_project/
├── app.py                  ← Main Streamlit application (run this)
├── requirements.txt        ← Python dependencies
├── README.md
└── modules/
    ├── __init__.py
    ├── data_loader.py      ← File upload + dataset URL ingestion
    ├── crawler.py          ← Configurable BFS web crawler
    ├── preprocessing.py    ← Text cleaning, TF-IDF, keyword extraction, classification
    ├── indexing.py         ← Inverted index + metadata store
    ├── search_engine.py    ← TF-IDF cosine, BM25, boolean filter
    ├── ranking.py          ← PageRank & HITS on similarity/crawl graph
    ├── recommender.py      ← Content-based, collaborative, hybrid
    └── evaluation.py       ← Precision, Recall, F1, P@K, R@K, MAP, MRR, NDCG
```

---

## Setup

### 1. Create and activate a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download NLTK stemmer data (one-time)

```python
import nltk
nltk.download('punkt')
```

---

## Run the app

```bash
streamlit run app.py
```

The browser will open automatically at `http://localhost:8501`.

---

## Supported dataset formats

| Format | Notes |
|--------|-------|
| `.csv` | Any CSV with a text column (`text`, `content`, `body`, `review`, `description`, etc.) |
| `.xlsx` / `.xls` | Same as CSV — must have a text column |
| `.txt` | Documents separated by blank lines; single-document files also supported |

You can load data by:
1. **Uploading a file directly** from the Data Acquisition page
2. **Pasting a URL** to a raw dataset file (e.g. GitHub raw link, UCI ML repo)
3. **Crawling** one or more seed URLs with configurable depth

---

## Pipeline walkthrough

| Step | Page | What happens |
|------|------|-------------|
| 1 | Data Acquisition | Load corpus; duplicates removed by MD5 hash; metadata stored separately |
| 2 | Preprocessing & Mining | Tokenise, remove stopwords, stem; build TF-IDF; keyword extraction; comparative strategy analysis; document clustering |
| 3 | Index Management | Build inverted index; explore term postings; view metadata store |
| 4 | Search Interface | TF-IDF cosine or BM25 ranked retrieval; optional boolean AND/NOT filter; save relevance judgments |
| 5 | Ranking Visualization | PageRank & HITS on document-similarity graph (or crawl graph); importance visualisation |
| 6 | Recommendation Panel | Content-based / Collaborative / Hybrid Top-K recommendations with similarity scores |
| 7 | Evaluation Dashboard | Precision, Recall, F1, P@K, R@K, AP, MAP, MRR, NDCG; cross-query comparison |
| 8 | Performance Analytics | Search latency trends, crawl stats, index footprint |

---

## Inference discussion (Assignment requirement G)

The answers to the five required inference questions are embedded as **info boxes**
directly in the corresponding pages of the Streamlit application.

---

## Dataset recommendations for testing

- **Text classification**: [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)
- **Movie reviews**: [IMDb dataset (CSV)](https://raw.githubusercontent.com/...)
- **Wikipedia articles**: Use the Crawling interface with Wikipedia seed URLs
- **Any public CSV with a text column** from Kaggle or UCI ML Repository

---

## Submission checklist

- [x] `app.py` — complete Streamlit application
- [x] `modules/` — all backend modules
- [x] `requirements.txt`
- [x] `README.md`
- [ ] Dataset used (add your CSV/TXT to the submission folder)
- [ ] Report with screenshots and inferences
