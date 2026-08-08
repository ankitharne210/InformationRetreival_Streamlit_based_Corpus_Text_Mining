"""
IR Assignment 2 — End-to-End Information Retrieval System
==========================================================
Single Streamlit front-end covering the full IR lifecycle:
  Data Acquisition → Preprocessing & Mining → Index Management
  → Search → Ranking → Recommendation → Evaluation → Analytics

Run:  streamlit run app.py
"""

import time
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── module imports ─────────────────────────────────────────────────────────────
from modules import data_loader, crawler, preprocessing, indexing
from modules import search_engine, ranking, recommender, evaluation

# ══════════════════════════════════════════════════════════════════════════════
# Page config & CSS
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="IR System — Assignment 2",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stMetric label { font-size: 0.85rem; }
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Session-state defaults
# ══════════════════════════════════════════════════════════════════════════════
_DEFAULTS = dict(
    raw_df=None,
    crawl_meta=None,
    crawl_stats=None,
    proc_df=None,
    vectorizer=None,
    tfidf_mat=None,
    inv_index=None,
    meta_store=None,
    bm25=None,
    search_log=[],          # list[dict] for performance analytics
    last_results=None,      # list[dict] from the most recent search
    last_query="",
    judgments={},           # query → set(relevant doc_ids)
)
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def corpus_ready() -> bool:
    return st.session_state.proc_df is not None and st.session_state.tfidf_mat is not None


def index_ready() -> bool:
    return st.session_state.inv_index is not None


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar navigation
# ══════════════════════════════════════════════════════════════════════════════
PAGES = [
    "🏠 Dashboard",
    "📥 Data Acquisition",
    "🧹 Preprocessing & Mining",
    "🗂 Index Management",
    "🔍 Search Interface",
    "📊 Ranking Visualization",
    "🤝 Recommendation Panel",
    "📈 Evaluation Dashboard",
    "⚡ Performance Analytics",
]

st.sidebar.image("https://img.icons8.com/fluency/96/search.png", width=60)
st.sidebar.title("IR System Navigator")
page = st.sidebar.radio("", PAGES, label_visibility="collapsed")

st.sidebar.divider()
st.sidebar.subheader("Pipeline status")

def _status(label, ok):
    icon = "✅" if ok else "⬜"
    st.sidebar.caption(f"{icon} {label}")

_status("Data loaded",    st.session_state.raw_df is not None)
_status("Preprocessed",   st.session_state.proc_df is not None)
_status("Index built",    st.session_state.inv_index is not None)
_status("Searches run",   len(st.session_state.search_log) > 0)
_status("Judgments saved",bool(st.session_state.judgments))

if st.session_state.raw_df is not None:
    st.sidebar.success(f"📄 {len(st.session_state.raw_df)} documents loaded")
else:
    st.sidebar.info("No corpus loaded yet")

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: DASHBOARD ──────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.title("📊 Information Retrieval System")
    st.caption("Assignment 2 — AIMLCZG537 / DSECLZG537 (S2-25)")

    c1, c2, c3, c4, c5 = st.columns(5)
    n_docs   = len(st.session_state.raw_df) if st.session_state.raw_df is not None else 0
    vocab_sz = len(st.session_state.inv_index) if st.session_state.inv_index else 0
    n_search = len(st.session_state.search_log)
    n_judged = len(st.session_state.judgments)
    c1.metric("Documents", n_docs)
    c2.metric("Vocabulary", vocab_sz)
    c3.metric("Searches run", n_search)
    c4.metric("Judged queries", n_judged)
    c5.metric("Index ready", "Yes" if index_ready() else "No")

    st.divider()

    if st.session_state.raw_df is not None:
        col_l, col_r = st.columns([2, 1])
        with col_l:
            st.subheader("Corpus preview")
            preview_cols = [c for c in ["doc_id", "title", "source", "depth"]
                            if c in st.session_state.raw_df.columns]
            st.dataframe(st.session_state.raw_df[preview_cols].head(10),
                         use_container_width=True)
        with col_r:
            if "source" in st.session_state.raw_df.columns:
                src = st.session_state.raw_df["source"].value_counts().head(8)
                fig = px.pie(values=src.values, names=src.index,
                             title="Documents by source", hole=0.4)
                fig.update_traces(textposition='inside', textinfo='percent+label')
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("👈 Start by loading a corpus from **Data Acquisition**.")
        st.markdown("""
        #### Pipeline overview
        1. **Data Acquisition** — upload a `.txt`/`.csv`/`.xlsx` file, paste a dataset URL, or crawl web pages
        2. **Preprocessing & Mining** — clean, tokenise, build TF-IDF, extract keywords, classify documents
        3. **Index Management** — build the inverted index; explore term postings
        4. **Search Interface** — TF-IDF cosine or BM25 ranked retrieval with optional boolean filter
        5. **Ranking Visualization** — PageRank & HITS on the document graph
        6. **Recommendation Panel** — content-based, collaborative, or hybrid Top-K recommendations
        7. **Evaluation Dashboard** — Precision, Recall, F1, MAP, MRR, NDCG with comparative analysis
        8. **Performance Analytics** — latency trends, index footprint, crawl stats
        """)

    st.divider()
    st.subheader("Pipeline checklist")
    steps = [
        ("Data acquired",            st.session_state.raw_df is not None),
        ("Preprocessing complete",   st.session_state.proc_df is not None),
        ("Inverted index built",     st.session_state.inv_index is not None),
        ("At least one search run",  n_search > 0),
        ("Relevance judgments saved",n_judged > 0),
    ]
    for label, done in steps:
        c_l, c_r = st.columns([4, 1])
        c_l.write(label)
        c_r.write("✅" if done else "⬜")

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: DATA ACQUISITION ───────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📥 Data Acquisition":
    st.title("📥 Data Acquisition")
    st.write("Load a document collection from a **file upload**, a **dataset URL**, "
             "or by **crawling** seed web pages.")

    tab_up, tab_url, tab_crawl = st.tabs(
        ["📁 Upload file", "🔗 Dataset URL", "🕷 Web Crawler"])

    # ── Tab 1: Upload ─────────────────────────────────────────────────────
    with tab_up:
        st.markdown("Upload a `.txt`, `.csv`, or `.xlsx` file containing your document collection.")
        uploaded = st.file_uploader(
            "Choose a dataset file", type=["txt", "csv", "xlsx", "xls"],
            help="CSV/XLSX: must have a column with document text. TXT: blank lines separate documents."
        )
        if uploaded:
            with st.expander("File details"):
                st.write(f"**Filename:** {uploaded.name}  |  "
                         f"**Size:** {uploaded.size/1024:.1f} KB")
            if st.button("Load file", type="primary"):
                with st.spinner("Parsing file…"):
                    try:
                        df, removed = data_loader.load_from_upload(uploaded)
                        st.session_state.raw_df = df
                        st.session_state.proc_df = None
                        st.session_state.inv_index = None
                        st.success(
                            f"✅ Loaded **{len(df)}** documents "
                            f"({removed} exact duplicates removed)."
                        )
                        st.dataframe(df.head(5), use_container_width=True)
                    except Exception as e:
                        st.error(f"Error: {e}")

    # ── Tab 2: URL ────────────────────────────────────────────────────────
    with tab_url:
        st.markdown(
            "Paste a **direct URL** to a dataset file (`.txt`, `.csv`, `.xlsx`).  \n"
            "Examples: GitHub raw links, UCI ML repository files, Kaggle raw CSV links."
        )
        url_input = st.text_input(
            "Dataset URL",
            placeholder="https://raw.githubusercontent.com/.../dataset.csv"
        )

        # example datasets
        with st.expander("📌 Try a sample dataset URL"):
            st.code("https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv")
            st.caption("(Any publicly accessible raw .csv / .txt URL works.)")

        if st.button("Fetch from URL", type="primary"):
            if not url_input.strip():
                st.warning("Please enter a URL.")
            else:
                with st.spinner("Downloading dataset…"):
                    try:
                        df, removed = data_loader.load_from_url(url_input.strip())
                        st.session_state.raw_df = df
                        st.session_state.proc_df = None
                        st.session_state.inv_index = None
                        st.success(
                            f"✅ Loaded **{len(df)}** documents "
                            f"({removed} exact duplicates removed)."
                        )
                        st.dataframe(df.head(5), use_container_width=True)
                    except Exception as e:
                        st.error(str(e))

    # ── Tab 3: Crawler ────────────────────────────────────────────────────
    with tab_crawl:
        st.markdown(
            "Enter one or more seed URLs (one per line). The crawler will follow "
            "links up to the configured depth while handling duplicate URLs and "
            "duplicate page content."
        )
        seeds = st.text_area(
            "Seed URLs (one per line)",
            placeholder="https://en.wikipedia.org/wiki/Information_retrieval\nhttps://en.wikipedia.org/wiki/Search_engine",
            height=120,
        )
        cc1, cc2, cc3, cc4 = st.columns(4)
        max_depth   = cc1.slider("Max depth",   0, 4, 1)
        max_pages   = cc2.slider("Max pages",   5, 100, 20)
        delay       = cc3.slider("Delay (s)",   0.0, 2.0, 0.3, step=0.1)
        restrict_dm = cc4.checkbox("Restrict to seed domain", value=True)

        if st.button("🕷 Start crawling", type="primary"):
            seed_list = [s.strip() for s in seeds.splitlines() if s.strip()]
            if not seed_list:
                st.warning("Please provide at least one seed URL.")
            else:
                prog = st.progress(0, text="Initialising crawler…")
                status_box = st.empty()

                def _cb(done, total, url):
                    pct = min(done / total, 1.0)
                    prog.progress(pct, text=f"Fetched {done}/{total} — {url[:70]}")
                    status_box.caption(f"Last fetched: `{url}`")

                with st.spinner("Crawling…"):
                    docs, meta, stats = crawler.crawl(
                        seed_list, max_depth=max_depth, max_pages=max_pages,
                        restrict_domain=restrict_dm, delay=delay, progress_cb=_cb,
                    )

                prog.empty(); status_box.empty()

                if docs:
                    df = pd.DataFrame(docs)
                    st.session_state.raw_df     = df
                    st.session_state.crawl_meta = meta
                    st.session_state.crawl_stats= stats
                    st.session_state.proc_df    = None
                    st.session_state.inv_index  = None
                    st.success(f"✅ Crawled **{stats['pages_fetched']}** pages.")
                else:
                    st.error("No pages fetched — check your seed URLs and network access.")

        if st.session_state.crawl_stats:
            st.subheader("Crawl statistics")
            s = st.session_state.crawl_stats
            sc1, sc2, sc3, sc4 = st.columns(4)
            sc1.metric("Pages fetched",   s["pages_fetched"])
            sc2.metric("URLs visited",    s["urls_visited"])
            sc3.metric("Dup URLs skipped",s["duplicate_urls_skipped"])
            sc4.metric("Dup content skip",s["duplicate_content_skipped"])

            with st.expander("Crawl metadata (stored separately from document content)"):
                st.dataframe(pd.DataFrame(st.session_state.crawl_meta), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: PREPROCESSING & MINING ─────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🧹 Preprocessing & Mining":
    st.title("🧹 Text Preprocessing & Mining")

    if st.session_state.raw_df is None:
        st.warning("Load a corpus first from **Data Acquisition**.")
    else:
        st.subheader("Configuration")
        pc1, pc2, pc3, pc4 = st.columns(4)
        rm_sw    = pc1.checkbox("Remove stopwords",  value=True)
        stemming = pc2.checkbox("Apply stemming",    value=True)
        max_feat = pc3.number_input("TF-IDF max features", 500, 20000, 5000, step=500)
        ngram    = pc4.selectbox("N-gram range", [(1,1),(1,2),(2,2)],
                                  format_func=lambda x: f"{'Unigrams' if x==(1,1) else 'Uni+Bigrams' if x==(1,2) else 'Bigrams'}")

        if st.button("▶ Run Preprocessing + Build TF-IDF", type="primary"):
            with st.spinner("Processing corpus…"):
                pdf = preprocessing.preprocess_corpus(
                    st.session_state.raw_df, remove_stopwords=rm_sw, use_stemming=stemming)
                vec, mat = preprocessing.build_tfidf(pdf["clean_text"],
                                                     max_features=max_feat, ngram_range=ngram)
                st.session_state.proc_df    = pdf
                st.session_state.vectorizer = vec
                st.session_state.tfidf_mat  = mat
                st.session_state.inv_index  = None   # reset index; user must rebuild
                st.session_state.bm25       = search_engine.BM25(pdf["tokens"].tolist())
            st.success("✅ Preprocessing complete. TF-IDF matrix built.")

        if st.session_state.proc_df is not None:
            pdf = st.session_state.proc_df
            dist = preprocessing.corpus_distributions(pdf)

            st.divider()
            st.subheader("Corpus characteristics")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Documents",    len(pdf))
            m2.metric("Vocabulary",   dist["vocab_size"])
            m3.metric("Total tokens", dist["total_tokens"])
            m4.metric("Avg tokens/doc", round(dist["total_tokens"]/max(len(pdf),1), 1))

            fl, fr = st.columns(2)
            with fl:
                fig = px.histogram(
                    dist["word_counts"], nbins=30, title="Document-length distribution",
                    labels={"value": "Token count", "count": "# Documents"})
                st.plotly_chart(fig, use_container_width=True)
            with fr:
                term_df = pd.DataFrame(dist["most_common_20"], columns=["term", "freq"])
                fig2 = px.bar(term_df, x="term", y="freq", title="Top-20 corpus terms")
                fig2.update_layout(xaxis_tickangle=-40)
                st.plotly_chart(fig2, use_container_width=True)

            # ── Document profiling ────────────────────────────────────────────
            st.divider()
            st.subheader("Document profiling & keyword extraction")
            doc_sel = st.selectbox("Select a document", pdf["doc_id"].tolist())
            row_idx = pdf.index[pdf["doc_id"] == doc_sel][0]
            profile = preprocessing.profile_document(pdf.at[row_idx, "tokens"],
                                                     pdf.at[row_idx, "text"])
            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Chars",    profile["char_count"])
            p2.metric("Words",    profile["word_count"])
            p3.metric("Unique",   profile["unique_words"])
            p4.metric("Avg word len", profile["avg_word_length"])
            p5.metric("Lex diversity", profile["lexical_diversity"])

            if st.session_state.vectorizer is not None:
                kw = preprocessing.top_keywords(
                    st.session_state.vectorizer, st.session_state.tfidf_mat,
                    int(pdf.index.get_loc(row_idx)), top_n=12)
                if kw:
                    kw_df = pd.DataFrame(kw, columns=["term", "TF-IDF weight"])
                    fig_kw = px.bar(kw_df, x="term", y="TF-IDF weight",
                                    title="Top TF-IDF keywords for selected document")
                    st.plotly_chart(fig_kw, use_container_width=True)

            # ── Comparative analysis ──────────────────────────────────────────
            st.divider()
            st.subheader("Comparative analysis of preprocessing strategies")
            comp = preprocessing.compare_strategies(st.session_state.raw_df)
            st.dataframe(comp, use_container_width=True)
            fig_cmp = px.bar(comp, x="Strategy", y=["Total tokens", "Vocab size"],
                             barmode="group", title="Token & Vocabulary counts by strategy")
            st.plotly_chart(fig_cmp, use_container_width=True)
            st.info(
                "**Inference:** Stopword removal cuts vocabulary and total tokens "
                "significantly. Adding stemming further consolidates inflected forms "
                "into stems, reducing vocabulary by ~15–30% while preserving semantics."
            )

            # ── Document classification ───────────────────────────────────────
            st.divider()
            st.subheader("Document classification")
            label_col = next((c for c in st.session_state.raw_df.columns
                               if c.lower() in ("label","category","class","target","genre")), None)

            if label_col:
                st.write(f"Label column detected: **`{label_col}`** — supervised Naive Bayes classifier")
                if st.button("Train Naive Bayes classifier"):
                    with st.spinner("Training…"):
                        _, report_df = preprocessing.naive_bayes_classify(
                            st.session_state.tfidf_mat,
                            st.session_state.raw_df[label_col])
                    st.dataframe(report_df, use_container_width=True)
            else:
                st.write("No label column detected — using unsupervised **KMeans** clustering.")
                k_val = st.slider("Number of clusters (K)", 2, 10, 4)
                if st.button("Run KMeans clustering"):
                    with st.spinner("Clustering…"):
                        labels, _ = preprocessing.kmeans_cluster(
                            st.session_state.tfidf_mat, n_clusters=k_val)
                    cl_df = pdf[["doc_id", "title"]].copy()
                    cl_df["cluster"] = labels
                    st.session_state.proc_df["cluster"] = labels
                    fig_cl = px.histogram(cl_df, x="cluster",
                                          title="Documents per cluster",
                                          labels={"cluster": "Cluster ID"})
                    st.plotly_chart(fig_cl, use_container_width=True)
                    st.dataframe(cl_df, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: INDEX MANAGEMENT ───────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗂 Index Management":
    st.title("🗂 Index Management")

    if not corpus_ready():
        st.warning("Run preprocessing first on **Preprocessing & Mining**.")
    else:
        if st.button("🔨 Build / Rebuild Inverted Index", type="primary"):
            with st.spinner("Building index…"):
                idx  = indexing.build_inverted_index(st.session_state.proc_df)
                meta = indexing.build_metadata_store(st.session_state.proc_df)
                st.session_state.inv_index  = idx
                st.session_state.meta_store = meta
            st.success("✅ Inverted index built.")

        if st.session_state.inv_index:
            stats = indexing.index_stats(st.session_state.inv_index,
                                         st.session_state.meta_store)
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Documents",        stats["Documents"])
            s2.metric("Vocabulary size",  stats["Vocabulary size"])
            s3.metric("Total postings",   stats["Total postings"])
            s4.metric("Avg post/term",    stats["Avg postings / term"])
            s5.metric("Avg doc length",   stats["Avg document length"])

            st.divider()
            st.subheader("Term postings lookup")
            term_in = st.text_input("Enter a term to look up in the index")
            if term_in:
                from modules.preprocessing import tokenise as _tok
                clean = _tok(term_in, remove_stopwords=False, use_stemming=True)
                t = clean[0] if clean else term_in.lower()
                postings = indexing.lookup(st.session_state.inv_index, t)
                if postings:
                    post_df = (pd.DataFrame(list(postings.items()),
                                            columns=["doc_id", "term_freq"])
                               .sort_values("term_freq", ascending=False))
                    st.write(f"**{len(postings)}** documents contain `{t}`")
                    st.dataframe(post_df, use_container_width=True)
                    fig_post = px.bar(post_df.head(20), x="doc_id", y="term_freq",
                                      title=f"Term frequency of '{t}' across documents")
                    st.plotly_chart(fig_post, use_container_width=True)
                else:
                    st.info(f"Term `{t}` not found in the index.")

            st.divider()
            with st.expander("📋 Document metadata store (stored separately from content)"):
                meta_df = pd.DataFrame(st.session_state.meta_store).transpose()
                st.dataframe(meta_df, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: SEARCH INTERFACE ────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Search Interface":
    st.title("🔍 Search Interface")

    if not index_ready():
        st.warning("Build the inverted index first from **Index Management**.")
    else:
        col_q, col_eng = st.columns([3, 1])
        query  = col_q.text_input(
            "Search query",
            placeholder="e.g.  machine learning  |  deep learning AND neural  |  search NOT boolean"
        )
        engine = col_eng.radio("Engine", ["TF-IDF Cosine", "BM25"], horizontal=False)

        c1, c2, c3 = st.columns(3)
        top_k      = c1.slider("Top-K results", 3, 30, 10)
        use_bool   = c2.checkbox("Enable boolean filter (AND / NOT)", value=False)
        show_snip  = c3.checkbox("Show text snippet", value=True)

        if st.button("🔍 Search", type="primary") and query.strip():
            df_s = st.session_state.proc_df

            # Boolean pre-filter
            candidate_ids = set(df_s["doc_id"].tolist())
            if use_bool:
                candidate_ids = search_engine.boolean_filter(
                    query, st.session_state.inv_index, df_s["doc_id"].tolist())
                df_s = df_s[df_s["doc_id"].isin(candidate_ids)].reset_index(drop=True)

            if df_s.empty:
                st.info("No documents pass the boolean filter.")
            else:
                if engine == "TF-IDF Cosine":
                    sub_mat = st.session_state.vectorizer.transform(df_s["clean_text"])
                    results, elapsed = search_engine.tfidf_search(
                        query, st.session_state.vectorizer, sub_mat, df_s, top_k)
                else:
                    bm = search_engine.BM25(df_s["tokens"].tolist())
                    results, elapsed = bm.search(query, df_s, top_k)

                st.session_state.last_results = results
                st.session_state.last_query   = query
                st.session_state.search_log.append({
                    "timestamp": time.strftime("%H:%M:%S"),
                    "engine":    engine,
                    "query":     query,
                    "latency_ms":round(elapsed * 1000, 2),
                    "n_results": len(results),
                })

                st.success(f"**{len(results)}** results in **{elapsed*1000:.1f} ms**  "
                           f"(engine: {engine})")

                for r in results:
                    with st.container(border=True):
                        rc1, rc2 = st.columns([5, 1])
                        rc1.markdown(f"**#{r['rank']} — {r['title']}**")
                        rc2.metric("Score", r["score"])
                        st.caption(f"doc_id: `{r['doc_id']}`")
                        if show_snip:
                            st.write(r["snippet"] + ("…" if len(r["snippet"]) == 250 else ""))

        # ── Relevance judgment panel ──────────────────────────────────────
        if st.session_state.last_results:
            st.divider()
            st.subheader("✅ Mark relevant documents (for Evaluation)")
            st.caption(
                "Select the documents you consider relevant to this query. "
                "Results are saved and used in the Evaluation Dashboard."
            )
            q = st.session_state.last_query
            prev = st.session_state.judgments.get(q, set())
            options = [r["doc_id"] for r in st.session_state.last_results]
            selected = st.multiselect(
                f'Relevant docs for: "{q}"',
                options=options, default=list(prev)
            )
            if st.button("💾 Save relevance judgments"):
                st.session_state.judgments[q] = set(selected)
                st.success("Saved. Visit **Evaluation Dashboard** for full metrics.")

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: RANKING VISUALIZATION ──────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Ranking Visualization":
    st.title("📊 Ranking Visualization — PageRank & HITS")

    if not corpus_ready():
        st.warning("Run preprocessing first.")
    else:
        st.write(
            "Graph-based ranking complements query-dependent TF-IDF/BM25 scores by "
            "capturing *structural importance* of documents independent of the query."
        )
        with st.expander("ℹ️ About the graph construction"):
            st.write(
                "- **Crawled corpus** → approximate hyperlink graph (edges from depth ordering)\n"
                "- **Plain dataset** → document-similarity graph "
                "(edge when cosine similarity ≥ threshold)"
            )

        thresh = st.slider("Similarity threshold (for dataset mode)", 0.05, 0.60, 0.15, 0.05)
        alpha  = st.slider("PageRank damping factor α",              0.50, 0.99, 0.85, 0.01)

        if st.button("▶ Compute PageRank & HITS", type="primary"):
            df_p    = st.session_state.proc_df
            doc_ids = df_p["doc_id"].tolist()

            if st.session_state.crawl_meta:
                G = ranking.build_crawl_graph(st.session_state.crawl_meta)
                graph_type = "crawl hyperlink graph"
            else:
                G = ranking.build_similarity_graph(
                    st.session_state.tfidf_mat, doc_ids, threshold=thresh)
                graph_type = "document-similarity graph"

            pr            = ranking.compute_pagerank(G, alpha=alpha)
            hubs, auth    = ranking.compute_hits(G)
            meta          = (st.session_state.meta_store or
                             indexing.build_metadata_store(df_p))
            table         = ranking.ranking_table(pr, auth, hubs, meta)

            st.caption(f"Graph type: **{graph_type}** — "
                       f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            st.subheader("Top-15 documents by PageRank vs HITS Authority")
            st.dataframe(table, use_container_width=True)

            fig_rank = px.bar(
                table, x="title", y=["pagerank", "hits_authority"],
                barmode="group",
                title="PageRank vs HITS-Authority scores",
                labels={"value": "Score", "variable": "Algorithm"},
            )
            fig_rank.update_layout(xaxis_tickangle=-35, xaxis_title="")
            st.plotly_chart(fig_rank, use_container_width=True)

            # scatter: hub vs authority
            fig_ha = px.scatter(
                table, x="hits_hub", y="hits_authority",
                text="doc_id", size="pagerank",
                title="HITS: Hub score vs Authority score (bubble = PageRank)",
                labels={"hits_hub": "Hub score", "hits_authority": "Authority score"},
            )
            st.plotly_chart(fig_ha, use_container_width=True)

        st.divider()
        st.subheader("Why ranking matters")
        st.info(
            "Pure keyword matching (TF-IDF/BM25) retrieves documents containing query terms "
            "but ignores inter-document relationships. PageRank and HITS add a *popularity* "
            "or *authority* signal, boosting documents that are well-connected — analogous to "
            "how Google prioritises pages with many high-quality inbound links."
        )

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: RECOMMENDATION PANEL ───────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤝 Recommendation Panel":
    st.title("🤝 Recommendation Panel")

    if not corpus_ready():
        st.warning("Run preprocessing first.")
    else:
        df_r = st.session_state.proc_df
        mode = st.radio("Recommendation mode",
                         ["Content-based", "Collaborative", "Hybrid"], horizontal=True)
        top_k = st.slider("Top-K", 3, 15, 5)

        # ── Content-based ─────────────────────────────────────────────────
        if mode == "Content-based":
            st.caption("Recommends documents most similar in TF-IDF feature space.")
            doc_sel = st.selectbox("Reference document", df_r["doc_id"].tolist())
            if st.button("Get recommendations", type="primary"):
                idx = int(df_r.index[df_r["doc_id"] == doc_sel][0])
                recs = recommender.content_recommend(
                    idx, st.session_state.tfidf_mat, df_r, top_k)
                if recs.empty:
                    st.info("No similar documents found.")
                else:
                    st.dataframe(recs, use_container_width=True)
                    fig = px.bar(recs, x="title", y="similarity_score",
                                 title="Top-K similar documents (cosine similarity)",
                                 labels={"similarity_score": "Cosine similarity"})
                    fig.update_layout(xaxis_tickangle=-30, xaxis_title="")
                    st.plotly_chart(fig, use_container_width=True)

        # ── Collaborative ─────────────────────────────────────────────────
        elif mode == "Collaborative":
            st.caption(
                "Item-based collaborative filtering. Requires user/item/rating columns "
                "in the dataset (e.g. `user_id`, `item_id`, `rating`)."
            )
            u_col, i_col, r_col = recommender.detect_cf_columns(st.session_state.raw_df)
            if not all([u_col, i_col, r_col]):
                st.warning(
                    "No user/item/rating columns detected. "
                    "Please upload a ratings-style dataset with columns like "
                    "`user_id`, `item_id`, `rating` to use collaborative filtering."
                )
            else:
                st.success(f"Detected: user=`{u_col}`, item=`{i_col}`, rating=`{r_col}`")
                users = sorted(st.session_state.raw_df[u_col].unique())
                target = st.selectbox("Target user", users)
                if st.button("Get recommendations", type="primary"):
                    recs = recommender.collab_recommend(
                        st.session_state.raw_df, u_col, i_col, r_col, target, top_k)
                    st.dataframe(recs, use_container_width=True)
                    if not recs.empty:
                        fig = px.bar(recs, x="item", y="predicted_score",
                                     title=f"Top-K predicted items for user {target}")
                        st.plotly_chart(fig, use_container_width=True)

        # ── Hybrid ────────────────────────────────────────────────────────
        else:
            st.caption("Weighted blend of content-based and collaborative signals.")
            doc_sel = st.selectbox("Reference document", df_r["doc_id"].tolist())
            alpha   = st.slider("α — weight on content-based score", 0.0, 1.0, 0.6, 0.05)
            if st.button("Get recommendations", type="primary"):
                idx     = int(df_r.index[df_r["doc_id"] == doc_sel][0])
                u_col, i_col, r_col = recommender.detect_cf_columns(st.session_state.raw_df)
                cf_df   = None
                if all([u_col, i_col, r_col]):
                    users = st.session_state.raw_df[u_col].unique()
                    if len(users):
                        cf_raw = recommender.collab_recommend(
                            st.session_state.raw_df, u_col, i_col, r_col,
                            users[0], top_k=top_k * 3)
                        cf_df = cf_raw.rename(columns={"item": "doc_id",
                                                        "predicted_score": "collab_score"})
                recs = recommender.hybrid_recommend(
                    idx, st.session_state.tfidf_mat, df_r,
                    collab_df=cf_df, alpha=alpha, top_k=top_k)
                st.dataframe(recs, use_container_width=True)
                if not recs.empty and "hybrid_score" in recs.columns:
                    fig = px.bar(recs, x="title", y="hybrid_score",
                                 title=f"Hybrid Top-K (α={alpha})")
                    fig.update_layout(xaxis_tickangle=-30, xaxis_title="")
                    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: EVALUATION DASHBOARD ───────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Evaluation Dashboard":
    st.title("📈 Evaluation Dashboard")

    if not st.session_state.judgments:
        st.warning(
            "No relevance judgments saved yet.  \n"
            "Go to **Search Interface** → run a query → mark relevant documents → save."
        )
    elif not corpus_ready():
        st.warning("Preprocessing required.")
    else:
        queries = list(st.session_state.judgments.keys())
        q_sel   = st.selectbox("Select judged query", queries)
        rel_ids = st.session_state.judgments[q_sel]
        st.write(f"**Relevant documents marked:** {sorted(rel_ids) or '(none)'}")

        # Re-run search for ranked list
        res_tfidf, _ = search_engine.tfidf_search(
            q_sel, st.session_state.vectorizer,
            st.session_state.tfidf_mat, st.session_state.proc_df, top_k=25)
        ranked_tfidf = [r["doc_id"] for r in res_tfidf]

        res_bm25, _ = st.session_state.bm25.search(
            q_sel, st.session_state.proc_df, top_k=25) if st.session_state.bm25 else ([], 0)
        ranked_bm25 = [r["doc_id"] for r in res_bm25]

        k_vals = (3, 5, 10)
        rep_tfidf = evaluation.full_report(ranked_tfidf, rel_ids, k_vals)
        rep_bm25  = evaluation.full_report(ranked_bm25,  rel_ids, k_vals)
        rep_tfidf.insert(0, "Engine", "TF-IDF")
        rep_bm25.insert(0,  "Engine", "BM25")
        combined = pd.concat([rep_tfidf, rep_bm25], ignore_index=True)

        st.subheader("Metrics for selected query")
        st.dataframe(combined, use_container_width=True)

        # Grouped bar chart
        melted = combined.melt(id_vars="Engine", var_name="Metric", value_name="Score")
        fig_ev = px.bar(melted, x="Metric", y="Score", color="Engine", barmode="group",
                        title=f"IR metrics comparison for query: '{q_sel}'")
        fig_ev.update_layout(xaxis_tickangle=-40)
        st.plotly_chart(fig_ev, use_container_width=True)

        # ── Cross-query analysis ──────────────────────────────────────────
        if len(queries) > 1:
            st.divider()
            st.subheader("Cross-query comparative analysis")
            rows = []
            list_ranked, list_rel = [], []
            for q in queries:
                r, _ = search_engine.tfidf_search(
                    q, st.session_state.vectorizer,
                    st.session_state.tfidf_mat, st.session_state.proc_df, top_k=25)
                ranked_ids = [x["doc_id"] for x in r]
                rel        = st.session_state.judgments[q]
                list_ranked.append(ranked_ids)
                list_rel.append(rel)
                p, rc, f1 = evaluation.precision_recall_f1(ranked_ids, rel)
                rows.append({"Query": q[:40], "Precision": p, "Recall": rc, "F1": f1,
                              "AP": evaluation.average_precision(ranked_ids, rel),
                              "RR": evaluation.reciprocal_rank(ranked_ids, rel)})

            cmp = pd.DataFrame(rows)
            st.dataframe(cmp, use_container_width=True)

            em1, em2 = st.columns(2)
            em1.metric("MAP (Mean Avg Precision)",
                        evaluation.map_score(list_ranked, list_rel))
            em2.metric("MRR (Mean Reciprocal Rank)",
                        evaluation.mrr_score(list_ranked, list_rel))

            fig_cq = px.line(cmp, x="Query", y=["Precision", "Recall", "F1"],
                             markers=True, title="Precision / Recall / F1 across queries")
            st.plotly_chart(fig_cq, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ── PAGE: PERFORMANCE ANALYTICS ──────────────────────────────────────════════
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚡ Performance Analytics":
    st.title("⚡ Performance Analytics")

    if not st.session_state.search_log:
        st.info("No searches yet. Run queries from the **Search Interface**.")
    else:
        log_df = pd.DataFrame(st.session_state.search_log)
        al1, al2, al3 = st.columns(3)
        al1.metric("Total searches", len(log_df))
        al2.metric("Avg latency (ms)", round(log_df["latency_ms"].mean(), 2))
        al3.metric("Avg results returned", round(log_df["n_results"].mean(), 1))

        st.subheader("Search log")
        st.dataframe(log_df, use_container_width=True)

        fl, fr = st.columns(2)
        with fl:
            fig_lat = px.line(log_df, y="latency_ms", color="engine",
                              markers=True, title="Query latency (ms) over time",
                              labels={"index": "Search #", "latency_ms": "ms"})
            st.plotly_chart(fig_lat, use_container_width=True)
        with fr:
            fig_box = px.box(log_df, x="engine", y="latency_ms",
                             title="Latency distribution by engine")
            st.plotly_chart(fig_box, use_container_width=True)

    if st.session_state.crawl_stats:
        st.divider()
        st.subheader("Crawling performance")
        cs = st.session_state.crawl_stats
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("Pages fetched",    cs["pages_fetched"])
        cc2.metric("URLs visited",     cs["urls_visited"])
        cc3.metric("Dup URLs skipped", cs["duplicate_urls_skipped"])
        cc4.metric("Errors",           cs["errors"])

    if corpus_ready():
        st.divider()
        st.subheader("Index & matrix footprint")
        mat = st.session_state.tfidf_mat
        density = mat.nnz / (mat.shape[0] * mat.shape[1])
        ic1, ic2, ic3 = st.columns(3)
        ic1.metric("TF-IDF matrix shape",
                   f"{mat.shape[0]} × {mat.shape[1]}")
        ic2.metric("Non-zero entries", f"{mat.nnz:,}")
        ic3.metric("Sparsity", f"{(1-density)*100:.2f}%")

        if st.session_state.inv_index:
            top_terms = sorted(
                [(t, sum(v.values())) for t, v in st.session_state.inv_index.items()],
                key=lambda x: x[1], reverse=True)[:20]
            tt_df = pd.DataFrame(top_terms, columns=["term", "total_tf"])
            fig_tt = px.bar(tt_df, x="term", y="total_tf",
                            title="Top-20 highest-frequency index terms")
            fig_tt.update_layout(xaxis_tickangle=-40)
            st.plotly_chart(fig_tt, use_container_width=True)
