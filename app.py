"""GVG-IR Streamlit demo — interactive search across S1–S5.

Run:
    streamlit run app.py

Requires that indexes and embeddings are already built:
    bash run_all.sh
or step by step:
    python src/dataset.py
    python src/indexing.py
    python src/retrieval.py
    python src/dense_retrieval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    BI_ENCODER_MODEL,
    CROSS_ENCODER_MODEL,
    DATA_DIR,
    INDEX_DIR,
    S1_INDEX_DIR,
    S2_INDEX_DIR,
    TOP_K_RERANK,
    RM3_FB_TERMS,
    RM3_FB_DOCS,
    RM3_ORIGINAL_WEIGHT,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="GVG-IR: From Sparse to Dense",
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# System metadata
# ---------------------------------------------------------------------------

SYSTEMS = {
    "S1 — BM25 baseline": "S1",
    "S2 — BM25 + preprocessing": "S2",
    "S3 — BM25 + preprocessing + RM3": "S3",
    "S4 — S3 + cross-encoder re-ranking": "S4",
    "S5 — Dense bi-encoder + FAISS": "S5",
}

SYSTEM_DESCRIPTIONS = {
    "S1": (
        "**S1 — BM25 baseline:** Lexical retrieval over an index built *without* stemming "
        "or stop word removal. Only lowercasing is applied."
    ),
    "S2": (
        "**S2 — BM25 + preprocessing:** BM25 over an index with Porter stemming and "
        "English stop word removal applied at both index and query time."
    ),
    "S3": (
        "**S3 — RM3 query expansion:** Pseudo-relevance feedback expands the query using "
        f"the top-{RM3_FB_DOCS} retrieved documents and {RM3_FB_TERMS} feedback terms, "
        f"then re-runs BM25 retrieval with the expanded query "
        f"(original weight = {RM3_ORIGINAL_WEIGHT})."
    ),
    "S4": (
        f"**S4 — Cross-encoder re-ranking:** Retrieves the top-{TOP_K_RERANK} candidates "
        f"using S3, then re-ranks them with a BERT-based cross-encoder "
        f"(`{CROSS_ENCODER_MODEL}`). Scores reflect cross-encoder logits."
    ),
    "S5": (
        f"**S5 — Dense retrieval:** Encodes queries and documents into unit-normalised "
        f"dense vectors using `{BI_ENCODER_MODEL}` and retrieves the nearest documents "
        "via a FAISS flat inner-product index (equivalent to cosine similarity). "
        "No inverted index or term matching is used."
    ),
}

# ---------------------------------------------------------------------------
# Cached resource loaders
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Initialising PyTerrier …")
def init_pyterrier():
    """Start the JVM exactly once for the Streamlit session."""
    import pyterrier as pt

    if not pt.java.started():
        pt.java.init()
    return pt


@st.cache_resource(show_spinner="Loading document metadata …")
def load_docs() -> pd.DataFrame:
    """Load document titles and abstracts from CSV cache or ir-datasets."""
    csv_path = DATA_DIR / "documents.csv"
    if csv_path.exists():
        docs = pd.read_csv(csv_path, dtype=str).fillna("")
        return docs
    # Fallback: load from ir-datasets (slower)
    from src.dataset import load_dataset

    docs, _, _ = load_dataset()
    return docs


@st.cache_resource(show_spinner="Loading BM25 index (S1) …")
def load_s1_pipeline():
    pt = init_pyterrier()
    import pyterrier as _pt

    retriever = _pt.terrier.Retriever(
        str(S1_INDEX_DIR),
        wmodel="BM25",
        num_results=1000,
        properties={"termpipelines": ""},
        metadata=["docno"],
    )
    return _pt.apply.query(lambda row: row["query"].lower()) >> retriever


@st.cache_resource(show_spinner="Loading BM25 index (S2) …")
def load_s2_pipeline():
    init_pyterrier()
    import pyterrier as _pt

    return _pt.terrier.Retriever(
        str(S2_INDEX_DIR),
        wmodel="BM25",
        num_results=1000,
        properties={"termpipelines": "Stopwords,PorterStemmer"},
        metadata=["docno"],
    )


@st.cache_resource(show_spinner="Loading RM3 pipeline (S3) …")
def load_s3_components():
    """Return (bm25_pipeline, rm3_rewriter) so we can capture expanded queries."""
    init_pyterrier()
    import pyterrier as _pt

    bm25 = _pt.terrier.Retriever(
        str(S2_INDEX_DIR),
        wmodel="BM25",
        num_results=1000,
        properties={"termpipelines": "Stopwords,PorterStemmer"},
        metadata=["docno"],
    )
    rm3 = _pt.rewrite.RM3(
        str(S2_INDEX_DIR),
        fb_terms=RM3_FB_TERMS,
        fb_docs=RM3_FB_DOCS,
        fb_lambda=RM3_ORIGINAL_WEIGHT,
    )
    return bm25, rm3


@st.cache_resource(show_spinner="Loading cross-encoder model (S4) …")
def load_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(CROSS_ENCODER_MODEL)


@st.cache_resource(show_spinner="Loading bi-encoder model + FAISS index (S5) …")
def load_dense_resources():
    import faiss
    from sentence_transformers import SentenceTransformer
    from src.dense_retrieval import cache_paths

    # Use the same slug-based cache paths as the CLI script (default: cosine)
    emb_path, faiss_path = cache_paths(DATA_DIR, INDEX_DIR, BI_ENCODER_MODEL, "cosine")

    if not emb_path.exists():
        raise FileNotFoundError(str(emb_path))
    if not faiss_path.exists():
        raise FileNotFoundError(str(faiss_path))

    model = SentenceTransformer(BI_ENCODER_MODEL)
    doc_embeddings = np.load(str(emb_path))
    faiss_index = faiss.read_index(str(faiss_path))
    return model, doc_embeddings, faiss_index


# ---------------------------------------------------------------------------
# Single-query retrieval helpers
# ---------------------------------------------------------------------------


def _query_df(query: str) -> pd.DataFrame:
    return pd.DataFrame([{"qid": "q1", "query": query}])


def retrieve_s1(query: str, top_k: int) -> pd.DataFrame:
    pipeline = load_s1_pipeline()
    results = pipeline.transform(_query_df(query))
    return results.head(top_k).reset_index(drop=True)


def retrieve_s2(query: str, top_k: int) -> pd.DataFrame:
    pipeline = load_s2_pipeline()
    results = pipeline.transform(_query_df(query))
    return results.head(top_k).reset_index(drop=True)


def retrieve_s3(query: str, top_k: int) -> tuple[pd.DataFrame, str | None]:
    """Returns (results_df, expanded_query_string_or_None)."""
    bm25, rm3 = load_s3_components()
    q_df = _query_df(query)

    # Run the first stage and capture expanded query
    after_rm3 = (bm25 >> rm3).transform(q_df)
    expanded_query = after_rm3["query"].iloc[0] if len(after_rm3) > 0 else None

    # Re-retrieve with expanded query
    results = bm25.transform(after_rm3)
    return results.head(top_k).reset_index(drop=True), expanded_query


def retrieve_s4(query: str, top_k: int, docs: pd.DataFrame) -> pd.DataFrame:
    """S3 top-100 candidates re-ranked by cross-encoder."""
    bm25, rm3 = load_s3_components()
    cross_encoder = load_cross_encoder()

    # Build doc lookup
    doc_lookup: dict[str, str] = {
        row["docno"]: f"{row.get('title', '') or ''} {row.get('text', '') or ''}".strip()
        for _, row in docs.iterrows()
    }

    q_df = _query_df(query)
    # Retrieve top-100 candidates using S3
    after_rm3 = (bm25 >> rm3).transform(q_df)
    candidates = bm25.transform(after_rm3).head(TOP_K_RERANK)

    query_text = query
    pairs = [
        (query_text, doc_lookup.get(docno, ""))
        for docno in candidates["docno"]
    ]
    scores = cross_encoder.predict(pairs, show_progress_bar=False)
    candidates = candidates.copy()
    candidates["score"] = scores
    candidates = candidates.sort_values("score", ascending=False).reset_index(drop=True)
    candidates["rank"] = range(1, len(candidates) + 1)
    return candidates.head(top_k)


def retrieve_s5(query: str, top_k: int, docs: pd.DataFrame) -> pd.DataFrame:
    """Dense bi-encoder + FAISS cosine retrieval for a single query.

    The FAISS index is a FlatIP index over unit-normalised embeddings, so the
    returned values are cosine similarities (higher = more similar).
    """
    model, _, faiss_index = load_dense_resources()
    docnos = docs["docno"].tolist()

    # Normalise the query embedding to match how documents were encoded
    q_vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")
    similarities, indices = faiss_index.search(q_vec, top_k)

    rows = []
    for rank, (sim, idx) in enumerate(zip(similarities[0], indices[0]), start=1):
        if idx < 0:
            continue
        rows.append({
            "qid": "q1",
            "docno": docnos[idx],
            "score": float(sim),   # cosine similarity, already in [-1, 1]
            "rank": rank,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Result display
# ---------------------------------------------------------------------------


def make_doc_lookup(docs: pd.DataFrame) -> dict[str, dict]:
    return {
        row["docno"]: {
            "title": row.get("title", "") or "",
            "text": row.get("text", "") or "",
        }
        for _, row in docs.iterrows()
    }


def display_results(
    results: pd.DataFrame,
    doc_lookup: dict[str, dict],
    show_snippets: bool,
    system_label: str,
) -> None:
    if results.empty:
        st.warning("No results returned for this query.")
        return

    for i, row in results.iterrows():
        docno = row["docno"]
        score = row.get("score", float("nan"))
        rank = i + 1
        meta = doc_lookup.get(docno, {"title": "", "text": ""})
        title = meta["title"] or docno
        text = meta["text"] or ""
        snippet = text[:300].rstrip() + ("…" if len(text) > 300 else "")

        with st.container():
            st.markdown(
                f"**Rank #{rank} — `{docno}`** &nbsp;&nbsp; "
                f"<span style='color:grey;font-size:0.85em;'>score: {score:.4f} · {system_label}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**{title}**")
            if show_snippets and snippet:
                st.caption(snippet)
                if len(text) > 300:
                    with st.expander("Full abstract"):
                        st.write(text)
            st.divider()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Search settings")

    system_label = st.selectbox("Retrieval system", list(SYSTEMS.keys()))
    system_id = SYSTEMS[system_label]

    top_k = st.selectbox("Results to show", [5, 10, 20, 50], index=1)

    show_snippets = st.checkbox("Show abstract snippets", value=True)
    show_explanation = st.checkbox("Show system explanation", value=True)

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

st.title("GVG-IR: From Sparse to Dense")
st.subheader("BM25, Query Expansion, and Neural Re-ranking on NFCorpus")
st.markdown(
    "This demo compares sparse, query-expanded, neural re-ranking, and dense retrieval "
    "systems on the NFCorpus biomedical IR benchmark."
)

if show_explanation:
    st.info(SYSTEM_DESCRIPTIONS[system_id])

query = st.text_input(
    "Enter your query",
    placeholder="e.g. vitamin D deficiency cancer risk",
)
search_clicked = st.button("Search", type="primary")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

if search_clicked:
    if not query.strip():
        st.warning("Please enter a query before searching.")
        st.stop()

    # Check prerequisites for sparse systems
    if system_id in ("S1", "S2", "S3", "S4"):
        if not S1_INDEX_DIR.exists() or not any(S1_INDEX_DIR.iterdir()):
            st.error(
                "**S1 index not found.** Run `python src/indexing.py` first, "
                "or `bash run_all.sh` to build all indexes."
            )
            st.stop()
        if system_id in ("S2", "S3", "S4") and (
            not S2_INDEX_DIR.exists() or not any(S2_INDEX_DIR.iterdir())
        ):
            st.error(
                "**S2 index not found.** Run `python src/indexing.py` first."
            )
            st.stop()

    if system_id == "S5":
        from src.dense_retrieval import cache_paths as _dense_cache_paths
        emb_path, faiss_path = _dense_cache_paths(DATA_DIR, INDEX_DIR, BI_ENCODER_MODEL, "cosine")
        if not emb_path.exists() or not faiss_path.exists():
            missing = []
            if not emb_path.exists():
                missing.append(str(emb_path))
            if not faiss_path.exists():
                missing.append(str(faiss_path))
            st.error(
                f"**Dense retrieval artifacts not found:** {', '.join(missing)}.\n\n"
                "Run `python src/dense_retrieval.py` or `bash run_all.sh`."
            )
            st.stop()

    # Initialise PyTerrier for sparse systems
    if system_id in ("S1", "S2", "S3", "S4"):
        try:
            init_pyterrier()
        except Exception as e:
            st.error(
                f"**PyTerrier / Java initialisation failed:** {e}\n\n"
                "Make sure Java JDK 11+ is installed and `JAVA_HOME` is set. "
                "See README for macOS setup instructions."
            )
            st.stop()

    # Load document metadata (needed for display and S4/S5)
    try:
        docs = load_docs()
    except Exception as e:
        st.error(
            f"**Failed to load document metadata:** {e}\n\n"
            "Run `python src/dataset.py` first."
        )
        st.stop()

    doc_lookup = make_doc_lookup(docs)

    with st.spinner(f"Searching with {system_label} …"):
        try:
            expanded_query_str: str | None = None

            if system_id == "S1":
                results = retrieve_s1(query, top_k)
            elif system_id == "S2":
                results = retrieve_s2(query, top_k)
            elif system_id == "S3":
                results, expanded_query_str = retrieve_s3(query, top_k)
            elif system_id == "S4":
                results = retrieve_s4(query, top_k, docs)
            else:  # S5
                results = retrieve_s5(query, top_k, docs)

        except FileNotFoundError as e:
            st.error(
                f"**Required file not found:** `{e}`\n\n"
                "Run `bash run_all.sh` to build all artifacts."
            )
            st.stop()
        except Exception as e:
            st.error(f"**Retrieval failed:** {e}")
            st.stop()

    # RM3 expansion info
    if system_id == "S3":
        if expanded_query_str and expanded_query_str != query:
            with st.expander("RM3 expanded query terms"):
                st.markdown(f"**Original query:** {query}")
                st.markdown(f"**Expanded query:** {expanded_query_str}")
                # The RM3 expansion is expressed as a weighted term string;
                # extract terms added beyond the original query words.
                orig_words = set(query.lower().split())
                added = [
                    t for t in expanded_query_str.split()
                    if not any(t.lower().startswith(w) for w in orig_words)
                    and not t.startswith("(") and not t.endswith(")")
                ]
                if added:
                    st.markdown("**Feedback terms added by RM3:** " + ", ".join(added[:15]))
        else:
            st.caption(
                "RM3 expansion is applied internally; expanded terms are not exposed "
                "by this pipeline."
            )

    if system_id == "S4":
        st.caption(
            f"S4 retrieved the top-{TOP_K_RERANK} candidates using S3, then re-ranked "
            f"them with `{CROSS_ENCODER_MODEL}`."
        )

    if system_id == "S5":
        st.caption(
            f"S5 encoded the query with `{BI_ENCODER_MODEL}` (unit-normalised) and "
            "retrieved nearest documents via FAISS flat inner-product search "
            "(cosine similarity)."
        )

    st.markdown(f"### Top-{min(top_k, len(results))} results for: *{query}*")
    display_results(results, doc_lookup, show_snippets, system_label)

    # Optional implementation details
    with st.expander("Implementation details"):
        st.markdown(
            f"| Parameter | Value |\n"
            f"|-----------|-------|\n"
            f"| System | {system_label} |\n"
            f"| Top-k shown | {top_k} |\n"
            f"| RM3 fb_terms | {RM3_FB_TERMS} |\n"
            f"| RM3 fb_docs | {RM3_FB_DOCS} |\n"
            f"| RM3 original weight | {RM3_ORIGINAL_WEIGHT} |\n"
            f"| Cross-encoder | `{CROSS_ENCODER_MODEL}` |\n"
            f"| Bi-encoder | `{BI_ENCODER_MODEL}` |\n"
            f"| S4 candidate pool | {TOP_K_RERANK} |\n"
        )
