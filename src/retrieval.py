"""Retrieval pipelines for S1, S2, S3, and S4.

S1 — BM25 over s1_index (no preprocessing)
S2 — BM25 over s2_index with Porter stemming + English stop word removal
S3 — S2 + RM3 pseudo-relevance feedback query expansion
S4 — S3 top-100 candidates re-ranked by a BERT cross-encoder

All pipelines save TREC-formatted run files to results/.

Run:
    python src/retrieval.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse

import pandas as pd
import pyterrier as pt
from sentence_transformers import CrossEncoder

from src.config import (
    CROSS_ENCODER_MODEL,
    RESULTS_DIR,
    S1_INDEX_DIR,
    S2_INDEX_DIR,
    TOP_K_RETRIEVE,
    TOP_K_RERANK,
    RM3_FB_TERMS,
    RM3_FB_DOCS,
    RM3_ORIGINAL_WEIGHT,
)
from src.dataset import load_dataset


def init_pt() -> None:
    if not pt.java.started():
        pt.java.init()


def load_topics():
    _, topics, _ = load_dataset()
    return topics


def build_s1(num_results: int = TOP_K_RETRIEVE):
    """BM25 over the no-preprocessing index; lowercase only, no stemming/stopwords."""
    retriever = pt.terrier.Retriever(
        str(S1_INDEX_DIR),
        wmodel="BM25",
        num_results=num_results,
        # empty termpipelines = no stemming, no stopword removal
        # (lowercasing is handled by the apply step before this)
        properties={"termpipelines": ""},
        metadata=["docno"],
    )
    return pt.apply.query(lambda row: row["query"].lower()) >> retriever


def build_s2(num_results: int = TOP_K_RETRIEVE) -> pt.terrier.Retriever:
    """BM25 over the preprocessed index; queries run through the same pipeline."""
    return pt.terrier.Retriever(
        str(S2_INDEX_DIR),
        wmodel="BM25",
        num_results=num_results,
        # Stopwords pipeline lowercases before stop word removal and stemming
        properties={"termpipelines": "Stopwords,PorterStemmer"},
        metadata=["docno"],
    )


def build_s3(num_results: int = TOP_K_RETRIEVE):
    """S2 + RM3 pseudo-relevance feedback query expansion, then re-retrieve."""
    bm25 = build_s2(num_results=num_results)
    rm3  = pt.rewrite.RM3(
        str(S2_INDEX_DIR),
        fb_terms=RM3_FB_TERMS,
        fb_docs=RM3_FB_DOCS,
        fb_lambda=RM3_ORIGINAL_WEIGHT,
    )
    return bm25 >> rm3 >> bm25


def save_expanded_query_examples(topics, n: int = 3) -> None:
    """Run RM3 expansion on the first n topics and save the expanded queries."""
    bm25 = build_s2(num_results=TOP_K_RETRIEVE)
    rm3  = pt.rewrite.RM3(
        str(S2_INDEX_DIR),
        fb_terms=RM3_FB_TERMS,
        fb_docs=RM3_FB_DOCS,
        fb_lambda=RM3_ORIGINAL_WEIGHT,
    )
    expand_pipe = bm25 >> rm3

    sample = topics.head(n).copy()
    expanded = expand_pipe.transform(sample)

    lines = ["RM3 Expanded Query Examples", "=" * 50, ""]
    for _, row in expanded.iterrows():
        original = topics.loc[topics["qid"] == row["qid"], "query"].iloc[0]
        lines += [
            f"QID   : {row['qid']}",
            f"Before: {original}",
            f"After : {row['query']}",
            "",
        ]

    text = "\n".join(lines)
    print("\n" + text)

    out = RESULTS_DIR / "expanded_query_examples.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"  Saved -> {out}")


def build_s4(docs: pd.DataFrame, topics: pd.DataFrame, num_candidates: int = TOP_K_RERANK):
    """S3 top-100 candidates re-ranked by a BERT cross-encoder.

    The cross-encoder scores each (query, document) pair using the original
    natural-language query text from `topics`. S3 rewrites the query column
    with RM3 term weights, so the original query must be looked up separately.
    """
    original_query: dict[str, str] = {
        str(row["qid"]): str(row["query"])
        for _, row in topics.iterrows()
    }
    doc_lookup: dict[str, str] = {
        row["docno"]: f"{row.get('title', '') or ''} {row.get('text', '') or ''}".strip()
        for _, row in docs.iterrows()
    }
    s3_candidates = build_s3(num_results=num_candidates)
    model = CrossEncoder(CROSS_ENCODER_MODEL)

    def rerank(result_df: pd.DataFrame) -> pd.DataFrame:
        reranked_parts = []
        for qid, group in result_df.groupby("qid", sort=False):
            query_text = original_query.get(str(qid), group["query"].iloc[0])
            pairs = [(query_text, doc_lookup.get(docno, "")) for docno in group["docno"]]
            scores = model.predict(pairs, show_progress_bar=False)
            out = group.copy()
            out["score"] = scores
            out = out.sort_values("score", ascending=False).reset_index(drop=True)
            out["rank"] = range(1, len(out) + 1)
            reranked_parts.append(out)
        return pd.concat(reranked_parts, ignore_index=True)

    return s3_candidates >> pt.apply.generic(rerank)


def run_and_save(pipeline, topics, run_path: Path, tag: str) -> None:
    print(f"  Running {tag} over {len(topics)} queries...")
    results = pipeline.transform(topics)
    print(f"  Retrieved {len(results):,} rows  "
          f"(avg {len(results)/len(topics):.0f} docs/query)")
    run_path.parent.mkdir(parents=True, exist_ok=True)
    pt.io.write_results(results, str(run_path), format="trec", run_name=tag)
    print(f"  Saved -> {run_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run BM25 (S1/S2), RM3 (S3), and cross-encoder (S4) retrieval pipelines."
    )
    p.add_argument("--index-dir",   type=Path, default=None,
                   help="Override root index directory")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="Directory for TREC run files (default: %(default)s)")
    p.add_argument("--systems",     nargs="+", default=["S1", "S2", "S3", "S4"],
                   choices=["S1", "S2", "S3", "S4"],
                   help="Which systems to run (default: all)")
    p.add_argument("--cross-encoder-model", default=CROSS_ENCODER_MODEL,
                   help="HuggingFace cross-encoder model ID (default: %(default)s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out  = args.results_dir
    out.mkdir(parents=True, exist_ok=True)

    # Allow index-dir override to propagate into build functions by monkey-patching
    # the module-level paths that build_s* functions close over.
    global S1_INDEX_DIR, S2_INDEX_DIR, CROSS_ENCODER_MODEL
    if args.index_dir:
        S1_INDEX_DIR = args.index_dir / "s1_index"
        S2_INDEX_DIR = args.index_dir / "s2_index"
    CROSS_ENCODER_MODEL = args.cross_encoder_model

    init_pt()
    docs, topics, _ = load_dataset()
    systems = set(args.systems)

    if "S1" in systems:
        print("\n" + "=" * 50)
        print("S1 — BM25, no preprocessing")
        run_and_save(build_s1(), topics, out / "s1_run.txt", tag="S1-BM25")

    if "S2" in systems:
        print("\n" + "=" * 50)
        print("S2 — BM25 + Porter stemming + stop words")
        run_and_save(build_s2(), topics, out / "s2_run.txt", tag="S2-BM25-PP")

    if "S3" in systems:
        print("\n" + "=" * 50)
        print("S3 — S2 + RM3 query expansion")
        run_and_save(build_s3(), topics, out / "s3_run.txt", tag="S3-RM3")
        print("\n" + "=" * 50)
        print("RM3 expanded query examples (first 3 topics)")
        save_expanded_query_examples(topics, n=3)

    if "S4" in systems:
        print("\n" + "=" * 50)
        print(f"S4 — S3 top-{TOP_K_RERANK} re-ranked by cross-encoder ({CROSS_ENCODER_MODEL})")
        run_and_save(build_s4(docs, topics), topics, out / "s4_run.txt", tag="S4-CrossEnc")

    print("\n" + "=" * 50)
    print("Done. Run files written to results/")


if __name__ == "__main__":
    main()
