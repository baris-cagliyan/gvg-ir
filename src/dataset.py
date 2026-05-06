"""Load NFCorpus via ir-datasets, compute corpus statistics, and save artefacts.

Uses ir-datasets directly (no Java / Terrier needed) for dataset access.
PyTerrier is only required later when building inverted indexes.

Outputs:
    results/corpus_stats.txt    - corpus statistics
    data/documents.csv          - corpus documents
    data/topics.csv             - queries
    data/qrels.csv              - relevance judgments
    figures/doc_length_dist.png - document length histogram
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import ir_datasets

import argparse

from src.config import (
    DATA_DIR, FIGURES_DIR, RESULTS_DIR, DATASET_NAME
)

# ir-datasets uses the plain dataset id, without the "irds:" prefix
_IRDS_ID = DATASET_NAME.removeprefix("irds:")


def load_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dataset = ir_datasets.load(_IRDS_ID)

    docs = pd.DataFrame(
        {"docno": d.doc_id, "title": d.title, "text": d.text}
        for d in dataset.docs_iter()
    )

    topics = pd.DataFrame(
        {"qid": str(q.query_id), "query": q.text}
        for q in dataset.queries_iter()
    )

    qrels = pd.DataFrame(
        {"qid": str(r.query_id), "docno": r.doc_id, "label": r.relevance}
        for r in dataset.qrels_iter()
    )

    return docs, topics, qrels


def compute_stats(docs: pd.DataFrame, topics: pd.DataFrame, qrels: pd.DataFrame) -> dict:
    text_col = "text" if "text" in docs.columns else docs.columns[-1]

    lengths = docs[text_col].str.split().str.len()

    all_tokens = docs[text_col].str.lower().str.cat(sep=" ").split()
    vocab_size = len(set(all_tokens))

    rel_dist = qrels["label"].value_counts().sort_index().to_dict()

    return {
        "n_documents": len(docs),
        "n_queries": len(topics),
        "avg_doc_length": lengths.mean(),
        "min_doc_length": lengths.min(),
        "max_doc_length": lengths.max(),
        "total_tokens": lengths.sum(),
        "vocabulary_size": vocab_size,
        "relevance_distribution": rel_dist,
        "lengths": lengths,
    }


def save_stats(stats: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "corpus_stats.txt"
    lines = [
        "NFCorpus Statistics",
        "=" * 40,
        f"Documents          : {stats['n_documents']:,}",
        f"Queries            : {stats['n_queries']:,}",
        f"Avg document length: {stats['avg_doc_length']:.1f} words",
        f"Min document length: {stats['min_doc_length']}",
        f"Max document length: {stats['max_doc_length']}",
        f"Total tokens       : {stats['total_tokens']:,}",
        f"Vocabulary size    : {stats['vocabulary_size']:,}",
        "",
        "Relevance judgment distribution:",
    ]
    for label, count in stats["relevance_distribution"].items():
        lines.append(f"  label {label}: {count:,} judgments")

    text = "\n".join(lines)
    out.write_text(text)
    print(text)
    print(f"\n  -> saved to {out}")


def save_csvs(docs: pd.DataFrame, topics: pd.DataFrame, qrels: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    docs.to_csv(DATA_DIR / "documents.csv", index=False)
    topics.to_csv(DATA_DIR / "topics.csv", index=False)
    qrels.to_csv(DATA_DIR / "qrels.csv", index=False)
    print(f"\n  -> saved data/documents.csv  ({len(docs):,} rows)")
    print(f"  -> saved data/topics.csv     ({len(topics):,} rows)")
    print(f"  -> saved data/qrels.csv      ({len(qrels):,} rows)")


def plot_doc_lengths(lengths: "pd.Series") -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(lengths, bins=60, color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.set_title("NFCorpus — Document Length Distribution", fontsize=14)
    ax.set_xlabel("Document length (words)", fontsize=12)
    ax.set_ylabel("Number of documents", fontsize=12)
    ax.axvline(lengths.mean(), color="#DD4444", linestyle="--", linewidth=1.5,
               label=f"Mean = {lengths.mean():.0f}")
    ax.axvline(lengths.median(), color="#44AA44", linestyle="--", linewidth=1.5,
               label=f"Median = {lengths.median():.0f}")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = FIGURES_DIR / "doc_length_dist.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  -> saved figures/doc_length_dist.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Load NFCorpus, compute corpus statistics, and save artefacts."
    )
    p.add_argument("--data-dir",    type=Path, default=DATA_DIR,
                   help="Directory for CSV outputs (default: %(default)s)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="Directory for corpus_stats.txt (default: %(default)s)")
    p.add_argument("--figures-dir", type=Path, default=FIGURES_DIR,
                   help="Directory for figures (default: %(default)s)")
    p.add_argument("--dataset",     default=DATASET_NAME,
                   help="ir-datasets identifier (default: %(default)s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Allow callers to override module-level config via CLI
    global _IRDS_ID
    _IRDS_ID = args.dataset.removeprefix("irds:")

    print("Loading NFCorpus dataset...")
    docs, topics, qrels = load_dataset()

    print(f"\nDataFrame shapes — docs: {docs.shape}, topics: {topics.shape}, qrels: {qrels.shape}")
    print(f"Document columns: {list(docs.columns)}")
    print(f"Topics columns  : {list(topics.columns)}")
    print(f"Qrels columns   : {list(qrels.columns)}")

    print("\nComputing corpus statistics...")
    stats = compute_stats(docs, topics, qrels)

    print()
    save_stats(stats)
    save_csvs(docs, topics, qrels)
    plot_doc_lengths(stats["lengths"])


if __name__ == "__main__":
    main()
