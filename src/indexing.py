"""Build Terrier inverted indexes for S1 and S2.

Requires Java (JDK 11+). Install via: brew install openjdk

S1 — no stemming, no stop word removal (raw BM25 baseline)
S2 — EnglishTokeniser + Porter stemmer + English stop words

Documents are indexed over the concatenated title + text (abstract) field.
Both indexes use PyTerrier's IterDictIndexer.

Run:
    SSL_CERT_FILE=$(python3 -c "import certifi; print(certifi.where())") \\
        python3 src/indexing.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pyterrier as pt

from src.config import (
    DATASET_NAME, S1_INDEX_DIR, S2_INDEX_DIR,
)
from src.dataset import load_dataset

_SENTINEL = "data.properties"  # Terrier always writes this when an index is complete


def _index_exists(index_dir: Path) -> bool:
    return (index_dir / _SENTINEL).exists()


def _docs_iter(docs):
    """Yield dicts with 'docno' and 'text' (title + abstract concatenated)."""
    for _, row in docs.iterrows():
        title = str(row.get("title", "") or "")
        body = str(row.get("text", "") or "")
        yield {"docno": row["docno"], "text": f"{title} {body}".strip()}


def build_index(
    name: str,
    index_dir: Path,
    docs,
    stemmer: str,
    stopwords: str,
    tokeniser: str = "EnglishTokeniser",
) -> pt.IndexRef:
    """Build a single Terrier index and return its IndexRef."""
    index_dir.mkdir(parents=True, exist_ok=True)
    indexer = pt.IterDictIndexer(
        str(index_dir),
        stemmer=stemmer,
        stopwords=stopwords,
        tokeniser=tokeniser,
        overwrite=True,
        fields=["text"],      # required for BM25 field statistics
        meta={"docno": 26},   # max docno length; 26 chars covers NFCorpus ids
    )
    t0 = time.perf_counter()
    index_ref = indexer.index(_docs_iter(docs))
    elapsed = time.perf_counter() - t0
    print(f"  built in {elapsed:.1f}s")
    return index_ref


def print_index_stats(name: str, index_dir: Path) -> None:
    index = pt.IndexFactory.of(str(index_dir))
    stats = index.getCollectionStatistics()
    n_docs = stats.getNumberOfDocuments()
    n_terms = stats.getNumberOfUniqueTerms()
    n_postings = stats.getNumberOfPostings()
    print(f"  Documents indexed : {n_docs:,}")
    print(f"  Unique terms      : {n_terms:,}")
    print(f"  Total postings    : {n_postings:,}")


def init_pyterrier() -> None:
    if not pt.java.started():
        pt.init()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build Terrier inverted indexes for S1 (no preprocessing) and S2 (Porter + stopwords)."
    )
    p.add_argument("--index-dir", type=Path, default=None,
                   help="Override root index directory (default: indexes/ from config)")
    p.add_argument("--rebuild", action="store_true",
                   help="Force rebuild even if index already exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    s1_dir = (args.index_dir / "s1_index") if args.index_dir else S1_INDEX_DIR
    s2_dir = (args.index_dir / "s2_index") if args.index_dir else S2_INDEX_DIR

    print("Initialising PyTerrier / Terrier JVM...")
    init_pyterrier()

    print("\nLoading NFCorpus documents...")
    docs, _, _ = load_dataset()
    print(f"  {len(docs):,} documents loaded")

    # ------------------------------------------------------------------ S1
    print(f"\n{'='*50}")
    print("S1 — BM25 baseline (no preprocessing)")
    print(f"  index dir: {s1_dir}")
    if _index_exists(s1_dir) and not args.rebuild:
        print("  index already exists, skipping build")
    else:
        print("  building index...")
        build_index(
            name="S1",
            index_dir=s1_dir,
            docs=docs,
            stemmer="none",
            stopwords="none",
            tokeniser="EnglishTokeniser",
        )
    print_index_stats("S1", s1_dir)

    # ------------------------------------------------------------------ S2
    print(f"\n{'='*50}")
    print("S2 — BM25 + Porter stemming + stop word removal")
    print(f"  index dir: {s2_dir}")
    if _index_exists(s2_dir) and not args.rebuild:
        print("  index already exists, skipping build")
    else:
        print("  building index...")
        build_index(
            name="S2",
            index_dir=s2_dir,
            docs=docs,
            stemmer="PorterStemmer",
            stopwords="terrier",
            tokeniser="EnglishTokeniser",
        )
    print_index_stats("S2", s2_dir)

    print(f"\n{'='*50}")
    print("Done. Both indexes are ready.")


if __name__ == "__main__":
    main()
