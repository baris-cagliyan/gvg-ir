"""S5: Dense bi-encoder retrieval using sentence-transformers + FAISS.

Pipeline:
  1. Encode all NFCorpus documents into dense vectors (cached to data/doc_embeddings.npy)
  2. Build a FAISS flat L2 index (cached to indexes/faiss_index.bin)
  3. For each query, encode and find top-1000 nearest documents
  4. Save TREC run file to results/s5_run.txt

Run:
    python src/dense_retrieval.py
"""
from __future__ import annotations

import sys
import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import (
    BI_ENCODER_MODEL,
    DATA_DIR,
    INDEX_DIR,
    RESULTS_DIR,
    TOP_K_RETRIEVE,
)
from src.dataset import load_dataset

_EMB_PATH   = DATA_DIR  / "doc_embeddings.npy"
_FAISS_PATH = INDEX_DIR / "faiss_index.bin"


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def _doc_texts(docs: pd.DataFrame) -> list[str]:
    return [
        f"{str(row.get('title', '') or '')} {str(row.get('text', '') or '')}".strip()
        for _, row in docs.iterrows()
    ]


def encode_documents(docs: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    if _EMB_PATH.exists():
        print(f"  Loading cached embeddings from {_EMB_PATH}")
        return np.load(str(_EMB_PATH))

    texts = _doc_texts(docs)
    n = len(texts)
    print(f"  Encoding {n:,} documents with {BI_ENCODER_MODEL} ...")

    batch_size = 64
    embeddings: list[np.ndarray] = []
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        batch = texts[start : start + batch_size]
        vecs  = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        embeddings.append(vecs)
        done = min(start + batch_size, n)
        if done % 500 == 0 or done == n:
            elapsed = time.perf_counter() - t0
            print(f"    {done:>5}/{n}  ({elapsed:.1f}s elapsed)")

    matrix = np.vstack(embeddings).astype("float32")
    _EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(_EMB_PATH), matrix)
    print(f"  Embeddings saved -> {_EMB_PATH}  shape={matrix.shape}")
    return matrix


def encode_queries(topics: pd.DataFrame, model: SentenceTransformer) -> np.ndarray:
    texts = topics["query"].tolist()
    print(f"  Encoding {len(texts):,} queries ...")
    vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return vecs.astype("float32")


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(doc_embeddings: np.ndarray) -> faiss.IndexFlatL2:
    if _FAISS_PATH.exists():
        print(f"  Loading cached FAISS index from {_FAISS_PATH}")
        return faiss.read_index(str(_FAISS_PATH))

    dim = doc_embeddings.shape[1]
    print(f"  Building FAISS FlatL2 index  (dim={dim}, docs={len(doc_embeddings):,}) ...")
    index = faiss.IndexFlatL2(dim)
    index.add(doc_embeddings)
    _FAISS_PATH.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(_FAISS_PATH))
    print(f"  FAISS index saved -> {_FAISS_PATH}  ({index.ntotal:,} vectors)")
    return index


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def dense_retrieve(
    topics: pd.DataFrame,
    query_embeddings: np.ndarray,
    doc_index: faiss.IndexFlatL2,
    docnos: list[str],
    top_k: int = TOP_K_RETRIEVE,
) -> pd.DataFrame:
    print(f"  Searching FAISS for top-{top_k} per query ...")
    t0 = time.perf_counter()
    distances, indices = doc_index.search(query_embeddings, top_k)
    elapsed = time.perf_counter() - t0
    print(f"  FAISS search done in {elapsed:.2f}s")

    rows: list[dict] = []
    for q_idx, (row, dists, idxs) in enumerate(
        zip(topics.itertuples(index=False), distances, indices)
    ):
        qid = str(row.qid)
        for rank, (dist, doc_idx) in enumerate(zip(dists, idxs), start=1):
            if doc_idx < 0:   # FAISS returns -1 when fewer results exist
                continue
            # Convert L2 distance to a score (lower distance = higher score)
            rows.append({
                "qid":   qid,
                "docno": docnos[doc_idx],
                "score": float(-dist),   # negate so higher = better
                "rank":  rank,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# TREC run writer
# ---------------------------------------------------------------------------

def write_trec_run(results: pd.DataFrame, path: Path, run_name: str = "S5-Dense") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for _, row in results.iterrows():
            fh.write(
                f"{row['qid']} Q0 {row['docno']} {row['rank']} {row['score']:.6f} {run_name}\n"
            )
    print(f"  Saved -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="S5: Dense bi-encoder retrieval with sentence-transformers + FAISS."
    )
    p.add_argument("--model",       default=BI_ENCODER_MODEL,
                   help="HuggingFace sentence-transformers model ID (default: %(default)s)")
    p.add_argument("--data-dir",    type=Path, default=DATA_DIR,
                   help="Directory for cached embeddings (default: %(default)s)")
    p.add_argument("--index-dir",   type=Path, default=INDEX_DIR,
                   help="Directory for FAISS index (default: %(default)s)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="Directory for TREC run file (default: %(default)s)")
    p.add_argument("--top-k",       type=int, default=TOP_K_RETRIEVE,
                   help="Number of documents to retrieve per query (default: %(default)s)")
    p.add_argument("--rebuild",     action="store_true",
                   help="Recompute embeddings and index even if cached files exist")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    global _EMB_PATH, _FAISS_PATH
    _EMB_PATH   = args.data_dir  / "doc_embeddings.npy"
    _FAISS_PATH = args.index_dir / "faiss_index.bin"

    if args.rebuild:
        _EMB_PATH.unlink(missing_ok=True)
        _FAISS_PATH.unlink(missing_ok=True)

    print("Loading NFCorpus dataset ...")
    docs, topics, _ = load_dataset()
    docnos = docs["docno"].tolist()

    print(f"\nLoading bi-encoder model: {args.model}")
    model = SentenceTransformer(args.model)

    print("\nDocument encoding")
    doc_embeddings = encode_documents(docs, model)

    print("\nFAISS index")
    faiss_index = build_faiss_index(doc_embeddings)

    print("\nQuery encoding")
    query_embeddings = encode_queries(topics, model)

    print("\nRetrieval")
    results = dense_retrieve(topics, query_embeddings, faiss_index, docnos, top_k=args.top_k)
    print(f"  Total rows: {len(results):,}  "
          f"(avg {len(results)/len(topics):.0f} docs/query)")

    out = args.results_dir / "s5_run.txt"
    write_trec_run(results, out, run_name="S5-Dense")


if __name__ == "__main__":
    main()
