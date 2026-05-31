"""S5: Dense bi-encoder retrieval using sentence-transformers + FAISS.

Encodes documents and queries with a sentence-transformer model, builds a
FAISS index, and retrieves the nearest documents per query. Results are
written in TREC format.

Cache filenames include the model slug and similarity mode, so switching
--model or --similarity never silently reuses stale embeddings.

Run:
    python src/dense_retrieval.py
    python src/dense_retrieval.py --similarity l2
    python src/dense_retrieval.py --rebuild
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


# ---------------------------------------------------------------------------
# Cache-path helpers
# ---------------------------------------------------------------------------

def _model_slug(model_name: str) -> str:
    """Convert a HuggingFace model ID to a filesystem-safe string."""
    return model_name.replace("/", "__")


def cache_paths(
    data_dir: Path,
    index_dir: Path,
    model_name: str,
    similarity: str,
) -> tuple[Path, Path]:
    """Return (embeddings_path, faiss_index_path) for the given configuration."""
    slug = f"{_model_slug(model_name)}_{similarity}"
    emb_path   = data_dir  / f"doc_embeddings_{slug}.npy"
    faiss_path = index_dir / f"faiss_index_{slug}.bin"
    return emb_path, faiss_path


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def _doc_texts(docs: pd.DataFrame) -> list[str]:
    return [
        f"{str(row.get('title', '') or '')} {str(row.get('text', '') or '')}".strip()
        for _, row in docs.iterrows()
    ]


def encode_documents(
    docs: pd.DataFrame,
    model: SentenceTransformer,
    model_name: str,
    normalize: bool,
    emb_path: Path,
) -> np.ndarray:
    if emb_path.exists():
        print(f"  Loading cached embeddings from {emb_path}")
        return np.load(str(emb_path))

    texts = _doc_texts(docs)
    n = len(texts)
    norm_label = "normalised" if normalize else "raw"
    print(f"  Encoding {n:,} documents with {model_name} ({norm_label}) ...")

    batch_size = 64
    embeddings: list[np.ndarray] = []
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        batch = texts[start : start + batch_size]
        vecs  = model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        embeddings.append(vecs)
        done = min(start + batch_size, n)
        if done % 500 == 0 or done == n:
            elapsed = time.perf_counter() - t0
            print(f"    {done:>5}/{n}  ({elapsed:.1f}s elapsed)")

    matrix = np.vstack(embeddings).astype("float32")
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(emb_path), matrix)
    print(f"  Embeddings saved -> {emb_path}  shape={matrix.shape}")
    return matrix


def encode_queries(
    topics: pd.DataFrame,
    model: SentenceTransformer,
    normalize: bool,
) -> np.ndarray:
    texts = topics["query"].tolist()
    print(f"  Encoding {len(texts):,} queries ...")
    vecs = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )
    return vecs.astype("float32")


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(
    doc_embeddings: np.ndarray,
    similarity: str,
    faiss_path: Path,
) -> faiss.Index:
    if faiss_path.exists():
        print(f"  Loading cached FAISS index from {faiss_path}")
        return faiss.read_index(str(faiss_path))

    dim = doc_embeddings.shape[1]
    if similarity == "cosine":
        # Cosine similarity = inner product on unit-norm vectors
        print(f"  Building FAISS FlatIP index  (dim={dim}, docs={len(doc_embeddings):,}) ...")
        index = faiss.IndexFlatIP(dim)
    else:
        print(f"  Building FAISS FlatL2 index  (dim={dim}, docs={len(doc_embeddings):,}) ...")
        index = faiss.IndexFlatL2(dim)

    index.add(doc_embeddings)
    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_path))
    print(f"  FAISS index saved -> {faiss_path}  ({index.ntotal:,} vectors)")
    return index


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def dense_retrieve(
    topics: pd.DataFrame,
    query_embeddings: np.ndarray,
    doc_index: faiss.Index,
    docnos: list[str],
    similarity: str,
    top_k: int = TOP_K_RETRIEVE,
) -> pd.DataFrame:
    print(f"  Searching FAISS ({similarity}) for top-{top_k} per query ...")
    t0 = time.perf_counter()
    values, indices = doc_index.search(query_embeddings, top_k)
    elapsed = time.perf_counter() - t0
    print(f"  FAISS search done in {elapsed:.2f}s")

    rows: list[dict] = []
    for row, vals, idxs in zip(topics.itertuples(index=False), values, indices):
        qid = str(row.qid)
        for rank, (val, doc_idx) in enumerate(zip(vals, idxs), start=1):
            if doc_idx < 0:   # FAISS returns -1 when fewer results exist
                continue
            if similarity == "cosine":
                score = float(val)          # IP on unit vectors = cosine similarity
            else:
                score = float(-val)         # negate L2 distance so higher = better
            rows.append({
                "qid":   qid,
                "docno": docnos[doc_idx],
                "score": score,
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
    p.add_argument("--similarity",  default="cosine", choices=["cosine", "l2"],
                   help="Similarity mode: 'cosine' (normalised IP) or 'l2' (default: cosine)")
    p.add_argument("--data-dir",    type=Path, default=DATA_DIR,
                   help="Directory for cached embeddings (default: %(default)s)")
    p.add_argument("--index-dir",   type=Path, default=INDEX_DIR,
                   help="Directory for FAISS index (default: %(default)s)")
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="Directory for TREC run file (default: %(default)s)")
    p.add_argument("--top-k",       type=int, default=TOP_K_RETRIEVE,
                   help="Number of documents to retrieve per query (default: %(default)s)")
    p.add_argument("--output",      default="s5_run.txt",
                   help="Run file name inside --results-dir (default: %(default)s)")
    p.add_argument("--run-name",    default="S5-Dense",
                   help="TREC run tag written into the run file (default: %(default)s)")
    p.add_argument("--rebuild",     action="store_true",
                   help="Recompute embeddings and index even if cached files exist")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    normalize = (args.similarity == "cosine")
    emb_path, faiss_path = cache_paths(
        args.data_dir, args.index_dir, args.model, args.similarity
    )

    if args.rebuild:
        emb_path.unlink(missing_ok=True)
        faiss_path.unlink(missing_ok=True)

    print("Loading NFCorpus dataset ...")
    docs, topics, _ = load_dataset()
    docnos = docs["docno"].tolist()

    print(f"\nLoading bi-encoder model: {args.model}")
    model = SentenceTransformer(args.model)

    print("\nDocument encoding")
    doc_embeddings = encode_documents(docs, model, args.model, normalize, emb_path)

    print("\nFAISS index")
    faiss_index = build_faiss_index(doc_embeddings, args.similarity, faiss_path)

    print("\nQuery encoding")
    query_embeddings = encode_queries(topics, model, normalize)

    print("\nRetrieval")
    results = dense_retrieve(
        topics, query_embeddings, faiss_index, docnos, args.similarity, top_k=args.top_k
    )
    print(f"  Total rows: {len(results):,}  "
          f"(avg {len(results)/len(topics):.0f} docs/query)")

    out = args.results_dir / args.output
    write_trec_run(results, out, run_name=args.run_name)


if __name__ == "__main__":
    main()
