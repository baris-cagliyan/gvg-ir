"""Dense retrieval ablation: compare multiple bi-encoder models on NFCorpus.

Compares three sentence-transformer models under identical FAISS cosine
similarity settings. Each model is run in a separate subprocess to avoid
shared state between PyTorch encoder sessions.

The main S5 run file (s5_run.txt) and evaluation.csv are not modified.

Run:
    python src/dense_ablation.py            # run all three models
    python src/dense_ablation.py --eval-only  # evaluate existing run files only
    python src/dense_ablation.py --rebuild  # force re-encoding
"""
from __future__ import annotations

import sys
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ir_measures
import pandas as pd

from src.config import (
    DATA_DIR,
    INDEX_DIR,
    RESULTS_DIR,
    TOP_K_RETRIEVE,
)

VARIANTS: list[dict] = [
    {
        "label":    "msmarco-distilbert-base-v3",
        "model":    "sentence-transformers/msmarco-distilbert-base-v3",
        "run_file": "s5_msmarco_run.txt",
        "run_tag":  "S5-msmarco",
    },
    {
        "label":    "S-PubMedBert-MS-MARCO",
        "model":    "pritamdeka/S-PubMedBert-MS-MARCO",
        "run_file": "s5_pubmedbert_msmarco_run.txt",
        "run_tag":  "S5-pubmedbert-msmarco",
    },
    {
        "label":    "pubmedbert-base-embeddings",
        "model":    "NeuML/pubmedbert-base-embeddings",
        "run_file": "s5_pubmedbert_embeddings_run.txt",
        "run_tag":  "S5-pubmedbert-emb",
    },
]

_SIMILARITY = "cosine"
_METRICS    = [ir_measures.MAP, ir_measures.nDCG @ 10]


# ---------------------------------------------------------------------------
# Per-variant retrieval  (subprocess — avoids OMP/JVM/PyTorch conflicts)
# ---------------------------------------------------------------------------

def run_variant(
    variant: dict,
    data_dir: Path,
    index_dir: Path,
    results_dir: Path,
    top_k: int,
    rebuild: bool,
) -> None:
    """Invoke dense_retrieval.py in a fresh subprocess for one model variant.

    Each variant runs in its own process so that model weights and thread
    pools are not shared between encoder sessions.
    """
    cmd = [
        sys.executable, str(ROOT / "src" / "dense_retrieval.py"),
        "--model",       variant["model"],
        "--similarity",  _SIMILARITY,
        "--data-dir",    str(data_dir),
        "--index-dir",   str(index_dir),
        "--results-dir", str(results_dir),
        "--top-k",       str(top_k),
        "--output",      variant["run_file"],
        "--run-name",    variant["run_tag"],
    ]
    if rebuild:
        cmd.append("--rebuild")

    print(f"\n{'='*56}")
    print(f"  Model: {variant['model']}")
    print(f"  Output: {results_dir / variant['run_file']}")
    print(f"{'='*56}")
    result = subprocess.run(cmd, check=True)  # inherits stdout/stderr


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _read_trec(path: Path) -> pd.DataFrame:
    """Read a TREC run file without PyTerrier (avoids JVM/OMP conflicts)."""
    return pd.read_csv(
        path, sep=r"\s+", header=None,
        names=["query_id", "_Q0", "doc_id", "rank", "score", "run_name"],
        dtype={"query_id": str, "doc_id": str},
    )[["query_id", "doc_id", "score", "rank"]]


def evaluate_variants(
    variants: list[dict],
    results_dir: Path,
    qrels: pd.DataFrame,
) -> pd.DataFrame:
    qrels_ir = qrels.rename(
        columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"}
    )
    evaluator = ir_measures.evaluator(_METRICS, qrels_ir)

    rows = []
    for v in variants:
        path = results_dir / v["run_file"]
        if not path.exists():
            print(f"  [SKIP] {v['label']}: {path} not found")
            continue

        run_ir = _read_trec(path)
        agg = {str(k): v_val for k, v_val in evaluator.calc_aggregate(run_ir).items()}

        rows.append({
            "Model":    v["label"],
            "MAP":      round(agg.get("AP",      0), 4),
            "NDCG@10":  round(agg.get("nDCG@10", 0), 4),
        })

    return pd.DataFrame(rows)


def print_table(df: pd.DataFrame) -> None:
    col_widths = [38, 8, 10]
    cols = ["Model", "MAP", "NDCG@10"]
    header = "".join(c.ljust(w) for c, w in zip(cols, col_widths))
    sep    = "-" * sum(col_widths)

    print("\nDense model ablation results (NFCorpus test, cosine similarity)")
    print(header)
    print(sep)

    if df.empty:
        print("  (no run files found — run without --eval-only first)")
        print(sep)
        return

    best_map  = df["MAP"].max()
    best_ndcg = df["NDCG@10"].max()

    for _, row in df.iterrows():
        map_str  = f"{row['MAP']:.4f}" + (" *" if row["MAP"]   == best_map  else "")
        ndcg_str = f"{row['NDCG@10']:.4f}" + (" *" if row["NDCG@10"] == best_ndcg else "")
        vals = [str(row["Model"]), map_str, ndcg_str]
        print("".join(v.ljust(w) for v, w in zip(vals, col_widths)))

    print(sep)
    print("  (* = best in column)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dense retrieval ablation: compare bi-encoder models on NFCorpus."
    )
    p.add_argument("--data-dir",    type=Path, default=DATA_DIR)
    p.add_argument("--index-dir",   type=Path, default=INDEX_DIR)
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--top-k",       type=int,  default=TOP_K_RETRIEVE)
    p.add_argument("--rebuild",     action="store_true",
                   help="Delete and recompute cached embeddings/indexes for all variants")
    p.add_argument("--eval-only",   action="store_true",
                   help="Skip retrieval; only evaluate existing run files")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        print("Running dense retrieval for all model variants (each in a subprocess) ...")
        for variant in VARIANTS:
            run_variant(
                variant,
                args.data_dir, args.index_dir, args.results_dir,
                args.top_k, args.rebuild,
            )

    from src.dataset import load_dataset
    print("\nLoading qrels for evaluation ...")
    _, _, qrels = load_dataset()

    print("\n" + "=" * 56)
    print("Evaluating variants ...")
    print("=" * 56)
    results_df = evaluate_variants(VARIANTS, args.results_dir, qrels)

    print_table(results_df)

    out = args.results_dir / "dense_ablation.csv"
    results_df.to_csv(out, index=False)
    print(f"\n  Saved -> {out}")


if __name__ == "__main__":
    main()
