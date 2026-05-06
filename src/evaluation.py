"""Evaluate S1–S5 run files with MAP and NDCG@10.

S4 only produces top-100 results, so for a fair depth-controlled comparison
all systems are also evaluated truncated to depth 100 (MAP@100, NDCG@10 is
unaffected since it already looks at rank 1–10).

Reads TREC run files from results/, scores them against NFCorpus qrels,
prints a comparison table, and saves results/evaluation.csv.

Run:
    python src/evaluation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse

import ir_measures
import pandas as pd
import pyterrier as pt

from src.config import RESULTS_DIR, TOP_K_RERANK
from src.dataset import load_dataset

_RUN_FILES = {
    "S1-BM25":     RESULTS_DIR / "s1_run.txt",
    "S2-BM25-PP":  RESULTS_DIR / "s2_run.txt",
    "S3-RM3":      RESULTS_DIR / "s3_run.txt",
    "S4-CrossEnc": RESULTS_DIR / "s4_run.txt",
    "S5-Dense":    RESULTS_DIR / "s5_run.txt",
}

# Standard metrics (full-depth for S1–S3, natural depth for S4)
_METRICS = [ir_measures.MAP, ir_measures.nDCG @ 10]
# Depth-100 MAP for a level playing-field comparison with S4
_METRICS_D100 = [ir_measures.MAP @ 100, ir_measures.nDCG @ 10]


def init_pt() -> None:
    if not pt.java.started():
        pt.java.init()


def _score_run(evaluator, path: Path) -> dict[str, float]:
    run = pt.io.read_results(str(path), format="trec")
    run_ir = run.rename(columns={"qid": "query_id", "docno": "doc_id"})
    agg = evaluator.calc_aggregate(run_ir)
    return {str(k): v for k, v in agg.items()}


def _truncate_run(path: Path, depth: int) -> pd.DataFrame:
    run = pt.io.read_results(str(path), format="trec")
    return (
        run.sort_values(["qid", "rank"])
           .groupby("qid", sort=False)
           .head(depth)
           .reset_index(drop=True)
    )


def evaluate_runs(qrels: pd.DataFrame) -> pd.DataFrame:
    qrels_ir = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    ev_full  = ir_measures.evaluator(_METRICS,      qrels_ir)
    ev_d100  = ir_measures.evaluator(_METRICS_D100, qrels_ir)

    rows = []
    for tag, path in _RUN_FILES.items():
        if not path.exists():
            print(f"  [SKIP] {tag}: {path} not found — run retrieval.py first")
            continue

        # Full-depth scores
        m_full = _score_run(ev_full, path)

        # Depth-100 scores (truncate run before passing to evaluator)
        run_d100 = _truncate_run(path, TOP_K_RERANK)
        run_ir   = run_d100.rename(columns={"qid": "query_id", "docno": "doc_id"})
        m_d100   = {str(k): v for k, v in ev_d100.calc_aggregate(run_ir).items()}

        rows.append({
            "System":      tag,
            "MAP":         round(m_full.get("AP",       0), 4),
            "NDCG@10":     round(m_full.get("nDCG@10",  0), 4),
            "MAP@100":     round(m_d100.get("AP@100",   m_d100.get("AP", 0)), 4),
            "NDCG@10@100": round(m_d100.get("nDCG@10",  0), 4),
        })
    return pd.DataFrame(rows)


def print_table(df: pd.DataFrame) -> None:
    cols = ["System", "MAP", "NDCG@10", "MAP@100", "NDCG@10@100"]
    widths = [15, 8, 10, 10, 14]
    header = "".join(c.ljust(w) for c, w in zip(cols, widths))
    sep    = "-" * sum(widths)
    note   = "  (* @100 columns truncate all runs to depth 100 for a fair S4 comparison)"

    print("\n" + header)
    print(sep)
    for _, row in df.iterrows():
        vals = [
            str(row["System"]),
            f"{row['MAP']:.4f}",
            f"{row['NDCG@10']:.4f}",
            f"{row['MAP@100']:.4f}",
            f"{row['NDCG@10@100']:.4f}",
        ]
        print("".join(v.ljust(w) for v, w in zip(vals, widths)))
    print(sep)
    print(note)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate S1–S5 TREC run files with MAP and NDCG@10."
    )
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="Directory containing run files and output CSVs (default: %(default)s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Remap run file paths if results-dir was overridden
    global _RUN_FILES
    if args.results_dir != RESULTS_DIR:
        _RUN_FILES = {tag: args.results_dir / p.name for tag, p in _RUN_FILES.items()}

    init_pt()
    _, _, qrels = load_dataset()

    print("Evaluating run files...")
    results = evaluate_runs(qrels)

    print_table(results)

    out = args.results_dir / "evaluation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)
    print(f"\n  Saved -> {out}")


if __name__ == "__main__":
    main()
