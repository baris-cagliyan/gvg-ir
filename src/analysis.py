"""Final report materials for the GVG-IR project.

Generates:
  results/final_table.tex           LaTeX comparison table (S1–S5)
  figures/system_comparison.png     Bar chart: MAP and NDCG@10 per system
  figures/per_query_improvement.png Per-query NDCG@10: S3 vs S1 with S4 overlay

Also prints:
  - Top-3 queries where RM3 (S3) helped most / hurt most vs S2
  - Top-3 queries where the cross-encoder (S4) helped most vs S3

Run:
    python src/analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pyterrier as pt
import ir_measures

from src.config import FIGURES_DIR, RESULTS_DIR
from src.dataset import load_dataset

# ── constants ────────────────────────────────────────────────────────────────

_SYSTEMS = {
    "S1-BM25":     ("S1",  "BM25 (no preprocessing)",               RESULTS_DIR / "s1_run.txt"),
    "S2-BM25-PP":  ("S2",  "BM25 + Stemming + Stopwords",           RESULTS_DIR / "s2_run.txt"),
    "S3-RM3":      ("S3",  "S2 + RM3 Query Expansion",              RESULTS_DIR / "s3_run.txt"),
    "S4-CrossEnc": ("S4",  "S3 + Cross-Encoder Re-ranking (top-100)",RESULTS_DIR / "s4_run.txt"),
    "S5-Dense":    ("S5",  "Dense Bi-encoder + FAISS",               RESULTS_DIR / "s5_run.txt"),
}

_PALETTE = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

# ── helpers ──────────────────────────────────────────────────────────────────

def init_pt() -> None:
    if not pt.java.started():
        pt.java.init()


def _load_run(path: Path) -> pd.DataFrame:
    return pt.io.read_results(str(path), format="trec")


def _to_ir(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={"qid": "query_id", "docno": "doc_id"})


def _qrels_ir(qrels: pd.DataFrame) -> pd.DataFrame:
    return qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})


# ── 1. Per-query scores ───────────────────────────────────────────────────────

def compute_perquery(qrels: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with columns [qid, system, ndcg10, map]."""
    metrics = [ir_measures.nDCG @ 10, ir_measures.AP]
    ev = ir_measures.evaluator(metrics, _qrels_ir(qrels))

    frames: list[pd.DataFrame] = []
    for tag, (sid, _desc, path) in _SYSTEMS.items():
        if not path.exists():
            print(f"  [SKIP] {tag}")
            continue
        run_ir = _to_ir(_load_run(path))
        rows = [
            {"qid": r.query_id, "system": tag, "ndcg10": r.value}
            for r in ev.iter_calc(run_ir)
            if str(r.measure) == "nDCG@10"
        ]
        ap_rows = {
            r.query_id: r.value
            for r in ev.iter_calc(run_ir)
            if str(r.measure) == "AP"
        }
        df = pd.DataFrame(rows)
        df["map"] = df["qid"].map(ap_rows)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


# ── 2. Aggregate table + LaTeX ────────────────────────────────────────────────

def aggregate_table(perquery: pd.DataFrame) -> pd.DataFrame:
    agg = (
        perquery.groupby("system")[["ndcg10", "map"]]
        .mean()
        .rename(columns={"ndcg10": "NDCG@10", "map": "MAP"})
        .reset_index()
    )
    order = list(_SYSTEMS.keys())
    agg["_ord"] = agg["system"].map({s: i for i, s in enumerate(order)})
    agg = agg.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)
    return agg


def print_and_save_table(agg: pd.DataFrame) -> None:
    # ── printed table ──
    widths = [15, 42, 8, 10]
    cols   = ["System", "Description", "MAP", "NDCG@10"]
    header = "".join(c.ljust(w) for c, w in zip(cols, widths))
    sep    = "-" * sum(widths)
    print("\n" + header)
    print(sep)
    for _, row in agg.iterrows():
        sid, desc, _ = _SYSTEMS[row["system"]]
        vals = [sid, desc, f"{row['MAP']:.4f}", f"{row['NDCG@10']:.4f}"]
        print("".join(v.ljust(w) for v, w in zip(vals, widths)))
    print(sep)

    # ── LaTeX table ──
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Retrieval performance on NFCorpus (test set). "
        r"Best result per column in \textbf{bold}.}",
        r"\label{tab:results}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"System & Description & MAP & NDCG@10 \\",
        r"\midrule",
    ]
    best_map    = agg["MAP"].max()
    best_ndcg   = agg["NDCG@10"].max()
    for _, row in agg.iterrows():
        sid, desc, _ = _SYSTEMS[row["system"]]
        m = f"{row['MAP']:.4f}"
        n = f"{row['NDCG@10']:.4f}"
        if row["MAP"]     == best_map:   m = r"\textbf{" + m + "}"
        if row["NDCG@10"] == best_ndcg:  n = r"\textbf{" + n + "}"
        lines.append(rf"{sid} & {desc} & {m} & {n} \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    tex = "\n".join(lines)
    out = RESULTS_DIR / "final_table.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(tex)
    print(f"\n  LaTeX table -> {out}")
    print("\n" + tex)


# ── 3. Bar chart ──────────────────────────────────────────────────────────────

def plot_system_comparison(agg: pd.DataFrame) -> None:
    labels = [_SYSTEMS[s][0] for s in agg["system"]]
    x      = np.arange(len(labels))
    w      = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars_map  = ax.bar(x - w/2, agg["MAP"],     w, label="MAP",     color=_PALETTE[0], alpha=0.88)
    bars_ndcg = ax.bar(x + w/2, agg["NDCG@10"], w, label="NDCG@10", color=_PALETTE[2], alpha=0.88)

    for bar in list(bars_map) + list(bars_ndcg):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.003,
            f"{bar.get_height():.4f}",
            ha="center", va="bottom", fontsize=7.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{_SYSTEMS[s][0]}\n{_SYSTEMS[s][1]}" for s in agg["system"]],
        fontsize=8,
    )
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("NFCorpus — System Comparison (MAP and NDCG@10)", fontsize=13)
    ax.set_ylim(0, agg[["MAP", "NDCG@10"]].max().max() * 1.18)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out = FIGURES_DIR / "system_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Bar chart      -> {out}")


# ── 4. Per-query improvement plot ────────────────────────────────────────────

def plot_perquery_improvement(perquery: pd.DataFrame, topics: pd.DataFrame) -> None:
    pq = perquery.pivot(index="qid", columns="system", values="ndcg10").fillna(0)

    # S3 improvement over S1
    if "S3-RM3" not in pq.columns or "S1-BM25" not in pq.columns:
        print("  [SKIP] per-query plot: S1 or S3 missing")
        return

    delta_s3 = (pq["S3-RM3"] - pq["S1-BM25"]).sort_values()
    qids      = delta_s3.index.tolist()
    colors_s3 = [_PALETTE[2] if d < 0 else _PALETTE[1] for d in delta_s3]

    # S4 improvement over S1 (aligned to same qid order)
    has_s4 = "S4-CrossEnc" in pq.columns
    delta_s4 = (pq["S4-CrossEnc"] - pq["S1-BM25"]).reindex(qids) if has_s4 else None

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    # — top panel: S3 vs S1 —
    ax = axes[0]
    ax.bar(range(len(qids)), delta_s3.values, color=colors_s3, width=1.0, linewidth=0)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_ylabel("ΔNDCG@10 (S3 − S1)", fontsize=10)
    ax.set_title("Per-query NDCG@10 improvement: S3-RM3 over S1-BM25", fontsize=11)
    ax.set_xlim(-1, len(qids))
    helped  = mpatches.Patch(color=_PALETTE[1], label="RM3 helps")
    hurts   = mpatches.Patch(color=_PALETTE[2], label="RM3 hurts")
    ax.legend(handles=[helped, hurts], fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # — bottom panel: S4 vs S1 —
    ax2 = axes[1]
    if has_s4:
        colors_s4 = [_PALETTE[2] if d < 0 else _PALETTE[0] for d in delta_s4.values]
        ax2.bar(range(len(qids)), delta_s4.values, color=colors_s4, width=1.0, linewidth=0)
        ax2.axhline(0, color="black", linewidth=0.7)
        ax2.set_ylabel("ΔNDCG@10 (S4 − S1)", fontsize=10)
        ax2.set_title("Per-query NDCG@10 improvement: S4-CrossEnc over S1-BM25", fontsize=11)
        ax2.set_xlim(-1, len(qids))
        helped4 = mpatches.Patch(color=_PALETTE[0], label="Cross-encoder helps")
        hurts4  = mpatches.Patch(color=_PALETTE[2], label="Cross-encoder hurts")
        ax2.legend(handles=[helped4, hurts4], fontsize=9)
        ax2.grid(axis="y", alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "S4 run not available", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=12)

    ax2.set_xlabel("Queries (sorted by S3 improvement)", fontsize=10)
    plt.tight_layout()
    out = FIGURES_DIR / "per_query_improvement.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Per-query plot -> {out}")


# ── 5 & 6. Printable query-level insights ────────────────────────────────────

def print_query_insights(perquery: pd.DataFrame, topics: pd.DataFrame) -> None:
    pq      = perquery.pivot(index="qid", columns="system", values="ndcg10").fillna(0)
    qid2q   = topics.set_index("qid")["query"].to_dict()

    def _show(title: str, series: pd.Series, n: int = 3) -> None:
        print(f"\n{title}")
        print("-" * 60)
        for qid, delta in series.head(n).items():
            q = qid2q.get(qid, "<unknown>")
            print(f"  {qid:12s}  Δ={delta:+.4f}  \"{q}\"")

    if "S3-RM3" in pq.columns and "S2-BM25-PP" in pq.columns:
        delta_rm3 = (pq["S3-RM3"] - pq["S2-BM25-PP"]).dropna()
        _show("Top-3 queries where RM3 helped most (S3 vs S2)",
              delta_rm3.sort_values(ascending=False))
        _show("Top-3 queries where RM3 hurt most  (S3 vs S2)",
              delta_rm3.sort_values(ascending=True))

    if "S4-CrossEnc" in pq.columns and "S3-RM3" in pq.columns:
        delta_ce = (pq["S4-CrossEnc"] - pq["S3-RM3"]).dropna()
        _show("Top-3 queries where cross-encoder helped most (S4 vs S3)",
              delta_ce.sort_values(ascending=False))


# ── main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate final report figures, LaTeX table, and query-level insights."
    )
    p.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                   help="Directory containing TREC run files (default: %(default)s)")
    p.add_argument("--figures-dir", type=Path, default=FIGURES_DIR,
                   help="Output directory for figures (default: %(default)s)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Remap paths if overrides were given
    global _SYSTEMS, RESULTS_DIR, FIGURES_DIR
    if args.results_dir != RESULTS_DIR:
        _SYSTEMS = {
            tag: (sid, desc, args.results_dir / path.name)
            for tag, (sid, desc, path) in _SYSTEMS.items()
        }
        RESULTS_DIR = args.results_dir
    if args.figures_dir != FIGURES_DIR:
        FIGURES_DIR = args.figures_dir

    init_pt()
    _, topics, qrels = load_dataset()

    print("Computing per-query scores for all systems ...")
    perquery = compute_perquery(qrels)

    print("\nAggregate results")
    agg = aggregate_table(perquery)
    print_and_save_table(agg)

    print("\nGenerating figures ...")
    plot_system_comparison(agg)
    plot_perquery_improvement(perquery, topics)

    print_query_insights(perquery, topics)

    print("\nDone.")


if __name__ == "__main__":
    main()
