"""Shared paths, dataset identifiers, model names, and retrieval hyperparameters.

Single source of truth for the GVG-IR project. Every script should import from
here rather than hard-coding paths or model strings.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = ROOT / "indexes"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

S1_INDEX_DIR = INDEX_DIR / "s1_index"
S2_INDEX_DIR = INDEX_DIR / "s2_index"

DATASET_NAME = "irds:beir/nfcorpus/test"

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BI_ENCODER_MODEL    = "pritamdeka/S-PubMedBert-MS-MARCO"

TOP_K_RETRIEVE = 1000
TOP_K_RERANK   = 100

RM3_FB_TERMS        = 10
RM3_FB_DOCS         = 3
RM3_ORIGINAL_WEIGHT = 0.5

EVAL_METRICS = ["map", "ndcg_cut_10"]

RANDOM_SEED = 42
