# GVG-IR: From Sparse to Dense

**BM25, Query Expansion, and Neural Re-ranking on NFCorpus**

CENG596 — 2025/2026 Spring  
Group: **GidenVeriGelmiyor (GVG)**  
Defne Odabaşı · Şeref Barış Çağlıyan

---

## Overview

This project builds an ad-hoc information retrieval pipeline on the
[NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) biomedical
benchmark and evaluates five retrieval systems of increasing complexity.
Experimental results and analysis are reported in [REPORT.md](REPORT.md).

## Systems

| ID | System | Description |
|----|--------|-------------|
| S1 | BM25 baseline | No text preprocessing |
| S2 | BM25 + preprocessing | Porter stemming + English stop word removal |
| S3 | S2 + RM3 | Pseudo-relevance feedback query expansion (fb\_docs=3, fb\_terms=10) |
| S4 | S3 + cross-encoder | BERT re-ranking of top-100 candidates (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| S5 | Dense retrieval | `pritamdeka/S-PubMedBert-MS-MARCO` bi-encoder + FAISS cosine similarity |

---

## Requirements

- Python 3.10+
- **Java JDK 11+** — required by PyTerrier (install via `brew install openjdk` on macOS)

### macOS Java setup (one-time)

```bash
brew install openjdk
export JAVA_HOME=/opt/homebrew/Cellar/openjdk/$(brew list --versions openjdk | awk '{print $2}')/libexec/openjdk.jdk/Contents/Home
export JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib
# Add both lines to ~/.zshrc to make them permanent
```

## Installation

```bash
pip install -r requirements.txt
python src/setup_check.py
```

---

## Reproducing the experiments

Run the full pipeline end-to-end:

```bash
bash run_all.sh
```

Or step by step:

```bash
# 1. Download NFCorpus and compute corpus statistics
python src/dataset.py

# 2. Build Terrier inverted indexes (S1 and S2)
python src/indexing.py

# 3. Run BM25, RM3, and cross-encoder retrieval (S1–S4)
python src/retrieval.py

# 4. Run dense bi-encoder retrieval (S5)
python src/dense_retrieval.py

# 5. Evaluate all systems (MAP, NDCG@10)
python src/evaluation.py

# 6. Generate figures and LaTeX table
python src/analysis.py
```

Every script accepts `--help` for path and model overrides.

---

## Running the Streamlit demo

Prepare the data and indexes first (see above), then:

```bash
streamlit run app.py
```

The demo lets you type a query, select a retrieval system (S1–S5), and inspect
ranked results with titles and abstract snippets.

---

## Dense model ablation

Three bi-encoder models are compared under identical FAISS cosine similarity
settings. This ablation does not modify the main S5 run file or evaluation results.

```bash
python src/dense_ablation.py              # run all three models
python src/dense_ablation.py --eval-only  # evaluate existing run files
python src/dense_ablation.py --rebuild    # force re-encoding
```

Results are written to `results/dense_ablation.csv`. See [REPORT.md](REPORT.md)
for the ablation table and interpretation.

---

## Project structure

```
.
├── app.py                   # Streamlit interactive search demo
├── run_all.sh               # End-to-end reproduction script
├── requirements.txt
├── REPORT.md                # Experimental results and analysis
├── src/
│   ├── config.py            # Paths, model names, hyperparameters
│   ├── setup_check.py       # Environment sanity check
│   ├── dataset.py           # NFCorpus loader and corpus statistics
│   ├── indexing.py          # Terrier index construction (S1, S2)
│   ├── retrieval.py         # BM25 / RM3 / cross-encoder pipelines (S1–S4)
│   ├── dense_retrieval.py   # Bi-encoder + FAISS dense retrieval (S5)
│   ├── dense_ablation.py    # Dense model comparison across three bi-encoders
│   ├── evaluation.py        # MAP / NDCG@10 evaluation for all systems
│   └── analysis.py          # Figures, LaTeX table, per-query insights
├── data/                    # NFCorpus CSVs and embeddings (generated)
├── indexes/                 # Terrier and FAISS indexes (generated)
├── results/                 # TREC run files and evaluation outputs (generated)
└── figures/                 # Plots (generated)
```

---

## Dataset

**NFCorpus** — accessed via `ir-datasets` with identifier `beir/nfcorpus/test`.
No manual download is required; `ir-datasets` fetches the corpus automatically.

---

## Notes

The `data/`, `indexes/`, `results/`, and `figures/` directories contain generated
artefacts and are excluded from version control. Run `bash run_all.sh` to
regenerate all outputs from scratch.

---

## References

1. Abdul-Jaleel et al. (2004). UMass at TREC 2004. *TREC*.
2. Boteva et al. (2016). A Full-Text Learning to Rank Dataset for Medical IR. *ECIR*.
3. Lavrenko & Croft (2001). Relevance Based Language Models. *SIGIR*.
4. Macdonald et al. (2021). PyTerrier. *CIKM*.
5. Nogueira & Cho (2019). Passage Re-ranking with BERT. *arXiv*.
6. Reimers & Gurevych (2019). Sentence-BERT. *EMNLP*.
7. Robertson et al. (1995). Okapi at TREC-3. *TREC*.
8. Thakur et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation. *NeurIPS*.
