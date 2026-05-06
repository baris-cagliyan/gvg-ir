# GVG-IR: From Sparse to Dense

**BM25, Query Expansion, and Neural Re-ranking on NFCorpus**

CENG596 — 2025/2026 Spring
Group: **GidenVeriGelmiyor (GVG)**
Defne Odabaşı · Şeref Barış Çağlıyan

---

## Overview

Biomedical queries are written in plain language; relevant documents use precise scientific
terminology. This project builds an ad-hoc IR pipeline on the
[NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/) BEIR benchmark dataset
and progressively adds components to close the vocabulary gap:

| ID | System | Description |
|----|--------|-------------|
| S1 | BM25 baseline | No text preprocessing |
| S2 | BM25 + preprocessing | Porter stemming + English stop word removal |
| S3 | S2 + RM3 | Pseudo-relevance feedback query expansion |
| S4 | S3 + cross-encoder | BERT re-ranking of top-100 candidates (`cross-encoder/ms-marco-MiniLM-L-6-v2`) |
| S5 | Dense retrieval | Bi-encoder (`msmarco-distilbert-base-v3`) + FAISS flat L2 index |

---

## Results

| System | Description | MAP | NDCG@10 |
|--------|-------------|-----|---------|
| S1 | BM25 (no preprocessing) | 0.1361 | 0.2913 |
| S2 | BM25 + Stemming + Stopwords | 0.1483 | 0.3211 |
| **S3** | **S2 + RM3 Query Expansion** | **0.1759** | **0.3431** |
| S4 | S3 + Cross-Encoder Re-ranking (top-100) | 0.1224 | 0.2584 |
| S5 | Dense Bi-encoder + FAISS | 0.1136 | 0.2517 |

S3-RM3 is the best system. Both the cross-encoder (S4) and the dense retriever (S5)
underperform BM25 baselines in zero-shot transfer to this biomedical domain — consistent
with the BEIR benchmark findings (Thakur et al., 2021).

---

## Requirements

- Python 3.10+
- **Java JDK 11+** — required by PyTerrier/Terrier (install via `brew install openjdk` on macOS)

### macOS Java setup (one-time)

```bash
brew install openjdk
export JAVA_HOME=/opt/homebrew/Cellar/openjdk/$(brew list --versions openjdk | awk '{print $2}')/libexec/openjdk.jdk/Contents/Home
export JVM_PATH=$JAVA_HOME/lib/server/libjvm.dylib
# Add both lines to ~/.zshrc to make them permanent
```

### Python dependencies

```bash
pip install -r requirements.txt
```

Verify everything is ready:

```bash
python src/setup_check.py
```

---

## Reproducing the experiments

Run the full pipeline in order, or use the convenience script:

```bash
bash run_all.sh
```

### Step-by-step

```bash
# 1. Download NFCorpus and compute corpus statistics
python src/dataset.py

# 2. Build Terrier inverted indexes (S1 and S2)
python src/indexing.py

# 3. Run BM25, RM3, and cross-encoder retrieval (S1–S4)
python src/retrieval.py

# 4. Run dense bi-encoder retrieval (S5)
python src/dense_retrieval.py

# 5. Evaluate all systems and generate report figures
python src/evaluation.py
python src/analysis.py
```

### Path overrides

Every script accepts `--help` to see all options. Common overrides:

```bash
python src/dataset.py   --data-dir /tmp/data --results-dir /tmp/results
python src/indexing.py  --index-dir /tmp/indexes
python src/retrieval.py --index-dir /tmp/indexes --results-dir /tmp/results
python src/dense_retrieval.py --data-dir /tmp/data --index-dir /tmp/indexes \
                               --results-dir /tmp/results --model <hf-model-id>
python src/evaluation.py --results-dir /tmp/results
python src/analysis.py   --results-dir /tmp/results --figures-dir /tmp/figures
```

---

## Project layout

```
.
├── data/                    # ir-datasets cache (gitignored)
├── indexes/                 # Terrier + FAISS indexes (gitignored)
├── results/                 # TREC run files, evaluation CSVs, LaTeX table
├── figures/                 # Plots
├── src/
│   ├── config.py            # Shared paths, model names, hyperparameters
│   ├── setup_check.py       # Environment sanity check
│   ├── dataset.py           # NFCorpus loader + corpus statistics
│   ├── indexing.py          # Terrier index construction (S1, S2)
│   ├── retrieval.py         # BM25 / RM3 / cross-encoder pipelines (S1–S4)
│   ├── dense_retrieval.py   # Bi-encoder + FAISS dense retrieval (S5)
│   ├── evaluation.py        # MAP / NDCG@10 evaluation for all systems
│   └── analysis.py          # Figures, LaTeX table, per-query insights
├── run_all.sh               # End-to-end reproduction script
└── requirements.txt
```

---

## Dataset

**NFCorpus** (Nutrition Facts Corpus) — accessed via `ir-datasets` with identifier
`beir/nfcorpus/test`. ~3,633 documents, 323 natural-language queries, qrels graded 0–2.
No manual download required; `ir-datasets` fetches it automatically.

---

## References

1. Abdul-Jaleel et al. (2004). UMass at TREC 2004. *TREC*.
2. Boteva et al. (2016). A Full-Text Learning to Rank Dataset for Medical IR. *ECIR*.
3. Karpukhin et al. (2020). Dense Passage Retrieval. *EMNLP*.
4. Lavrenko & Croft (2001). Relevance Based Language Models. *SIGIR*.
5. Macdonald et al. (2021). PyTerrier. *CIKM*.
6. Nogueira & Cho (2019). Passage Re-ranking with BERT. *arXiv*.
7. Reimers & Gurevych (2019). Sentence-BERT. *EMNLP*.
8. Robertson et al. (1995). Okapi at TREC-3. *TREC*.
9. Thakur et al. (2021). BEIR. *NeurIPS Datasets & Benchmarks*.
