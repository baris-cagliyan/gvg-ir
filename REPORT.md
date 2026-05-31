# GVG-IR: From Sparse to Dense — Final Report

**BM25, Query Expansion, and Neural Re-ranking on NFCorpus**

CENG596 — 2025/2026 Spring  
Defne Odabaşı · Şeref Barış Çağlıyan

---

## Abstract

This project evaluates five retrieval systems of increasing complexity on the
NFCorpus biomedical benchmark. Starting from a BM25 baseline, we incrementally
add query-side preprocessing, pseudo-relevance feedback via RM3 query expansion,
cross-encoder re-ranking, and dense bi-encoder retrieval with FAISS. A dense
model ablation compares three sentence-transformer variants. RM3 query expansion
achieves the best full-depth MAP (0.1761), while cross-encoder re-ranking achieves
the best NDCG@10 (0.3454). Dense retrieval with a biomedical-domain model reaches
competitive performance but does not surpass the strongest sparse pipelines.

---

## 1. Introduction

Biomedical information retrieval presents a well-known vocabulary mismatch
challenge: users express information needs in everyday language, while relevant
documents use precise scientific terminology. The NFCorpus dataset, which pairs
natural-language nutrition queries with scientific articles, is a representative
instance of this setting.

This project investigates whether a layered retrieval pipeline — combining BM25
with query expansion and cross-encoder re-ranking — can close this gap, and
compares it against dense bi-encoder retrieval. Five systems are implemented
using PyTerrier and evaluated using MAP and NDCG@10 on the NFCorpus test set.

---

## 2. Dataset

**NFCorpus** (Nutrition Facts Corpus, Boteva et al. 2016) is accessed via
`ir-datasets` (identifier `beir/nfcorpus/test`). The test set contains:

- 3,633 documents (titles and abstracts)
- 323 natural-language queries
- Relevance judgments graded 0–2

Documents are indexed as a single concatenated title-and-abstract field. No
manual download is required.

---

## 3. Methodology

### S1 — BM25 Baseline

BM25 retrieval over an inverted index built with no text normalization beyond
lowercasing. The query is lowercased before retrieval; no stemming or stop word
removal is applied.

### S2 — BM25 with Preprocessing

BM25 over a second inverted index with Porter stemming and English stop word
removal applied at both index and query time via Terrier's `Stopwords,PorterStemmer`
pipeline.

### S3 — RM3 Query Expansion

Pseudo-relevance feedback (Lavrenko & Croft 2001) is applied on top of S2.
The top retrieved documents are used to estimate a relevance model; the original
query is then interpolated with the feedback model and BM25 retrieval is repeated
with the expanded query. Parameters: `fb_docs=3`, `fb_terms=10`, original query
weight `λ=0.5`.

### S4 — Cross-Encoder Re-ranking

The top-100 candidates from S3 are re-ranked using a BERT-based cross-encoder
(`cross-encoder/ms-marco-MiniLM-L-6-v2`, Nogueira & Cho 2019). The cross-encoder
scores each query–document pair jointly; it receives the original natural-language
query and the raw concatenated title-plus-abstract text.

### S5 — Dense Bi-encoder Retrieval

Documents and queries are encoded into dense vectors using a sentence-transformer
bi-encoder. Retrieval is performed by exact nearest-neighbor search over a FAISS
flat inner-product index. Embeddings are L2-normalized before indexing, making
inner product equivalent to cosine similarity. The final S5 model is
`pritamdeka/S-PubMedBert-MS-MARCO`, selected via the dense model ablation
described in Section 6.

---

## 4. Experimental Setup

| Parameter | Value |
|-----------|-------|
| Metrics | MAP, NDCG@10 |
| Retrieval depth | 1,000 documents per query (S1–S3, S5) |
| S4 candidate pool | 100 (from S3) |
| RM3 fb\_docs | 3 |
| RM3 fb\_terms | 10 |
| RM3 original query weight (λ) | 0.5 |
| S4 cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| S5 bi-encoder | `pritamdeka/S-PubMedBert-MS-MARCO` |
| S5 similarity | Cosine (normalized embeddings + FAISS FlatIP) |

S4 is also evaluated at depth 100 (MAP@100) for a fair comparison with the other
systems truncated to the same depth, since it cannot rank documents outside its
candidate pool.

---

## 5. Main Results

| System | Description | MAP | NDCG@10 |
|--------|-------------|----:|--------:|
| S1 | BM25 (no preprocessing) | 0.1361 | 0.2913 |
| S2 | BM25 + stemming + stop word removal | 0.1483 | 0.3211 |
| **S3** | **S2 + RM3 query expansion** | **0.1761** | 0.3434 |
| S4 | S3 top-100 + cross-encoder re-ranking | 0.1645 | **0.3454** |
| S5 | Dense retrieval (`S-PubMedBert-MS-MARCO`) | 0.1482 | 0.3120 |

### Interpretation

**S3** achieves the highest full-depth MAP (0.1761). RM3 query expansion
substantially improves over the S2 baseline (+18.7% MAP) by incorporating
vocabulary from top-ranked documents, reducing the lexical mismatch between
natural-language queries and scientific text.

**S4** achieves the highest NDCG@10 (0.3454), slightly above S3. Cross-encoder
re-ranking improves the ordering of the top-ranked candidates, which is captured
by NDCG@10. However, S4 operates only on the top-100 candidates from S3 and
cannot improve recall beyond that pool; as a result, its full-depth MAP (0.1645)
is lower than S3's.

**S5** reaches MAP 0.1482 and NDCG@10 0.3120 with the selected biomedical model,
exceeding the S2 baseline on both metrics. It does not surpass S3 or S4, which
is consistent with the general finding that dense retrieval models trained on
web passage datasets do not always transfer effectively to specialized biomedical
collections without domain-specific fine-tuning (Thakur et al. 2021).

---

## 6. Dense Model Ablation

Three sentence-transformer bi-encoders are evaluated under identical settings
(cosine similarity, FAISS FlatIP, retrieval depth 1,000). Run files are saved
separately and do not affect the main evaluation table.

| Model | MAP | NDCG@10 |
|-------|----:|--------:|
| `sentence-transformers/msmarco-distilbert-base-v3` | 0.1182 | 0.2564 |
| `pritamdeka/S-PubMedBert-MS-MARCO` | **0.1482** | **0.3120** |
| `NeuML/pubmedbert-base-embeddings` | 0.1308 | 0.2660 |

`S-PubMedBert-MS-MARCO` performs best among the three variants on both metrics.
This model initializes from a PubMed-pretrained BERT and is further fine-tuned
for passage retrieval on MS MARCO, combining biomedical vocabulary coverage with
retrieval-oriented supervision. The general-domain `msmarco-distilbert-base-v3`
performs the weakest, suggesting that biomedical pretraining contributes
meaningfully to performance on this corpus. `pubmedbert-base-embeddings` (domain
pretraining without retrieval fine-tuning) falls between the two, indicating
that retrieval-specific fine-tuning is also a relevant factor.

Nonetheless, all three dense models remain below S3 in full-depth MAP, which
indicates that the vocabulary gap in NFCorpus is better addressed by in-domain
pseudo-relevance feedback than by zero-shot dense retrieval alone.

---

## 7. Discussion

**Vocabulary mismatch and RM3.** NFCorpus queries are written in everyday
language while documents use scientific terminology. RM3 addresses this
directly: by expanding the query with terms from top-ranked documents, it
incorporates domain-specific vocabulary without requiring any labeled training
data. The per-query analysis shows that RM3 benefits a wide range of queries,
though it can hurt on queries where the top-retrieved documents are off-topic.

**Cross-encoder re-ranking and NDCG@10.** Cross-encoder models score each
query–document pair jointly rather than through independent embedding, which
allows them to model fine-grained term interactions. This produces better
precision at early ranks, reflected in S4's superior NDCG@10. The trade-off is
that re-ranking is limited to a fixed candidate set; increasing the candidate
pool (e.g., top-200 or top-500) may improve MAP at the cost of inference time.

**Dense retrieval and domain shift.** Dense retrieval models trained on MS MARCO
encode general web passage similarity patterns. NFCorpus is a specialized
biomedical corpus with different vocabulary distributions and relevance criteria.
Even with biomedical pretraining, zero-shot dense retrieval does not consistently
outperform sparse retrieval combined with in-domain relevance feedback. Hybrid
approaches — combining sparse and dense scores — may close this gap and represent
a natural direction for further work.

**MAP versus NDCG@10.** MAP rewards recall at all retrieval depths and is
sensitive to how many relevant documents a system retrieves. NDCG@10 rewards
only the quality of the top-10 results. These metrics can rank systems
differently: S3 outperforms S4 on MAP because it retrieves more relevant
documents overall, while S4 outperforms S3 on NDCG@10 because it places
relevant documents higher in the top-10.

---

## 8. Limitations

- **Small corpus.** NFCorpus contains 3,633 documents. Results may not
  generalize to larger biomedical corpora.
- **Zero-shot models.** All neural components (cross-encoder and bi-encoder)
  are used without task-specific fine-tuning on NFCorpus.
- **Exact search.** S5 uses a FAISS flat index for exact nearest-neighbor
  search. This prioritizes retrieval effectiveness over scalability and would
  not be appropriate for very large corpora without approximate search.
- **Single dataset.** Evaluation is conducted on one benchmark. A broader
  multi-dataset evaluation would provide more reliable comparisons.

---

## 9. Conclusion

A progressive retrieval pipeline was implemented and evaluated on NFCorpus. RM3
pseudo-relevance feedback (S3) yields the best full-depth MAP by addressing
vocabulary mismatch through in-domain term expansion. Cross-encoder re-ranking
(S4) achieves the best NDCG@10 by improving precision at early ranks. Dense
retrieval with a biomedical bi-encoder (S5) is competitive with the BM25
preprocessing baseline but does not surpass the query-expansion and re-ranking
systems under zero-shot conditions. These results suggest that for small
specialized collections, carefully tuned sparse methods remain strong baselines
that are not easily displaced by neural retrievers without domain adaptation.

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
