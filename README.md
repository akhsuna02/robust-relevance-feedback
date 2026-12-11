# Robust Relevance Feedback & Language-Model Reranking

A from-scratch Python reranker that combines probabilistic query likelihood, positional features and selective RM3 pseudo-relevance feedback to resist query drift under contaminated feedback. Developed for Information Retrieval (COL7364/764), IIT Delhi.

**Held-out random-noise retention: 100% · hard-noise retention: 99.88% · reported feedback latency: ~0.5 ms per call.**

The retrieval path uses only the Python standard library. Unlike a full-corpus search engine, it reranks a supplied candidate pool, with a separate, potentially corrupted set of feedback documents. No pretrained embeddings or external IR scoring library is used.

## Architecture

```mermaid
flowchart TD
    A[Corpus] --> B[Shared analyzer and collection statistics]
    Q[Query] --> C[Query likelihood and positional scoring]
    B --> C
    P[Candidate pool] --> C
    S[Feedback seed documents] --> D[Score seed with same model]
    B --> D
    Q --> D
    C --> E{Best seed score at least best candidate score?}
    D --> E
    E -->|No| F[Return base ranking unchanged]
    E -->|Yes| G[Softmax seed weights and RM1 distribution]
    G --> H[Keep 50 terms and add RM3 feedback score]
    C --> H
    H --> I[Rank candidate pool and return top k]
```

## Core concepts

### 1. Query likelihood and smoothing

A shared analyzer lowercases and tokenizes alphanumeric text, removes a 194-word stoplist, and applies a custom Porter stemmer. One corpus pass records raw documents, document lengths and background statistics; document tokenization and models are cached lazily for scoring.

Dirichlet smoothing avoids zero probabilities for absent query terms:

$$P(w\mid D)=\frac{c'(w,D)+\mu P(w\mid C)}{|D|+\mu}.$$

The collection probability uses document frequencies, $P(w\mid C)=df(w)/\sum_v df(v)$, rather than raw term counts. The first 15 analyzed terms receive triple weight as a title proxy; counts are then renormalized to sum to document length. The smoothing prior is scaled to the corpus: $\mu=3\overline{|D|}$. Jelinek–Mercer and term-frequency collection models are configurable alternatives.

### 2. Positional language-model reranking

The base score combines unigram log likelihood, ordered exact bigrams and a minimum-distance proximity prior:

$$S_A(Q,D)=(1-b)\sum_w c(w,Q)\log P(w\mid D)+b\sum_{(u,v)\in Q}\log P(u,v\mid D)+m\log(\alpha+e^{-\operatorname{MinDist}(Q,D)}).$$

The bigram sum is over adjacent query pairs. The bigram background is fixed at $10^{-3}$ so base document scores do not depend on other candidates in the pool. Setting the head weighting, bigram weight and proximity weight to zero recovers the unigram model.

### 3. RM1 and score-level RM3

Rather than trusting the initial retrieval order, the system computes a numerically stable softmax over the seed documents using the same base score:

$$P(D\mid Q)=\frac{e^{S_A(Q,D)}}{\sum_{D'\in F}e^{S_A(Q,D')}}.$$

The RM1 distribution is a mixture of maximum-likelihood document models:

$$P(w\mid R)=\sum_{D\in F}P(D\mid Q)\frac{c(w,D)}{|D|}.$$

After retaining and renormalizing the 50 most probable terms, the RM3-style feedback score is

$$S(Q,D)=S_A(Q,D)+|Q|\frac{1-\lambda}{\lambda}\sum_w P(w\mid R)\log P(w\mid D).$$

For positive $\lambda$, this is rank-equivalent to interpolating the normalized base score and the relevance-model log score with weights $\lambda$ and $1-\lambda$. For a purely unigram base model this corresponds to the usual RM3 term-distribution interpolation. With positional features enabled, the original base features are retained. The code also provides the textbook term-distribution interpolation helper. The final archive contains RM1 and RM3, not a separate RM2 implementation.

### 4. Selective feedback: seed-confidence check

The central design contribution is a simple rejection rule: apply expansion only when the best usable seed document scores at least as high as the best candidate under the base model. Otherwise return the base scores exactly. This avoids promoting documents around a weak seed when contamination has removed the base retriever's strongest evidence.

The rule does not require relevance labels at inference time. It is not a guarantee against every possible corruption: a seed containing a high-scoring but irrelevant document can still pass, and a relevant seed may be rejected if the base model ranks it poorly. Base ranking is pool-independent, but the feedback gate intentionally compares seed and candidate scores.

## Experimental results

Historical results from the project report; these full-corpus experiments were not rerun for this repository packaging.

| Dataset | Queries | Base nDCG@10 | Clean feedback nDCG@10 | Practice retention | Harsh retention |
|---|---:|---:|---:|---:|---:|
| TREC-COVID | 50 | 0.6336 | 0.6410 | 0.997 | 0.993 |
| SciFact | 1,109 | 0.6997 | 0.7006 | 1.000 | 1.000 |
| NFCorpus | 647 | 0.3054 | 0.3075 | 0.998 | 0.996 |

The table uses the report's extended practice/harsh suite (17 and 11 conditions); retention is mean noisy nDCG@10 divided by clean nDCG@10, capped at 1. The official development harness separately measured retention of 1.0000.

### Held-out leaderboard (final v42)

| Metric | Value |
|---|---:|
| Base nDCG@10 | 0.53457 |
| Base MAP@10 | 0.4545 |
| Clean feedback nDCG@10 | 0.53460 |
| Random-noise retention | 1.0000 |
| Hard-noise retention | 0.9988 |

### Expansion strength vs. robustness

On SciFact, with 100% seed replacement, RM1-only feedback without the gate drops to 0.0841 nDCG@10; enabling the gate restores the base result of 0.6997 in the measured experiment. Strong expansion is much more effective on TREC-COVID's dense relevance judgments than on SciFact's sparse relevance judgments.

| Original-query weight | TREC-COVID clean | TREC-COVID 100% noise, no gate | SciFact clean | SciFact 100% noise, no gate |
|---:|---:|---:|---:|---:|
| 0.0 | 0.6513 | 0.5283 | 0.6852 | 0.0841 |
| 0.4 | 0.6449 | 0.5888 | 0.6977 | 0.4631 |
| 0.6 | 0.6456 | 0.6221 | 0.7022 | 0.6087 |
| 0.8 | 0.6410 | 0.6391 | 0.7006 | 0.6871 |
| 1.0 | 0.6336 | 0.6336 | 0.6997 | 0.6997 |

The final configuration deliberately trades clean-feedback gains for stability. A single-seed alternative achieved a larger held-out improvement (+0.0016) but lower random-noise retention (0.9975); all ten seed documents gave near-neutral clean gains with full measured random-noise retention.

## Configuration

All settings are in `submission/feedback.py` (`CONFIG`).

| Parameter | Final value |
|---|---|
| Smoothing | Dirichlet, 3 × average document length |
| Background model | Document frequency |
| Head proxy | First 15 analyzed terms, 3× weight before normalization |
| Bigram weight / background | 0.2 / 0.001 |
| Proximity weight / alpha | 0.5 / 0.3 |
| RM3 original-query weight | 0.8 |
| Feedback documents | All supplied usable seeds (10 in experiments) |
| Expansion terms | 50 |
| Seed check | Best |

Re-run `prepare()` when changing analyzer or collection settings; it resets the caches.

## Repository structure

```text
.
├── submission/
│   ├── feedback.py           # Base scorer, RM1/RM3 and confidence gate
│   ├── textproc.py           # Shared analyzer and stoplist
│   ├── porter.py             # Porter stemming implementation
│   ├── lm_utils.py           # Course language-model utilities
│   ├── corpus_utils.py       # Course corpus reader
│   └── adversarial_set.json  # Optional benchmark stress-test seeds
├── harness/                 # Evaluation, noise injection, metrics and TREC I/O
├── tests/                   # Interface, metric and leaderboard tests
├── data/toy/                # Corpus, queries, candidates and relevance labels
├── scripts/                 # Dataset downloader and smoke test
├── docs/                    # Course interface, grading and feedback primer
├── .github/workflows/       # Conformance workflow
└── requirements.txt
```

## Getting started

Python 3.12 on Linux was the original evaluation target. The toy run needs pytest for tests; `ir_datasets` is needed only to download larger collections.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
bash scripts/smoke_test.sh
```

Packaging verification: all 30 bundled tests and the toy smoke run passed locally under Python 3.13.5. The toy harness measured base nDCG@10 of 0.9127, clean feedback 0.9065 and capped practice retention 1.0000. These toy values are sanity checks, not research benchmarks.

### Python API

```python
from submission.feedback import prepare, score_candidates, relevance_model_feedback
from harness.candidates_io import read_candidates

prepare('data/toy/corpus.jsonl')
pool = [doc_id for doc_id, _ in read_candidates('data/toy/candidates_dev.jsonl')['q1']]
base = score_candidates('cat', pool, k=10)
seed = [doc_id for doc_id, _ in base]
print(relevance_model_feedback('cat', seed, pool, k=5))
```

Both ranking functions return ranked `(doc_id, score)` pairs restricted to the supplied candidate pool. Feedback may be called independently of base scoring.

### Larger collections

```bash
python scripts/download_full_corpus.py --dataset beir/trec-covid
python -m harness.run_harness \
  --corpus data/full/corpus.jsonl \
  --queries data/full/queries_dev.tsv \
  --qrels data/full/qrels_dev.txt \
  --candidates data/full/candidates_dev.jsonl \
  --run-out runs/full_run.trec \
  --report-out runs/full_report.json
```

Supply the matching candidate file separately (the downloader does not create it). Candidate entries are JSONL objects with `qid` and `candidates` fields. The original official candidate pools, private grading noise and the report's `dev/` sweep/diagnostic scripts are not in the submitted archive, so the complete historical experiments cannot be reproduced from this snapshot alone.

## References and provenance

- [IIT Delhi course starter repository](https://github.com/col7364iitd/2026-a2-student): harness, tests, helper modules, toy data and course documentation.
- Porter (1980), stemming; Ponte & Croft (1998), query likelihood; Zhai & Lafferty (2001), language-model smoothing.
- Hiemstra (2001), document-frequency collection model; Ogilvie & Callan (2003), field weighting.
- Metzler & Croft (2005), term dependence; Tao & Zhai (2007), proximity.
- Lavrenko & Croft (2001), relevance-based language models; RM3 as described in the course primer.

The base scoring extensions, relevance feedback implementation and seed-confidence rule are the project contributions. This is coursework: obtain instructor permission before publicly sharing code or tuned parameters. No new license is asserted for the course scaffold.