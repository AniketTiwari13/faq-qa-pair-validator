# Model Zoo & Performance Benchmarks

This document provides technical specifications, licensing, memory footprints, and architectural characteristics for all models incorporated in the FAQ QA Pair Validation suite.

---

## Model Inventory & Specifications

| Model Identifier | Architecture | License | Parameter Size | Memory (RAM/VRAM) | Avg CPU Latency | Key Strengths |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TF-IDF + Cosine** | Statistical N-Gram Vectorizer | BSD-3 (Scikit-Learn) | N/A | < 10 MB | < 0.5 ms | Ultra-fast lexical overlap; exact keyword match validation. |
| **`all-MiniLM-L6-v2`** | 6-layer 384-d Bi-Encoder Transformer | Apache-2.0 | 22.7 Million | ~80 MB | ~10-15 ms | High-throughput dense semantic similarity; handles paraphrasing. |
| **`ms-marco-MiniLM-L-6-v2`** | 6-layer Cross-Encoder Transformer | Apache-2.0 | 22.7 Million | ~80 MB | ~25-35 ms | Deep joint attention over Q&A tokens; highly sensitive to query relevance. |
| **`DeBERTa-v3-base-mnli-fever-anli`** | 12-layer DeBERTa-v3 NLI Model | MIT | 86.0 Million | ~350 MB | ~80-120 ms | Strongest logical reasoning; detects subtle contradictions and topic drift. |

---

## Decision Thresholds & Calibration

The system normalizes all raw outputs to the range $[0.0, 1.0]$. The default calibrated thresholds are:

```yaml
models:
  tfidf:
    similarity_threshold: 0.30
  bi_encoder:
    similarity_threshold: 0.65
  cross_encoder:
    relevance_threshold: 0.50
  nli:
    entailment_threshold: 0.60

ensemble:
  decision_threshold: 0.55
  uncertainty_margin: 0.10
```

- **Relevant**: Combined Ensemble Score $\ge 0.65$
- **Uncertain (Needs Human Review)**: $0.45 < \text{Score} < 0.65$
- **Irrelevant**: Combined Ensemble Score $\le 0.45$

---

## Offline Model Pre-Caching

To cache all models locally for air-gapped or reproducible production deployment:

```bash
python scripts/download_models.py
```
Models will be saved directly into `./models/cache` (or the directory specified in `.env`).
