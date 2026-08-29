# Benchmark Evaluation Guide

## 1. Benchmark Suite Objectives
The benchmark evaluation suite in `data/benchmark/validation_benchmark.json` tests the validation pipeline against rigorous linguistic failure cases:

1. **Direct Exact Matches**: High lexical and semantic overlap.
2. **Paraphrase / Synonymy**: Same intent, completely different wording.
3. **Topic Overlap without Answering**: High keyword overlap (e.g. mentions France/capital) but fails to answer the question.
4. **Causal & Troubleshooting QA**: Answers providing diagnostic steps.
5. **Opposite / Incompatible Intent**: Mentions related terms but takes the reverse action (e.g., cancel vs upgrade).
6. **Conditional & Entailment**: Answers subject to specific qualification rules.
7. **Negative Answers**: Answers affirming "No" or absence of a feature.
8. **Completely Unrelated Domain Mismatch**: Random text injection.

---

## 2. Evaluation Metrics

The suite evaluates models across four standard metrics:
- **Accuracy**: Percentage of total predictions that match ground truth.
- **Precision**: $\frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$ (Measures avoidance of false relevance alarms).
- **Recall**: $\frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$ (Measures retrieval of genuine answers).
- **F1-Score**: Harmonic mean of Precision and Recall.
- **Latency (ms)**: Average end-to-end execution time per QA pair.

---

## 3. Running Benchmarks

### Via CLI
```bash
faq-validator benchmark
```

### Via Python Script
```bash
python scripts/run_benchmark.py
```

### Via Streamlit UI
Navigate to the **Model Benchmark & Analytics** tab and click **Run Benchmark Suite**.
