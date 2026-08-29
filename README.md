# 🔍 FAQ Question-Answer Pair Validation System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://faq-pair-validator-aniket.streamlit.app/)
[![CI Pipeline](https://github.com/AniketTiwari13/faq-qa-pair-validator/actions/workflows/ci.yml/badge.svg)](https://github.com/AniketTiwari13/faq-qa-pair-validator)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Framework: FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com)

> A production-grade, 100% free and open-source Natural Language Processing (NLP) system designed to determine whether candidate FAQ answers genuinely address and answer their corresponding questions.

🔗 **Live Web Application**: [https://faq-pair-validator-aniket.streamlit.app/](https://faq-pair-validator-aniket.streamlit.app/)

---

## 📌 Problem Statement

Given a collection of FAQ question-answer pairs, determine whether each answer actually addresses its corresponding question.

### Example
```text
Question: How do I reset my password?
Answer: Go to account settings and select Reset Password.

Result: Relevant (Confidence: 92.4%, High confidence relevant match)
```

### Counter-Example (Off-Topic / Mismatched)
```text
Question: How do I update my payment method?
Answer: Our servers are located in North America and Western Europe.

Result: Irrelevant (Confidence: 8.1%, High confidence irrelevant / off-topic)
```

---

## ✨ Key Features

- **Multi-Tier Hybrid Architecture**: Combines TF-IDF lexical matching, Bi-Encoder dense semantic similarity (`all-MiniLM-L6-v2`), Cross-Encoder joint-attention (`ms-marco-MiniLM-L-6-v2`), and Zero-Shot Natural Language Inference (`DeBERTa-v3`).
- **Explainable Decisions**: Generates human-readable reasoning and per-model score breakdowns for every validation.
- **Uncertainty Margin Banding**: Automatically flags borderline cases ($0.45 < \text{Score} < 0.65$) for human editorial review.
- **FastAPI REST Service**: Production-ready asynchronous API with `/validate`, `/batch-validate`, `/health`, and `/models` endpoints.
- **Interactive Streamlit Dashboard**: 3-in-1 web interface for real-time single-pair testing, batch CSV/JSON knowledge base audits, and automated benchmark evaluations.
- **Rich Command Line Interface (CLI)**: Fast CLI for CI/CD checks, data pipelines, and local terminal validation.
- **100% Free & Open-Source**: Zero paid API keys, zero token costs, permissive MIT/Apache-2.0 licenses.

---

## 🏛️ System Architecture

```mermaid
flowchart LR
    A[Input QA Pair] --> B[Preprocessing & Cleaner]
    B --> C1[TF-IDF Baseline]
    B --> C2[Bi-Encoder: all-MiniLM-L6-v2]
    B --> C3[Cross-Encoder: ms-marco-MiniLM]
    B --> C4[NLI: DeBERTa-v3]
    
    C1 --> D[Ensemble Arbitration Engine]
    C2 --> D
    C3 --> D
    C4 --> D
    
    D --> E[Decision & Reasoning Generator]
    E --> F[Status: Relevant / Irrelevant / Uncertain]
```

Detailed architectural specifications are available in [docs/architecture.md](file:///c:/Users/Aniket%20Tiwari/Desktop/Projects/NLP%20Project1/docs/architecture.md).

---

## 📂 Repository Structure

```text
NLP Project1/
├── .github/workflows/ci.yml    # Automated CI linting and pytest pipeline
├── config/
│   ├── default_config.yaml     # System, model thresholds & ensemble weights
│   └── logging_config.yaml    # Rotating file & console logging config
├── data/
│   ├── raw/                    # Raw sample FAQ datasets
│   ├── processed/              # Processed / audited QA validation outputs
│   └── benchmark/              # Standardized validation benchmark test suite
├── docs/
│   ├── architecture.md         # Full architectural design & failure modes
│   ├── model_zoo.md            # Model specifications, sizes & licenses
│   ├── api_reference.md        # REST API endpoints & JSON payloads
│   └── benchmark_guide.md      # Benchmark metrics & challenge types
├── src/faq_validator/
│   ├── core/                   # Schemas (Pydantic), Settings, Logger, Exceptions
│   ├── preprocessing/          # Cleaner, Normalizer, Tokenizer
│   ├── features/               # Lexical overlap & Statistical syntactic features
│   ├── models/                 # BaseValidator, TF-IDF, Bi-Encoder, Cross-Encoder, NLI, Ensemble
│   ├── evaluation/             # Metrics and Benchmark Runner
│   ├── api/                    # FastAPI application and routes
│   ├── ui/                     # Streamlit interactive dashboard
│   └── cli/                    # Typer & Rich CLI application
├── tests/
│   ├── conftest.py             # Shared fixtures and mock data
│   ├── unit/                   # Unit tests for preprocessing, features, models
│   └── integration/            # End-to-end pipeline & API integration tests
├── scripts/
│   ├── download_models.py      # Offline model pre-caching utility
│   ├── run_benchmark.py        # Benchmark suite execution script
│   └── run_batch_evaluation.py # Batch dataset evaluation script
├── .env.example                # Environment variable configuration template
├── .gitignore                  # Git ignore rules for ML & Python
├── LICENSE                     # MIT Open-Source License
├── Makefile                    # Make commands for developer workflows
├── pyproject.toml              # Modern Python packaging & dependencies
├── requirements.txt            # Pinned production dependencies
├── requirements-dev.txt        # Development and testing tools
├── README.md                   # Primary project overview
└── context.md                  # Comprehensive persistent context documentation
```

---

## 🚀 Quick Start Guide

### 1. Installation

```bash
# Clone repository
git clone https://github.com/example/faq-validator.git
cd faq-validator

# Create virtual environment
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on Linux/macOS:
source venv/bin/activate

# Install package in editable mode
pip install -e .
```

### 2. Pre-Cache Open-Source Models (Optional for Offline Use)
```bash
python scripts/download_models.py
```

---

## 🖥️ Usage

### A. Command Line Interface (CLI)

**Validate a single QA pair:**
```bash
faq-validator validate \
  --question "How do I reset my password?" \
  --answer "Go to account settings and select Reset Password." \
  --verbose
```

**Audit a full FAQ dataset file:**
```bash
faq-validator audit --input data/raw/sample_faq_raw.json --output audit_results.json
```

**Run benchmark evaluation:**
```bash
faq-validator benchmark
```

---

### B. Interactive Web Dashboard (Streamlit)

Access the live cloud-hosted application directly:
👉 **[https://faq-pair-validator-aniket.streamlit.app/](https://faq-pair-validator-aniket.streamlit.app/)**

Or launch the dashboard locally:

```bash
streamlit run streamlit_app.py
```
Or use the Makefile shortcut:
```bash
make run-ui
```
Open your browser at `http://localhost:8501`.

---

### C. REST API (FastAPI)

**Start the REST API server:**
```bash
uvicorn faq_validator.api.app:app --host 0.0.0.0 --port 8000 --reload
```
Or use the Makefile shortcut:
```bash
make run-api
```

**API Request Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/validate" \
     -H "Content-Type: application/json" \
     -d '{
       "question": "How do I reset my password?",
       "answer": "Go to account settings and select Reset Password."
     }'
```

**API Response:**
```json
{
  "question": "How do I reset my password?",
  "answer": "Go to account settings and select Reset Password.",
  "status": "Relevant",
  "confidence_score": 0.8842,
  "reasoning": "High confidence relevant match. Combined Score: 0.88 [Threshold: 0.55]. Model Breakdown -> TFIDF: 0.82 (✓), BI_ENCODER: 0.89 (✓), CROSS_ENCODER: 0.94 (✓), NLI: 0.85 (✓).",
  "processing_time_ms": 32.5
}
```

Interactive Swagger documentation is available at `http://localhost:8000/docs`.

---

## 🧪 Testing & Code Quality

Run the test suite with coverage:
```bash
pytest tests/
```

Run linters:
```bash
ruff check src tests
```

---

## 📜 License

This project is licensed under the terms of the **MIT License**. See [LICENSE](file:///c:/Users/Aniket%20Tiwari/Desktop/Projects/NLP%20Project1/LICENSE) for details. All incorporated models and libraries are 100% free and open-source.
