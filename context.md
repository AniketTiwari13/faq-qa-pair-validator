# FAQ Question-Answer Pair Validation: Comprehensive Project Context

## 1. Problem Statement & Objectives
**Goal**: Given a collection of FAQ question-answer pairs, determine whether each candidate answer genuinely addresses and answers its corresponding question.

### Concrete Example:
- **Question**: *"How do I reset my password?"*
- **Answer**: *"Go to account settings and select Reset Password."*
- **Result**: `Relevant` (Confidence: 92%, High Confidence Relevant Match)

- **Counter Example**:
  - **Question**: *"How do I update my payment method?"*
  - **Answer**: *"Our servers are located in North America and Western Europe."*
  - **Result**: `Irrelevant` (Confidence: 8%, Topic/Domain Mismatch)

---

## 2. Requirements & Constraints

### 2.1 Functional Requirements
- **Single & Batch Validation**: Support validation of individual QA pairs and entire FAQ knowledge bases (CSV / JSON).
- **Multi-Model Pipeline**: Support TF-IDF baseline, Dense Bi-Encoder embeddings, Cross-Encoder reranking, and Zero-Shot NLI entailment.
- **Explainability / Interpretability**: Provide human-readable explanations and per-model score breakdowns alongside final status.
- **REST API**: Expose `/health`, `/models`, `/validate`, and `/batch-validate` via FastAPI.
- **Interactive UI**: Deliver a web interface (Streamlit) for manual testing, batch file auditing, and automated benchmarking.
- **CLI Utility**: Provide a command-line interface for CI/CD integration and batch processing.

### 2.2 Non-Functional Requirements
- **Latency**: Single pair inference under 100ms on standard CPU.
- **Determinism & Reproducibility**: Seeded pipelines and calibrated thresholds.
- **Extensibility**: Modular base class (`BaseValidator`) allowing drop-in replacement or addition of new models.
- **Robustness**: Graceful handling of empty strings, malformed HTML, non-English unicode characters, and model loading failures.

### 2.3 Strict Constraint: 100% Free-Only & Open-Source
- **Zero Paid Dependencies**: No OpenAI API credits, no Pinecone/CoHere/Anthropic paid endpoints, no enterprise licenses.
- **Permissive Open-Source**: All models (`sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `DeBERTa-v3`) and packages (`scikit-learn`, `torch`, `transformers`, `fastapi`, `streamlit`) are licensed under Apache-2.0, MIT, or BSD-3.
- **Local / Self-Hosted Execution**: Runs entirely on local machines or free server instances without internet dependency after weights are cached.

---

## 3. Architecture Evolution & Iterative Improvements

### Version 1 (Initial Draft / Naive Approach):
- Single TF-IDF cosine similarity model with static threshold ($0.5$).
- **Problems Identified**:
  - Failed completely on synonyms/paraphrasing (*"How do I recover access?"* vs *"Click Forgot Password"*).
  - Susceptible to topic keywords matching without actually answering the question (*"France capital"* vs *"France is a member state"*).
  - No handling of edge cases like negation, instructions, or structural alignment.

### Version 2 (Dense Embedding Bi-Encoder):
- Added `sentence-transformers/all-MiniLM-L6-v2` with cosine distance.
- **Problems Identified**:
  - Bi-encoders embed sentences into independent vectors and take dot products; they lack token-level cross-attention and struggle when answers mention related terms with opposite or non-answering intent.

### Version 3 (Final Production Architecture - Multi-Tier Ensemble):
- Added **Cross-Encoder (`ms-marco-MiniLM-L-6-v2`)** for joint multi-head attention.
- Added **NLI Entailment (`DeBERTa-v3-base-mnli`)** for logical premise validation.
- Introduced **Uncertainty Margin Banding** ($0.45 - 0.65$) to separate high-confidence decisions from ambiguous cases needing human review.
- Added **Syntactic & Discourse Feature Extractors** (Action verb detection, question archetype classification).
- Built unified **Ensemble Arbitration Engine** with configurable weights and interpretability generation.

---

## 4. Repository Layout & Module Organization

```
NLP Project1/
├── .github/workflows/ci.yml    # Continuous Integration pipeline
├── config/                     # YAML system and logging configurations
├── data/
│   ├── raw/                    # Sample raw FAQ datasets
│   ├── processed/              # Processed / audited validation outputs
│   └── benchmark/              # Standardized validation benchmark suite
├── docs/                       # Architecture, API reference, Model Zoo, Benchmark guides
├── src/faq_validator/
│   ├── core/                   # Schemas (Pydantic), Config, Logger, Exceptions
│   ├── preprocessing/          # Cleaner, Normalizer, Tokenizer
│   ├── features/               # Lexical overlap & Statistical syntactic features
│   ├── models/                 # BaseValidator, TF-IDF, Bi-Encoder, Cross-Encoder, NLI, Ensemble
│   ├── evaluation/             # Metrics and Automated Benchmark Runner
│   ├── api/                    # FastAPI app and REST route handlers
│   ├── ui/                     # Streamlit interactive web dashboard
│   └── cli/                    # Typer + Rich command-line application
├── tests/                      # Unit & integration test suites
├── scripts/                    # Model download, benchmarking, and batch evaluation scripts
├── pyproject.toml              # Build & dependency management
├── requirements.txt            # Pinned open-source production dependencies
├── requirements-dev.txt        # Development and testing tools
├── README.md                   # Primary user documentation
└── context.md                  # Comprehensive context & reference document
```

---

## 5. Development & Contribution Guide

### Environment Setup
```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install package in editable mode with development tools
pip install -e ".[dev]"

# 3. Cache open-source model weights locally
python scripts/download_models.py
```

### Running Tests & Quality Checks
```bash
# Run pytest with coverage report
pytest tests

# Run linter
ruff check src tests
```

### Starting the Applications
```bash
# Start FastAPI REST server
uvicorn faq_validator.api.app:app --host 0.0.0.0 --port 8000 --reload

# Start Streamlit Web Dashboard
streamlit run src/faq_validator/ui/app.py

# Run CLI Validation
faq-validator validate -q "How do I reset password?" -a "Click Reset Password in Settings." --verbose
```
