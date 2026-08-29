# System Architecture & Technical Design

## 1. Overview
The **FAQ Question-Answer Pair Validation System** is designed to automatically verify whether candidate FAQ answers genuinely address, answer, and align with their corresponding user questions.

Rather than relying on a single simplistic metric (such as keyword matching or raw cosine similarity), the system employs a **Multi-Tier Hybrid Ensemble Architecture** combining:
1. **Lexical & Statistical Baseline (TF-IDF + Syntactic Heuristics)**
2. **Dense Semantic Bi-Encoder (Sentence-Transformers `all-MiniLM-L6-v2`)**
3. **Cross-Encoder Joint-Attention Classifier (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**
4. **Natural Language Inference Entailment Evaluator (`DeBERTa-v3-base-mnli-fever-anli`)**
5. **Calibrated Multi-Model Ensemble Decision Engine with Interpretability Reasoner**

---

## 2. High-Level System Architecture Diagram

```mermaid
flowchart TD
    subgraph Inputs ["Input Interfaces"]
        A1[REST API Client / FastAPI]
        A2[Streamlit Web Dashboard]
        A3[CLI Tool / faq-validator]
        A4[Batch File CSV/JSON]
    end

    subgraph Core ["Core Pipeline Engine"]
        B[Text Cleaner & Normalizer]
        C[Feature Extraction: Lexical & Statistical]
        
        subgraph Models ["Model Verification Tier"]
            D1[TF-IDF Cosine Similarity]
            D2[Bi-Encoder: all-MiniLM-L6-v2]
            D3[Cross-Encoder: ms-marco-MiniLM-L-6-v2]
            D4[NLI Entailment: DeBERTa-v3]
        end
        
        E[Ensemble Decision Engine & Calibrator]
        F[Interpretability & Reasoning Generator]
    end

    subgraph Outputs ["Structured Outputs"]
        G1[Validation Status: Relevant / Irrelevant / Uncertain]
        G2[Confidence Score: 0.0 - 1.0]
        G3[Human-Readable Reasoning]
        G4[Individual Model Score Breakdown]
    end

    A1 --> B
    A2 --> B
    A3 --> B
    A4 --> B
    
    B --> C
    B --> D1
    B --> D2
    B --> D3
    B --> D4
    
    D1 --> E
    D2 --> E
    D3 --> E
    D4 --> E
    C --> E
    
    E --> F
    F --> G1
    F --> G2
    F --> G3
    F --> G4
```

---

## 3. Detailed Component Responsibilities

### 3.1 Preprocessing & Normalization (`src/faq_validator/preprocessing/`)
- **Text Cleaner**: Strips HTML tags, decodes XML/HTML entities, sanitizes control characters, strips diacritics/accents, and normalizes repeated whitespace.
- **Text Normalizer**: Expands English conversational contractions (e.g. `can't` -> `cannot`) and unifies casing.
- **Tokenizer**: Alphanumeric token extraction with optional stopword filtering without external network calls.

### 3.2 Feature Engineering (`src/faq_validator/features/`)
- **Lexical Overlap**: Computes Jaccard Similarity, Sørensen-Dice Coefficient, Overlap Coefficient, and Question Containment Ratio.
- **Syntactic Alignment**: Classifies question archetype (e.g., *How-To*, *Why*, *Where*, *Boolean/Confirmation*) and inspects answer structure (e.g., presence of imperative action verbs or affirmative/negative starters).

### 3.3 Model Zoo (`src/faq_validator/models/`)
- **TF-IDF Validator (`tfidf_validator.py`)**: Computes sublinear TF-IDF character/word n-gram vector representations and evaluates cosine similarity. Serves as a fast lexical overlap detector.
- **Bi-Encoder Validator (`bi_encoder.py`)**: Maps questions and answers into 384-dimensional dense semantic vectors using `sentence-transformers/all-MiniLM-L6-v2`. Computes normalized cosine distance. Excels at detecting paraphrasing and synonymy at low compute latency (~10ms).
- **Cross-Encoder Validator (`cross_encoder.py`)**: Feeds Question and Answer simultaneously into a joint multi-head self-attention transformer (`cross-encoder/ms-marco-MiniLM-L-6-v2`). Produces a calibrated relevance probability via Sigmoid function. Resolves subtle semantic mismatches that bi-encoders miss.
- **NLI Validator (`nli_validator.py`)**: Formulates relevance as an entailment hypothesis testing whether the answer logically satisfies the question using `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.

### 3.4 Ensemble Decision Engine (`src/faq_validator/models/ensemble.py`)
- Combines individual model probabilities using calibrated weights:
  $$\text{Score}_{\text{ensemble}} = w_1 S_{\text{TF-IDF}} + w_2 S_{\text{Bi-Encoder}} + w_3 S_{\text{Cross-Encoder}} + w_4 S_{\text{NLI}}$$
- Implements an **Uncertainty Margin Band**:
  - Score $\ge 0.65$: **Relevant** (High Confidence)
  - Score $\le 0.45$: **Irrelevant** (High Confidence)
  - $0.45 < \text{Score} < 0.65$: **Uncertain / Review Required** (Flags for human editorial curation)

---

## 4. Key Failure Modes & Mitigations

| Failure Mode | Root Cause | Architectural Mitigation |
| :--- | :--- | :--- |
| **High Keyword Overlap but Wrong Topic** | Example: Q: "What is your refund policy?" A: "Our privacy policy covers personal data." | Cross-Encoder joint attention down-weights lexical matches that do not address the core question intent. |
| **Paraphrased / No Overlap** | Example: Q: "How do I recover access?" A: "Click 'Forgot Password' on the login screen." | Bi-Encoder dense semantic space aligns recovery intent with password reset instructions. |
| **Opposite Intent** | Example: Q: "How do I upgrade?" A: "To downgrade or cancel, visit settings." | NLI entailment scoring detects contradictory or mismatched intent. |
| **Cold-Start Latency** | Loading multi-transformer weights on the first HTTP request. | FastAPI lifespan event preloads and warms up all active models on server startup. |
| **Memory Consumption on CPU** | Large batch sizes causing Out-Of-Memory (OOM). | Configurable batch size parameter and lightweight distilled checkpoints (MiniLM-L6: ~80MB). |

---

## 5. Free-Only & Open-Source Compliance
Every single component in this architecture runs locally or on your self-hosted server with **zero paid API keys, zero token fees, zero subscription costs, and 100% permissive open-source licenses (MIT, Apache-2.0, BSD-3)**.
