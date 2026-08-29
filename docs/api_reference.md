# REST API Reference & Specification

The FAQ QA Pair Validation Service exposes a FastAPI-powered REST interface.

**Base URL**: `http://localhost:8000/api/v1`  
**Interactive Swagger UI**: `http://localhost:8000/docs`  
**OpenAPI Spec JSON**: `http://localhost:8000/openapi.json`

---

## Endpoints

### 1. Health Check
`GET /api/v1/health`

**Response (`200 OK`)**:
```json
{
  "status": "healthy",
  "service": "FAQ QA Pair Validator",
  "version": "1.0.0",
  "models_status": {
    "tfidf": true,
    "bi_encoder": true,
    "cross_encoder": true,
    "nli": true
  }
}
```

---

### 2. Model Information & Configuration
`GET /api/v1/models`

**Response (`200 OK`)**:
```json
{
  "strategy": "weighted_vote",
  "decision_threshold": 0.55,
  "models": {
    "tfidf": {
      "name": "tfidf_baseline",
      "threshold": 0.3,
      "is_loaded": true
    },
    "bi_encoder": {
      "name": "bi_encoder_semantic",
      "threshold": 0.65,
      "is_loaded": true
    },
    "cross_encoder": {
      "name": "cross_encoder_reranker",
      "threshold": 0.5,
      "is_loaded": true
    }
  }
}
```

---

### 3. Validate Single QA Pair
`POST /api/v1/validate`

**Request Body**:
```json
{
  "id": "faq-001",
  "question": "How do I reset my password?",
  "answer": "Go to account settings and select Reset Password.",
  "category": "Security"
}
```

**Response (`200 OK`)**:
```json
{
  "id": "faq-001",
  "question": "How do I reset my password?",
  "answer": "Go to account settings and select Reset Password.",
  "status": "Relevant",
  "confidence_score": 0.8842,
  "reasoning": "High confidence relevant match. Combined Score: 0.88 [Threshold: 0.55]. Model Breakdown -> TFIDF: 0.82 (✓), BI_ENCODER: 0.89 (✓), CROSS_ENCODER: 0.94 (✓), NLI: 0.85 (✓).",
  "model_scores": {
    "tfidf": {
      "model_name": "tfidf_baseline",
      "raw_score": 0.82,
      "normalized_score": 0.82,
      "threshold": 0.3,
      "is_relevant": true,
      "latency_ms": 0.4
    },
    "bi_encoder": {
      "model_name": "bi_encoder_semantic",
      "raw_score": 0.89,
      "normalized_score": 0.89,
      "threshold": 0.65,
      "is_relevant": true,
      "latency_ms": 12.3
    }
  },
  "processing_time_ms": 32.5
}
```

---

### 4. Batch Validation
`POST /api/v1/batch-validate`

**Request Body**:
```json
{
  "pairs": [
    {
      "id": "faq-001",
      "question": "How do I reset my password?",
      "answer": "Go to account settings and select Reset Password."
    },
    {
      "id": "faq-002",
      "question": "Where can I find billing invoices?",
      "answer": "Our team works Monday to Friday."
    }
  ]
}
```

**Response (`200 OK`)**:
```json
{
  "total_processed": 2,
  "relevant_count": 1,
  "irrelevant_count": 1,
  "uncertain_count": 0,
  "results": [ ... ],
  "total_latency_ms": 54.2
}
```
