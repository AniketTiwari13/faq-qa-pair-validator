"""Integration tests for FastAPI REST API endpoints."""

from fastapi.testclient import TestClient
from faq_validator.api.app import app

client = TestClient(app)


def test_api_health_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models_status" in data


def test_api_models_endpoint():
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "strategy" in data
    assert "models" in data


def test_api_validate_single():
    payload = {
        "question": "How do I reset my password?",
        "answer": "Go to account settings and select Reset Password."
    }
    response = client.post("/api/v1/validate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["question"] == payload["question"]
    assert "status" in data
    assert "confidence_score" in data
    assert "reasoning" in data


def test_api_batch_validate():
    payload = {
        "pairs": [
            {
                "id": "faq-1",
                "question": "How do I reset my password?",
                "answer": "Go to account settings and select Reset Password."
            },
            {
                "id": "faq-2",
                "question": "What is the return policy?",
                "answer": "We accept returns within 30 days of purchase."
            }
        ]
    }
    response = client.post("/api/v1/batch-validate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_processed"] == 2
    assert len(data["results"]) == 2
