from fastapi.testclient import TestClient
from src.main import app

def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

def test_prediction_endpoint():
    with TestClient(app) as client:
        response = client.post("/predict", json={
            "study_hours": 5, "attendance": 90, "previous_score": 75,
            "assignments_completed": 14, "sleep_hours": 7
        })
        assert response.status_code == 200
        body = response.json()
        assert 0 <= body["predicted_score"] <= 100
        assert body["performance"]

def test_validation_rejects_invalid_attendance():
    with TestClient(app) as client:
        response = client.post("/predict", json={
            "study_hours": 5, "attendance": 120, "previous_score": 75,
            "assignments_completed": 14, "sleep_hours": 7
        })
        assert response.status_code == 422
