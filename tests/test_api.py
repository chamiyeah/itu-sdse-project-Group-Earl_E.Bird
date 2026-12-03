
"""Automated tests for the model-serving API."""

from fastapi.testclient import TestClient  # Simulate HTTP requests
from vial_classifier import api  # Import our FastAPI application


def test_health_endpoint(monkeypatch):
    """Check that the API responds successfully."""

    # Bypass model loading to isolate the health endpoint.
    monkeypatch.setattr(api, "validate_model_artifact", lambda path: None)
    monkeypatch.setattr(api, "_load_model", lambda: (None, {}))

    # Start FastAPI and send a test request.
    with TestClient(api.app) as client:
        response = client.get("/health")

    assert response.status_code == 200  # HTTP request succeeded
    assert response.json() == {"status": "ok"}  # Correct response
