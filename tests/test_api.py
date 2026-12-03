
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

def test_invalid_image_returns_400(monkeypatch):
    """Check that the API rejects invalid image data."""

    # Bypass startup checks to isolate image validation.
    monkeypatch.setattr(api, "validate_model_artifact", lambda path: None)
    monkeypatch.setattr(api, "_load_model", lambda: (None, {}))

    with TestClient(api.app) as client:
        response = client.post(
            "/invocations",
            content=b"not a real image",
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image payload"


def test_valid_image_returns_prediction(monkeypatch):
    """Check that the API processes a valid image."""

    import io  # Store the image in memory
    from PIL import Image  # Generate a test image
    from unittest.mock import Mock  # Simulate the CNN

    # Create a valid 64x64 RGB image.
    image = Image.new("RGB", (64, 64), color="white")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")

    # Mock model startup validation and model loading.
    monkeypatch.setattr(api, "validate_model_artifact", lambda path: None)

    model = Mock(return_value=__import__("torch").tensor([[0.0]]))
    metadata = {
        "image_size": [64, 64],
        "threshold": 0.5,
        "class_names": ["clean", "defective"],
    }
    monkeypatch.setattr(api, "_load_model", lambda: (model, metadata))

    # Send the image to the API.
    with TestClient(api.app) as client:
        response = client.post(
            "/invocations",
            content=buffer.getvalue(),
        )

    assert response.status_code == 200
    assert response.json()["prediction"] in [0, 1]
    assert response.json()["class_name"] in ["clean", "defective"]
    assert 0 <= response.json()["confidence"] <= 1

def test_startup_rejects_invalid_artifacts(monkeypatch):
    """API must not start when model validation fails."""

    import pytest  # Check that an exception is raised

    def fail_validation(path):
        raise ValueError("Invalid model artifacts")  # Simulate broken model

    # Simulate model validation failing at startup.
    monkeypatch.setattr(api, "validate_model_artifact", fail_validation)

    # Startup must fail instead of allowing the API to serve requests.
    with pytest.raises(ValueError, match="Invalid model artifacts"):
        with TestClient(api.app):
            pass
