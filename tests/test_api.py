
"""Automated tests for the model-serving API."""

'''
AUTOMATED FASTAPI INTEGRATION TESTS
===================================

PURPOSE:
This file automatically verifies that our vial classifier API
behaves correctly when receiving requests and starting up.


THE FIVE TESTS:
1. test_health_endpoint
   Checks that /health returns HTTP 200 and {"status": "ok"}.

2. test_invalid_image_returns_400
   Sends invalid image bytes to /invocations.
   Expects HTTP 400 rather than an application crash.

3. test_valid_image_returns_prediction
   Sends a generated image to /invocations.
   Uses a mocked CNN to verify the prediction response.

4. test_startup_rejects_invalid_artifacts
   Simulates corrupted model artifacts.
   Checks that FastAPI refuses to start.

5. test_drift_returns_baseline
   Creates a temporary baseline JSON file.
   Checks that /drift returns its contents correctly.

HOW TO RUN:
Activate the mlops environment and run:

    python -m pytest tests/test_api.py -q

To run every project test:

    python -m pytest -q

HOW TO INTERPRET RESULTS:
    ..... [100%]  = All five tests passed.
    5 passed      = All API checks succeeded.
    F             = A test failed.
    E             = An error occurred during testing.
    Warnings      = Notices; not necessarily failures.

Example:
    ....F [100%]
    4 passed, 1 failed

This means four tests succeeded and one failed.
Read the FAILURES section to identify the failing test.

HOW IT WORKS:
1. Pytest discovers functions beginning with "test_".
2. FastAPI's TestClient simulates HTTP requests to our API.
3. Each test checks the actual response against an expected result.
4. Assertions determine whether each test passes or fails.
5. Monkeypatch temporarily replaces dependencies where needed.
6. Pytest automatically restores those replacements afterward.
'''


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


def test_drift_returns_baseline(monkeypatch, tmp_path):
    """Check that the drift endpoint returns stored baseline data."""
    import json
    from types import SimpleNamespace  # Create temporary test settings

    # Create a fake baseline with known values.
    baseline = {"class_distribution": {"total": 9}}
    baseline_file = tmp_path / "drift_baseline_stats.json"
    baseline_file.write_text(json.dumps(baseline))

    # Temporarily replace API settings with our test configuration.
    monkeypatch.setattr(
        api,
        "settings",
        SimpleNamespace(
            artifact_dir=api.settings.artifact_dir,  # Keep original model directory
            drift_baseline_stats_path=baseline_file,  # Use fake baseline file
        ),
    )

    # Bypass model loading to isolate the drift endpoint.
    monkeypatch.setattr(api, "validate_model_artifact", lambda path: None)
    monkeypatch.setattr(api, "_load_model", lambda: (None, {}))

    # Request baseline statistics.
    with TestClient(api.app) as client:
        response = client.get("/drift")

    # Verify the response.
    assert response.status_code == 200
    assert response.json()["status"] == "baseline_only"
    assert response.json()["baseline"] == baseline
