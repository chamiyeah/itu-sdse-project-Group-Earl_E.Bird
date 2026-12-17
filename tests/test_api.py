
"""Automated tests for the model-serving API."""

'''
AUTOMATED FASTAPI INTEGRATION TESTS
===================================

PURPOSE:
This file automatically verifies that our vial classifier API
behaves correctly when receiving requests and starting up.


THE TESTS:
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
   Creates a temporary baseline JSON file, with no inference log.
   Checks that /drift returns the baseline-only answer.

6. test_invocation_is_logged
   Checks that /invocations appends timestamp, prediction and the raw
   sigmoid confidence to the inference log.

7. test_drift_assesses_logged_requests
   Sends two images, then checks that /drift runs the KS tests over them.

8. test_drift_ignores_logs_older_than_days
   Old log entries fall outside the window: baseline-only answer.

9. test_drift_without_baseline_returns_503

The autouse fixture points the baseline and the inference log to a temporary
folder, so the tests never write into the real artifacts/ folder!!!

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


import io
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace  # Create temporary test settings
from unittest.mock import Mock  # Simulate the CNN

import pytest
import torch
from fastapi.testclient import TestClient  # Simulate HTTP requests
from PIL import Image

from vial_classifier import api  # Import our FastAPI application

BASELINE = {
    "image_statistics": {"mean_r": -2.1},
    "class_distribution": {"class_0_count": 24, "class_1_count": 88, "total": 112},
    "prediction_distribution": {"pred_0_count": 24, "pred_1_count": 88, "total": 112},
    "confidence_statistics": {"mean": 0.7, "std": 0.3, "min": 0.0, "max": 1.0},
}
METADATA = {
    "image_size": [64, 64],
    "threshold": 0.5,
    "class_names": ["clean", "defective"],
}


@pytest.fixture(autouse=True)
def test_settings(monkeypatch, tmp_path):
    """Keep the real model settings, but put baseline and log in tmp_path."""
    real = api.settings
    settings = SimpleNamespace(
        artifact_dir=real.artifact_dir,
        transform_mean=real.transform_mean,
        transform_std=real.transform_std,
        drift_baseline_stats_path=str(tmp_path / "drift_baseline_stats.json"),
        inference_log_path=str(tmp_path / "inference_log.json"),
    )
    monkeypatch.setattr(api, "settings", settings)
    return settings


def jpeg_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color="white").save(buffer, format="JPEG")
    return buffer.getvalue()


def mock_model(monkeypatch, logit=0.0):
    """Skip startup validation and serve a CNN that always returns `logit`."""
    monkeypatch.setattr(api, "validate_model_artifact", lambda path: None)
    model = Mock(return_value=torch.tensor([[logit]]))
    monkeypatch.setattr(api, "_load_model", lambda: (model, METADATA))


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


def test_drift_returns_baseline(monkeypatch, test_settings):
    """Without logged requests, /drift returns the stored baseline only."""
    baseline = {"class_distribution": {"total": 9}}
    with open(test_settings.drift_baseline_stats_path, "w") as f:
        json.dump(baseline, f)

    # Bypass model loading to isolate the drift endpoint.
    monkeypatch.setattr(api, "validate_model_artifact", lambda path: None)
    monkeypatch.setattr(api, "_load_model", lambda: (None, {}))

    with TestClient(api.app) as client:
        response = client.get("/drift")

    assert response.status_code == 200
    assert response.json()["status"] == "baseline_only"
    assert response.json()["overall_drift_detected"] is False
    assert response.json()["num_samples"] == 0
    assert response.json()["baseline"] == baseline


def test_invocation_is_logged(monkeypatch, test_settings):
    # logit 2.0 -> sigmoid 0.8808: defective, returned confidence 0.8808
    mock_model(monkeypatch, logit=2.0)

    with TestClient(api.app) as client:
        client.post("/invocations", content=jpeg_bytes())
        client.post("/invocations", content=jpeg_bytes())

    with open(test_settings.inference_log_path) as f:
        logs = json.load(f)
    assert len(logs) == 2
    assert set(logs[0]) == {"timestamp", "prediction", "confidence"}
    assert logs[0]["prediction"] == 1
    assert logs[0]["confidence"] == pytest.approx(torch.sigmoid(torch.tensor(2.0)).item())
    assert datetime.fromisoformat(logs[0]["timestamp"]).tzinfo is not None


def test_clean_prediction_logs_the_raw_probability(monkeypatch, test_settings):
    #The response gives 1 - p for clean, but the log keeps p like the baseline does.
    mock_model(monkeypatch, logit=-2.0)

    with TestClient(api.app) as client:
        body = client.post("/invocations", content=jpeg_bytes()).json()

    with open(test_settings.inference_log_path) as f:
        logged = json.load(f)[0]
    assert body["prediction"] == logged["prediction"] == 0
    assert logged["confidence"] == pytest.approx(1 - body["confidence"])


def test_invalid_image_is_not_logged(monkeypatch, test_settings):
    mock_model(monkeypatch)

    with TestClient(api.app) as client:
        client.post("/invocations", content=b"not a real image")

    assert not api.Path(test_settings.inference_log_path).exists()


def test_drift_assesses_logged_requests(monkeypatch, test_settings):
    with open(test_settings.drift_baseline_stats_path, "w") as f:
        json.dump(BASELINE, f)
    mock_model(monkeypatch, logit=2.0)

    with TestClient(api.app) as client:
        client.post("/invocations", content=jpeg_bytes())
        client.post("/invocations", content=jpeg_bytes())
        response = client.get("/drift")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "drift_assessed"
    assert body["num_samples"] == 2
    assert isinstance(body["overall_drift_detected"], bool)
    assert body["class_distribution"] == {"class_0_count": 0, "class_1_count": 2, "total": 2}
    assert 0 <= body["confidence_drift"]["ks_pvalue"] <= 1
    assert 0 <= body["class_distribution_drift"]["ks_pvalue"] <= 1
    assert body["baseline"] == BASELINE


def test_drift_ignores_logs_older_than_days(monkeypatch, test_settings):
    with open(test_settings.drift_baseline_stats_path, "w") as f:
        json.dump(BASELINE, f)
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    with open(test_settings.inference_log_path, "w") as f:
        json.dump([{"timestamp": old, "prediction": 1, "confidence": 0.9}], f)
    mock_model(monkeypatch)

    with TestClient(api.app) as client:
        default_window = client.get("/drift").json()
        wide_window = client.get("/drift", params={"days": 30}).json()

    assert default_window["status"] == "baseline_only"
    assert wide_window["status"] == "drift_assessed"
    assert wide_window["num_samples"] == 1


def test_drift_rejects_days_below_1(monkeypatch):
    mock_model(monkeypatch)

    with TestClient(api.app) as client:
        response = client.get("/drift", params={"days": 0})

    assert response.status_code == 422


def test_drift_without_baseline_returns_503(monkeypatch):
    mock_model(monkeypatch)

    with TestClient(api.app) as client:
        response = client.get("/drift")

    assert response.status_code == 503
