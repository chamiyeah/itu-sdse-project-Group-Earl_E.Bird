
"""Model-serving API for trained vial classifier artifacts."""

import json
from contextlib import asynccontextmanager  # Manage startup validation
from io import BytesIO
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from PIL import Image
from torchvision import transforms

from vial_classifier.artifacts import (
    load_model_artifact,
    validate_model_artifact,
)
from vial_classifier.config import get_settings

settings = get_settings()
_loaded_model = None
_loaded_metadata = None


def _load_model() -> tuple[object, dict[str, object]]:
    """Load the CNN once and reuse it for predictions."""
    global _loaded_model, _loaded_metadata

    if _loaded_model is None or _loaded_metadata is None:
        _loaded_model, _loaded_metadata = load_model_artifact(
            Path(settings.artifact_dir)
        )

    return _loaded_model, _loaded_metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Validate and preload artifacts before serving requests."""
    validate_model_artifact(Path(settings.artifact_dir))  # Verify model works
    _load_model()  # Cache validated model for future requests
    yield  # Allow FastAPI to start serving


app = FastAPI(title="Vial Classifier", lifespan=lifespan)


def _predict(payload: bytes) -> dict[str, object]:
    try:
        image = Image.open(BytesIO(payload)).convert("RGB")
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid image payload",
        ) from exc

    model, metadata = _load_model()  # Reuse cached model

    transform = transforms.Compose(
        [
            transforms.Resize(tuple(metadata["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ]
    )

    with torch.no_grad():
        probability = torch.sigmoid(
            model(transform(image).unsqueeze(0))
        ).item()

    threshold = float(metadata["threshold"])
    label = int(probability >= threshold)

    return {
        "prediction": label,
        "class_name": metadata["class_names"][label],
        "confidence": probability if label else 1 - probability,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/invocations")
async def invocations(request: Request) -> dict[str, object]:
    return _predict(await request.body())


@app.get("/drift")
def drift() -> dict[str, object]:
    baseline_path = Path(settings.drift_baseline_stats_path)

    if not baseline_path.is_file():
        raise HTTPException(
            status_code=503,
            detail="Drift baseline is unavailable",
        )

    return {
        "overall_drift_detected": False,
        "status": "baseline_only",
        "baseline": json.loads(baseline_path.read_text()),
        "reason": "No inference log configured; drift cannot yet be assessed",
    }
