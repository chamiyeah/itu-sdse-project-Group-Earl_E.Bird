"""The API must prepare images exactly like the training code.

These tests call the API functions directly, without FastAPI's TestClient,
so they only need the packages of the serving code itself.
"""
import base64
import io

import numpy as np
import pytest
import torch
from PIL import Image

from vial_classifier import api
from vial_classifier.export import VialPredictor
from vial_classifier.features.transforms import define_transforms
from vial_classifier.models.cnn import SimpleCNN

# The fields of model_metadata.json that the API reads
METADATA = {"image_size": [64, 64], "threshold": 0.5, "class_names": ["clean", "defective"]}


def make_image(seed=0):
    """A small RGB image with random pixels (not uniform), always the same for one seed."""
    pixels = np.random.default_rng(seed).integers(0, 256, size=(24, 32, 3), dtype=np.uint8)
    return Image.fromarray(pixels)


def make_jpeg(seed=0):
    buffer = io.BytesIO()
    make_image(seed).save(buffer, format="JPEG")
    return buffer.getvalue()


def training_val_transform():
    """The validation transform of the training, with the same parameters."""
    _, val_transform = define_transforms(
        tuple(METADATA["image_size"]), api.settings.transform_mean, api.settings.transform_std
    )
    return val_transform


def test_api_transform_matches_training():
    image = make_image()

    api_tensor = api._build_transform(METADATA)(image)
    training_tensor = training_val_transform()(image)

    assert api_tensor.shape == training_tensor.shape == (3, 64, 64)
    assert torch.allclose(api_tensor, training_tensor)


def test_api_and_model_pkl_give_the_same_probability(monkeypatch):
    torch.manual_seed(0)
    model = SimpleCNN()  # untrained, but its weights are fixed by the seed
    model.eval()
    monkeypatch.setattr(api, "_load_model", lambda: (model, METADATA))
    jpeg = make_jpeg()

    result = api._predict(jpeg)
    # The API returns the confidence of the predicted class: turn it back into P(defective)
    if result["prediction"] == 1:
        api_probability = result["confidence"]
    else:
        api_probability = 1 - result["confidence"]

    # VialPredictor is what model.pkl contains. predict() returns only labels,
    # so the probability is computed with the predictor's own model and transform.
    predictor = VialPredictor(model, METADATA["threshold"], training_val_transform())
    with Image.open(io.BytesIO(jpeg)) as image:
        batch = predictor.transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        predictor_probability = torch.sigmoid(predictor.model(batch)).item()
    instance = base64.b64encode(jpeg).decode()
    predictor_label = predictor.predict(None, {"instances": [instance]})["predictions"][0]

    assert api_probability == pytest.approx(predictor_probability, abs=1e-6)
    assert result["prediction"] == predictor_label
