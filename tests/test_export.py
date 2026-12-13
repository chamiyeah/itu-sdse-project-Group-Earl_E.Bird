import base64
import io
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from vial_classifier.config import Config
from vial_classifier.data.dataset import GlassVialDataset
from vial_classifier.export import VialPredictor, export_model_pkl
from vial_classifier.features.transforms import define_transforms
from vial_classifier.models.cnn import SimpleCNN


def make_jpeg(mode="RGB", seed=0):
    """Return the bytes of a small random JPEG image."""
    shape = (24, 32, 3) if mode == "RGB" else (24, 32)
    pixels = np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG")
    return buffer.getvalue()


def make_instance(mode="RGB", seed=0):
    """Return one image the way the validator sends it: JPEG bytes in base64."""
    return base64.b64encode(make_jpeg(mode, seed)).decode()


def make_val_transform(image_size):
    config = Config()
    _, val_transform = define_transforms(image_size, config.transform_mean, config.transform_std)
    return val_transform


def make_tiny_predictor():
    """An untrained model with one small layer, on 8x8 images."""
    model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 1))
    return VialPredictor(model, 0.5, make_val_transform((8, 8)))


class ConstantModel(nn.Module):
    """Return the same logit for every image and remember the last batch."""

    def __init__(self, logit):
        super().__init__()
        self.logit = logit
        self.last_batch = None

    def forward(self, x):
        self.last_batch = x
        return torch.full((x.shape[0], 1), self.logit)


def test_predict_returns_a_python_int():
    result = make_tiny_predictor().predict(None, {"instances": [make_instance()]})

    assert list(result) == ["predictions"]
    assert len(result["predictions"]) == 1
    assert type(result["predictions"][0]) is int
    assert result["predictions"][0] in (0, 1)


def test_predict_returns_one_prediction_per_instance():
    instances = [make_instance(seed=seed) for seed in range(5)]

    result = make_tiny_predictor().predict(None, {"instances": instances})

    assert len(result["predictions"]) == 5


# A logit of 0 is a probability of exactly 0.5: equal to the threshold counts as defective
@pytest.mark.parametrize("logit, expected", [(2.0, 1), (0.0, 1), (-2.0, 0)])
def test_threshold_decides_the_prediction(logit, expected):
    predictor = VialPredictor(ConstantModel(logit), 0.5, make_val_transform((8, 8)))

    result = predictor.predict(None, {"instances": [make_instance(), make_instance()]})

    assert result == {"predictions": [expected, expected]}


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_images_are_prepared_like_in_the_dataset(tmp_path, mode):
    image_path = tmp_path / "vial.jpg"
    image_path.write_bytes(make_jpeg(mode))
    transform = make_val_transform((8, 8))
    expected_image, _ = GlassVialDataset([image_path], [0], transform)[0]
    model = ConstantModel(0.0)

    VialPredictor(model, 0.5, transform).predict(None, {"instances": [make_instance(mode)]})

    assert torch.equal(model.last_batch[0], expected_image)


def test_export_writes_only_model_pkl(tmp_path):
    output_path = tmp_path / "artifacts" / "model" / "model.pkl"

    export_model_pkl(SimpleCNN(), 0.5, make_val_transform((64, 64)), output_path)

    assert output_path.is_file()
    assert list(output_path.parent.iterdir()) == [output_path]


# Runs in another Python process. None in sys.modules makes every import of our
# package fail, like in the validator, where the package is not installed.
LOAD_WITHOUT_PACKAGE = """
import sys
sys.modules["vial_classifier"] = None

import cloudpickle

with open(sys.argv[1], "rb") as f:
    predictor = cloudpickle.load(f)
print(predictor.predict(None, {"instances": [sys.argv[2]]}))
"""


def test_pickle_works_in_a_process_without_our_package(tmp_path):
    output_path = tmp_path / "model" / "model.pkl"
    model = SimpleCNN()
    transform = make_val_transform((64, 64))
    instance = make_instance()
    expected = VialPredictor(model, 0.5, transform).predict(None, {"instances": [instance]})
    export_model_pkl(model, 0.5, transform, output_path)

    process = subprocess.run(
        [sys.executable, "-c", LOAD_WITHOUT_PACKAGE, str(output_path), instance],
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == str(expected)
