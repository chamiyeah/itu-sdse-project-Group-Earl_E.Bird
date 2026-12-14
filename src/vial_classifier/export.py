"""Export the trained model as one self-contained model.pkl file.

The course's validator action loads model.pkl in an environment where this
package is not installed, so the pickle must carry our code inside it.
"""
import base64
from io import BytesIO
from pathlib import Path

import cloudpickle
import torch
from PIL import Image

import vial_classifier


class VialPredictor:
    """Model, threshold and image transform behind the predict() the validator calls."""

    def __init__(self, model, threshold, transform):
        self.model = model
        self.threshold = threshold
        self.transform = transform

    def predict(self, context, model_input):
        """Classify base64-encoded JPEG images: 0 = clean, 1 = defective.

        context is not used: it is there because the validator passes it (as None).
        """
        images = []
        for instance in model_input["instances"]:
            image_bytes = base64.b64decode(instance)
            with Image.open(BytesIO(image_bytes)) as img:
                # Same RGB conversion as GlassVialDataset
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                images.append(self.transform(img))
        batch = torch.stack(images)

        self.model.eval()
        with torch.inference_mode():
            logits = self.model(batch)
            probs = torch.sigmoid(logits)

        # Same rule as evaluate_cnn_model: defective when probability >= threshold.
        # tolist() gives plain Python floats, so the results are plain ints.
        predictions = []
        for prob in probs.view(-1).tolist():
            predictions.append(1 if prob >= self.threshold else 0)
        return {"predictions": predictions}


def export_model_pkl(model, threshold, transform, output_path):
    """Write a VialPredictor to output_path. The model is moved to the CPU."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.to("cpu")
    model.eval()
    predictor = VialPredictor(model, threshold, transform)

    # By default a pickle stores only the name of a class and imports it when loaded.
    # "By value" copies the code of our package (VialPredictor, SimpleCNN) into the file.
    cloudpickle.register_pickle_by_value(vial_classifier)
    try:
        with open(output_path, "wb") as f:
            cloudpickle.dump(predictor, f)
    finally:
        # The registration is global: undo it so other pickles (MLflow) are not affected
        cloudpickle.unregister_pickle_by_value(vial_classifier)
    print(f"Self-contained model saved to {output_path}")
