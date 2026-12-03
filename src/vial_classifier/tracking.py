import os
from pathlib import Path
from typing import Any

import mlflow

from vial_classifier.models.cnn import SimpleCNN


def setup_mlflow_tracking(state_dir, tracking_uri, artifact_location, experiment_name=None):
    """Point MLflow at the local state dir and create the experiment if needed."""
    os.makedirs(state_dir, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)

    if experiment_name is None:
        return

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)

#mlflow model registry


def register_pytorch_model(
    model: SimpleCNN,
    artifact_dir: str | Path,
    model_name: str,
) -> dict[str, Any]:
    #Register the model and attach all deployment artifacts to the active run.
    artifact_dir = Path(artifact_dir)
    mlflow.log_artifacts(str(artifact_dir), artifact_path="model_artifact")
    model_info = mlflow.pytorch.log_model(
        model,
        name="pytorch_model",
        registered_model_name=model_name,
        pip_requirements=["torch", "torchvision"],
        serialization_format="pickle",
    )

    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("register_pytorch_model requires an active MLflow run")

    return {
        "model_name": model_name,
        "model_uri": model_info.model_uri,
        "run_id": active_run.info.run_id,
        "registered_model_version": getattr(model_info, "registered_model_version", None),
    }
