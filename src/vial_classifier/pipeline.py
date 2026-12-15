import json
import os

import mlflow
import torch

from vial_classifier.artifacts import ARTIFACT_METADATA_FILE
from vial_classifier.config import CLASS_NAMES
from vial_classifier.data.dataset import create_dataloaders, load_image_dataset, split_dataset
from vial_classifier.drift.baseline import compute_baseline_statistics, log_baseline_to_mlflow
from vial_classifier.export import export_model_pkl
from vial_classifier.features.transforms import define_transforms
from vial_classifier.models.cnn import SimpleCNN, get_device
from vial_classifier.tracking import register_pytorch_model, setup_mlflow_tracking
from vial_classifier.training.evaluate import evaluate_cnn_model
from vial_classifier.training.threshold import tune_threshold
from vial_classifier.training.train import train_cnn_model


def run_training(config):
    """Run the whole training job: data, training, threshold, evaluation, drift baseline.

    This is the only function that reads Config: every module below receives
    plain values as parameters. The ML logic comes from the training notebook
    (notebooks/01_training.ipynb); the comments name the cell each step comes from.
    """
    # Show the value really used, so the CI log can be checked with grep
    print(f"DataLoader num_workers={config.num_workers}")

    # The other folders are created where they are needed: the MLflow ones by
    # setup_mlflow_tracking and by MLflow itself, the image folder by `acquire`.
    os.makedirs(config.artifact_dir, exist_ok=True)

    # MLflow setup (nb01 c8)
    setup_mlflow_tracking(
        config.mlflow_state_dir,
        config.mlflow_tracking_uri,
        config.mlflow_artifact_location,
        config.experiment_name,
    )
    print("MLflow tracking URI:", mlflow.get_tracking_uri())

    # Load the (image_path, label) pairs (nb01 c13)
    samples = load_image_dataset(config.image_data_dir, config.metadata_path)

    # Class names artifact (nb01 c19)
    class_names = {0: CLASS_NAMES[0], 1: CLASS_NAMES[1]}
    with open(config.class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Class names saved to {config.class_names_path}")

    # Transforms, split and DataLoaders (nb01 c21, c24)
    train_transforms, val_transforms = define_transforms(
        config.image_size, config.transform_mean, config.transform_std
    )
    train_samples, val_samples, test_samples = split_dataset(
        samples, random_seed=config.random_state
    )
    train_loader, val_loader, test_loader = create_dataloaders(
        train_samples,
        val_samples,
        test_samples,
        train_transforms,
        val_transforms,
        config.batch_size,
        num_workers=config.num_workers,
    )

    device = get_device()

    # The context manager closes the MLflow run and marks it FAILED if a step raises.
    with mlflow.start_run(run_name="training"):
        height, width = config.image_size
        mlflow.log_param("model_architecture", "SimpleCNN")
        mlflow.log_param("batch_size", config.batch_size)
        mlflow.log_param("num_epochs", config.num_epochs)
        mlflow.log_param("learning_rate", config.learning_rate)
        mlflow.log_param("initial_threshold", config.initial_threshold)
        mlflow.log_param("num_classes", config.num_classes)
        mlflow.log_param("image_size", f"{width}x{height}")
        mlflow.log_param("random_seed", config.random_state)

        cnn_model, _ = train_cnn_model(
            train_loader,
            val_loader,
            device,
            num_epochs=config.num_epochs,
            learning_rate=config.learning_rate,
            random_seed=config.random_state,
            threshold=config.initial_threshold,
            early_stop_patience=config.early_stop_patience,
            scheduler_patience=config.scheduler_patience,
        )

        total_params = sum(p.numel() for p in cnn_model.parameters())
        trainable_params = sum(
            p.numel() for p in cnn_model.parameters() if p.requires_grad
        )
        mlflow.log_param("total_parameters", total_params)
        mlflow.log_param("trainable_parameters", trainable_params)

        optimal_threshold = tune_threshold(
            cnn_model,
            val_loader,
            device,
            initial_threshold=config.initial_threshold,
        )

        # Keep the tuned threshold unconverted for evaluation and baseline calculations.
        test_results = evaluate_cnn_model(
            cnn_model, test_loader, device, threshold=optimal_threshold
        )

        baseline_stats = compute_baseline_statistics(
            cnn_model, val_loader, device, threshold=optimal_threshold
        )
        with open(config.drift_baseline_stats_path, "w") as f:
            json.dump(baseline_stats, f, indent=2)
        print(f"Baseline statistics saved to {config.drift_baseline_stats_path}")
        log_baseline_to_mlflow(baseline_stats, config.drift_baseline_stats_path)

        torch.save(
            {
                "model_state_dict": cnn_model.state_dict(),
                "architecture": SimpleCNN.__name__,
                "input_shape": (3, *config.image_size),
                "output_shape": (1,),
                "threshold": float(optimal_threshold),
                "num_classes": config.num_classes,
            },
            config.pytorch_model_path,
        )
        print(f"CNN model saved to {config.pytorch_model_path}")

        with open(config.model_results_path, "w") as results_file:
            json.dump(test_results, results_file, indent=2)
        print(f"Model results saved to {config.model_results_path}")

        artifact_metadata = {
            "model_type": SimpleCNN.__name__,
            "checkpoint": os.path.basename(config.pytorch_model_path),
            "class_names": list(CLASS_NAMES),
            "threshold": float(optimal_threshold),
            "image_size": list(config.image_size),
            "metrics": test_results,
        }
        with open(
            os.path.join(config.artifact_dir, ARTIFACT_METADATA_FILE), "w"
        ) as metadata_file:
            json.dump(artifact_metadata, metadata_file, indent=2, sort_keys=True)

        registry_record = register_pytorch_model(
            cnn_model,
            config.artifact_dir,
            config.model_name,
        )
        mlflow.set_tags(
            {
                "registered_model_name": registry_record["model_name"],
                "registered_model_version": str(
                    registry_record["registered_model_version"]
                ),
                "artifact_dir": config.artifact_dir,
            }
        )
        registry_record_path = os.path.join(
            config.artifact_dir, "registry_record.json"
        )
        with open(registry_record_path, "w") as registry_file:
            json.dump(registry_record, registry_file, indent=2, sort_keys=True)
        mlflow.log_artifact(registry_record_path, "model_artifact")

        # model.pkl for the course's validator action. cnn_model already has the
        # weights of the best epoch: train_cnn_model restores them before returning.
        # Last step, so the files logged to MLflow above stay the same as before.
        export_model_pkl(
            cnn_model,
            float(optimal_threshold),
            val_transforms,
            config.model_pkl_path,
        )

    return {
        "optimal_threshold": optimal_threshold,
        "test_results": test_results,
        "registry_record": registry_record,
        "artifact_paths": {
            "class_names": config.class_names_path,
            "drift_baseline_stats": config.drift_baseline_stats_path,
            "pytorch_model": config.pytorch_model_path,
            "model_results": config.model_results_path,
        },
    }