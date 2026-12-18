# Vial Classifier — ITU BDS MLOps '26 (Group Earl E. Bird)

[![Dagger training pipeline](https://github.com/chamiyeah/itu-sdse-project-Group-Earl_E.Bird/actions/workflows/dagger.yml/badge.svg)](https://github.com/chamiyeah/itu-sdse-project-Group-Earl_E.Bird/actions/workflows/dagger.yml)

An end-to-end MLOps pipeline for classifying pharmaceutical glass-vial images. The package trains a small CNN that sorts
pharmaceutical glass-vial images into **clean** or **defective**, and serves it
as a FastAPI service with **drift detection over live inference traffic**.

A **Dagger pipeline which was implemented using Go** runs the tests, training, validation and
serving integration checks as separate stages. A **GitHub Actions workflow**
orchestrates the pipeline, checks the model with the course's validator
action, publishes the serving image to GHCR and deploys it to **Azure
Container Apps**. **DVC** versions the data and the model artifacts, using
Azure Blob Storage as the remote.

**Live endpoint:**
[`https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io`](https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io/health)
(`/health`, `/invocations`, `/drift`)

---

## Group members

| Name | GitHub |
|---|---|
| Samuel Joshua Martis | [SamuelJ-hub](https://github.com/SamuelJ-hub) |
| Rudra Kaushik | [RudraKau](https://github.com/RudraKau) |
| Rahat Alam | [githrahat](https://github.com/githrahat) |
| Champaka M W Ganehi Arachchilage | [chamiyeah](https://github.com/chamiyeah) |

---

## Table of contents

1. [Group members](#group-members)
2. [Architecture overview](#architecture-overview)
3. [Repository structure](#repository-structure)
4. [The model](#the-model)
5. [Quick start](#quick-start)
6. [Configuration](#configuration)
7. [Training pipeline (CLI)](#training-pipeline-cli)
8. [Model artifacts](#model-artifacts)
9. [Serving API](#serving-api)
10. [Drift detection](#drift-detection)
11. [Dagger pipeline (Go)](#dagger-pipeline-go)
12. [GitHub Actions workflow](#github-actions-workflow)
13. [Data and artifact versioning (DVC)](#data-and-artifact-versioning-dvc)
14. [Docker and deployment](#docker-and-deployment)
15. [Testing](#testing)
16. [Cookiecutter template](#cookiecutter-template)
17. [Known limitations](#known-limitations)
18. [Project requirements for reference](#project-requirements-for-reference)

---

## Architecture overview

![Project architecture](./docs/project-architecture.jpg)

```
 ┌──────────────────── GitHub Actions (.github/workflows/dagger.yml) ────────────────────┐
 │                                                                                        │
 │  Job train-and-validate  (every PR, push to main, v* tag)                              │
 │    go test ./...                    Go unit tests of the pipeline helpers              │
 │    Dagger pipeline (go run .)                                                          │
 │      buildEnv         pip install CPU torch + project                                  │
 │      runTests         vial-pipeline test                                               │
 │      fetchData        metadata CSVs + vial-pipeline acquire   (object store → data/)   │
 │      train            vial-pipeline train                     (MLflow, artifacts/)     │
 │      validate         vial-pipeline validate                                           │
 │      serveCheck       API as a Dagger service: /health → /invocations → /drift         │
 │      exportArtifacts  artifacts/ → host                                                │
 │    upload-artifact (model-artifact, model) → course model validator                    │
 │                                                                                        │
 │  Job publish-image   (push to main or v* tag)   build & push image to ghcr.io          │
 │  Job deploy-azure    (push to main)             az containerapp update                 │
 └────────────────────────────────────────────────────────────────────────────────────────┘
                                          │
                                          ▼
                     Azure Container Apps: earl-e-bird-api
                     (FastAPI: /health, /invocations, /drift)
```

![Training and deployment flow](./docs/training-deploy.png)

---

## Repository structure

```
.
├── .github/workflows/
│   └── dagger.yml              # CI/CD: Go tests, Dagger pipeline, course validator, GHCR publish, Azure deploy
├── dagger/                     # Dagger pipeline in Go
│   ├── main.go                 # Pipeline stages (buildEnv … exportArtifacts) and their order
│   ├── helpers.go              # Pure helpers: URLs, download script, serving-response checks
│   ├── helpers_test.go         # Table-driven Go unit tests for the helpers
│   └── go.mod / go.sum         # Go 1.24, pins dagger.io/dagger v0.19.3
├── src/vial_classifier/        # The Python package (src layout)
│   ├── config.py               # Frozen Config dataclass + VIAL_* env overrides
│   ├── cli.py                  # `vial-pipeline` entry point: acquire | test | train | validate
│   ├── pipeline.py             # run_training(): orchestrates the full training job
│   ├── seed.py                 # Global NumPy / PyTorch seeding
│   ├── data/
│   │   ├── acquire.py          # Anonymous boto3 download from the public object store
│   │   └── dataset.py          # Metadata loading, per-class 70/15/15 split, Dataset, DataLoaders
│   ├── features/transforms.py  # Train (augmenting) and validation torchvision transforms
│   ├── models/cnn.py           # SimpleCNN architecture + device selection
│   ├── training/
│   │   ├── train.py            # Training loop (BCEWithLogits + pos_weight, Adam, LR scheduler, early stop)
│   │   ├── threshold.py        # Decision-threshold tuning on the validation set (macro-F1)
│   │   └── evaluate.py         # Test-set metrics, logged to MLflow
│   ├── drift/
│   │   ├── baseline.py         # Baseline statistics computed at training time
│   │   └── detection.py        # Inference logging + KS-test drift detection at serving time
│   ├── tracking.py             # MLflow setup and model registration
│   ├── artifacts.py            # Save / load / validate the model artifact
│   ├── export.py               # Self-contained cloudpickle model.pkl for the course validator
│   └── api.py                  # FastAPI app: /health, /invocations, /drift
├── tests/                      # pytest suite (19 modules, synthetic data, no network)
├── docker/Dockerfile.model-serve   # CPU-only serving image
├── infra/
│   ├── azure/app.yaml          # Azure Container Apps spec (reference, applied only by hand)
│   └── digitalocean/app.yaml   # Course's original DigitalOcean spec (template, not used)
├── data/
│   ├── images/metadata.csv.dvc # Training metadata (DVC import-url, frozen)
│   ├── images/raw.dvc          # 730 training images (DVC)
│   └── test/metadata.csv.dvc   # Test metadata (DVC import-url, frozen)
├── artifacts.dvc               # Versioned, validated model artifacts (DVC → Azure Blob)
├── notebooks/requirements.txt  # Dependencies of the original notebooks (the notebooks are in Git history, see below)
├── cookiecutter-template/      # Reusable project template for new projects in this layout
├── docs/                       # Diagrams and dataset description
├── az_setup.md                 # Step-by-step Azure Container Apps deployment guide
└── pyproject.toml              # Package metadata, dependencies, pytest config
```

Within the training modules, only `pipeline.py` reads `Config`. Every module
below it takes plain values as arguments, so each one can be unit-tested on its
own. The CLI (`cli.py`) and the API (`api.py`) build their own
settings with `get_settings()`.

The two original notebooks, `notebooks/01_training.ipynb` and
`notebooks/02_deployment.ipynb`, were removed once their code had been moved
into the package. They are still in the Git history, for example:

```bash
git show 20b5474:notebooks/01_training.ipynb > 01_training.ipynb
```

Cell numbers in this README count from 0, in the order the cells appear in
those files.

---

## The model

| Item | Value |
|---|---|
| Task | Binary image classification: `0 = clean`, `1 = defective` |
| Input | RGB images resized from 1600×768 to **64×64**, normalized with ImageNet mean/std |
| Architecture | `SimpleCNN`: Conv(3→32) → ReLU → MaxPool → Conv(32→64) → ReLU → MaxPool → FC(16384→128) → ReLU → Dropout(0.3) → FC(128→1) |
| Output | One logit. Callers apply `sigmoid` to get a probability. |
| Loss | `BCEWithLogitsLoss` with `pos_weight` computed from the class imbalance |
| Optimizer | Adam, `lr = 3e-4`, `ReduceLROnPlateau` on validation macro-F1 (factor 0.5, patience 3) |
| Training | Up to 5 epochs, batch size 32, early stopping (patience 2), best-epoch weights restored |
| Augmentation (train only) | Horizontal flip, ±10° rotation, colour jitter (0.2) |
| Data split | 70 / 15 / 15 (train / val / test), split per class so both sets keep the class balance, seed 42 |
| Threshold | Grid-searched from 0.025 to 0.975 in 0.025 steps on the validation set, chosen by macro-F1 |
| Metrics | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix (logged to MLflow) |

CI trains with `VIAL_NUM_WORKERS=2`. This setting reproduces the confusion matrix `[[24, 0], [13, 75]]`. With 0 workers, the CI model
collapsed to a constant prediction, because the number of DataLoader workers
changes the random stream that augmentation uses. See `create_dataloaders` in
`src/vial_classifier/data/dataset.py`.

---

## Quick start

### Prerequisites

| Tool | Version | Needed for |
|---|---|---|
| Python | ≥ 3.13 (`.python-version`) | Package, tests, local training |
| Go | 1.24 (`dagger/go.mod`) | Dagger pipeline and Go tests |
| Docker | any recent, running | Dagger engine (started by the Go SDK), serving image |
| DVC (+ `dvc-azure`) | optional | Pulling versioned data and artifacts (needs Azure credentials) |

`go run .` starts the Dagger engine itself through the Go SDK, so a separate
Dagger CLI install is not needed locally.

### Installation

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

If you only need a CPU install and want to skip the CUDA wheels, install
PyTorch first:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1+cpu torchvision==0.24.1
```

Then install the package with its development and serving extras:

```bash
pip install -e ".[dev,serve]"
```

### Run everything the way CI does (recommended)

```bash
cd dagger && go run .
```

This runs every stage of the pipeline and exports the validated model
artifacts to `./artifacts/`.

### Or run the steps by hand

`acquire` reads the metadata CSVs, so download them first. The object store is
public:

```bash
mkdir -p data/images data/test
```

```bash
curl -o data/images/metadata.csv https://itudsip.hel1.your-objectstorage.com/data/images/metadata.csv
```

```bash
curl -o data/test/metadata.csv https://itudsip.hel1.your-objectstorage.com/data/test/metadata.csv
```

Then:

```bash
vial-pipeline test        # run the pytest suite
```

```bash
vial-pipeline acquire     # download the images listed in the metadata CSVs
```

```bash
vial-pipeline train       # train, tune threshold, evaluate, write artifacts/
```

```bash
vial-pipeline validate    # load the artifact and run a forward pass
```

```bash
uvicorn vial_classifier.api:app --host 0.0.0.0 --port 5001
```

---

## Configuration

All settings live in the frozen dataclass `vial_classifier.config.Config`.
`get_settings()` builds it and applies any `VIAL_*` environment variable
overrides:

| Environment variable | Config field | Default |
|---|---|---|
| `VIAL_NUM_EPOCHS` | `num_epochs` | `5` |
| `VIAL_BATCH_SIZE` | `batch_size` | `32` |
| `VIAL_LEARNING_RATE` | `learning_rate` | `0.0003` |
| `VIAL_RANDOM_STATE` | `random_state` | `42` |
| `VIAL_NUM_WORKERS` | `num_workers` (must be ≥ 0) | `0` (CI uses `2`) |
| `VIAL_ARTIFACT_DIR` | `artifact_dir` | `artifacts` |
| `VIAL_MLFLOW_STATE_DIR` | `mlflow_state_dir` | `mlflow-state` |
| `VIAL_EXPERIMENT_NAME` | `experiment_name` | `vial_image_classification` |
| `VIAL_MODEL_NAME` | `model_name` | `cnn_model` |

Other fixed settings include the image size `(64, 64)`, the normalization
mean/std, the data paths and the object store
(`https://itudsip.hel1.your-objectstorage.com`, bucket `data`). Artifact paths
are properties built from `artifact_dir`, so they follow it when it changes.
MLflow tracks to `sqlite:///mlflow-state/mlflow.db`.

> 
> The object-store endpoint and bucket also appear as constants in
> `dagger/main.go` (Go cannot import them from Python). The Go pipeline
> downloads the metadata CSVs from them and `vial-pipeline acquire` downloads
> the images, so if the data moves, it needs to be changed in both places.
>

---

## Training pipeline (CLI)

`pyproject.toml` installs a `vial-pipeline` console script
(`vial_classifier.cli:main`):

| Command | What it does |
|---|---|
| `vial-pipeline acquire` | Downloads the training images to `data/images/raw/` and the test images to `data/test/` with an anonymous boto3 S3 client, following the metadata CSVs |
| `vial-pipeline test` | Runs `pytest -q` and returns its exit code |
| `vial-pipeline train` | Runs `run_training(get_settings())` (see below) |
| `vial-pipeline train --mode smoke` | Generates 60 synthetic JPEGs locally and trains for 1 epoch. Needs no network. |
| `vial-pipeline validate` | Loads the artifact, checks the image size is 64×64, runs a forward pass and checks the output shape is `(1, 1)` |

`run_training()` does the following, **in order**:

1. Sets up MLflow tracking (SQLite backend, local artifact store).
2. Loads `(image_path, label)` pairs and writes `class_names.json`.
3. Builds the transforms, the train/val/test split and the DataLoaders.
4. In one MLflow run: logs the hyperparameters, trains, and tunes the threshold
   on the validation set.
5. Evaluates on the test set with the tuned threshold.
6. Computes the **drift baseline** on the validation set (image channel stats,
   class and prediction distributions, sigmoid confidence stats, `fc1`
   embedding mean/std), then writes it to JSON and logs it to MLflow.
7. Saves the checkpoint, metrics, `model_metadata.json` and the MLflow
   registry record.
8. Exports a self-contained `model/model.pkl` for the course validator.

---

## Model artifacts

Everything is written to `artifacts/`, which DVC tracks in `artifacts.dvc`:

| File | Content |
|---|---|
| `vial_cnn_model.pth` | `state_dict` plus architecture, input/output shape, threshold, `num_classes` |
| `model_metadata.json` | Model type, checkpoint name, class names, threshold, image size, test metrics. **The serving API reads this file.** |
| `class_names.json` | `{"0": "clean", "1": "defective"}` |
| `model_results.json` | Test-set metrics |
| `drift_baseline_stats.json` | Baseline statistics used by `/drift` |
| `registry_record.json` | MLflow registered model name and version |
| `model/model.pkl` | `cloudpickle`d `VialPredictor` (model, threshold, validation transform), with the package code embedded by value, so it loads without `vial_classifier` installed |
| `inference_log.json` | *Runtime only*: written by the API. Ignored by DVC through `.dvcignore`. |

`model.pkl` exposes `predict(context, {"instances": [<base64 JPEG>, ...]})` →
`{"predictions": [0|1, ...]}`. That is the interface that
[`lasselundstenjensen/itu-sdse-project-model-validator`](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator)
expects.

---

## Serving API

`src/vial_classifier/api.py` is a FastAPI app. On startup, a lifespan hook
runs `validate_model_artifact()` and caches the model, so a broken artifact
stops the container from starting. It does not fail on the first request.

Preprocessing is the same **validation transform** used in training (resize →
tensor → normalize). The threshold comes from `model_metadata.json`, so API and
training predictions match. `tests/test_serving_consistency.py` checks this.

| Method | Path | Request | Response |
|---|---|---|---|
| `GET` | `/health` | — | `{"status": "ok"}` |
| `POST` | `/invocations` | Raw image bytes in the request body | `{"prediction": 0\|1, "class_name": "clean"\|"defective", "confidence": float}` |
| `GET` | `/drift?days=7` | `days` ≥ 1 (default 7) | Drift report (see below). `422` if `days < 1`, `503` if the baseline file is missing. |

`confidence` is the probability of the *predicted* class: `p` if defective,
`1 − p` if clean. An image that cannot be decoded returns `400` and is not
logged.

Against a local server (replace the base URL with the live endpoint above to
call the deployed service):

```bash
curl http://localhost:5001/health
```

```bash
curl -X POST http://localhost:5001/invocations -H "Content-Type: application/octet-stream" --data-binary @data/test/<image>.jpg
```

```bash
curl "http://localhost:5001/drift?days=7"
```

---

## Drift detection

Drift detection was ported from cell 19 of `notebooks/02_deployment.ipynb`
into `src/vial_classifier/drift/detection.py`. It replaces the earlier
**baseline-only** `/drift`, which returned the training statistics and never
looked at production traffic. `/drift` now runs statistical tests on the
requests that the service actually received.

### 1. Logging inference requests

Every successful `/invocations` call appends one entry to
`artifacts/inference_log.json`:

```json
{"timestamp": "2026-12-16T10:15:00+00:00", "prediction": 1, "confidence": 0.8731}
```

- The logged `confidence` is the **raw sigmoid output** `p`, not the
  confidence returned to the client. The baseline `confidence_statistics` are
  computed on `p`, so the comparison has to use the same quantity.
- Invalid images are not logged.
- `append_inference_log` catches every exception, so a failed log write never
  breaks a prediction. A corrupt or non-list log file is read as empty and
  replaced on the next write.

### 2. Statistical tests

`detect_drift(logs, days, baseline_stats, threshold=0.05, rng=None, now=None)`:

1. **Time window**: keeps entries with `timestamp >= now − days`. Entries with
   an unparsable timestamp are kept, and entries without one are dropped.
2. **Confidence drift** (`check_confidence_drift`): the baseline stores only
   the confidence mean and std, so it draws `n` samples from
   `N(baseline_mean, baseline_std)` and runs `scipy.stats.ks_2samp` against
   the logged confidences. It reports drift if **KS p-value < 0.05** *or*
   **|current mean − baseline mean| > 0.1**. It needs at least 2 samples.
3. **Class-distribution drift** (`check_class_distribution_drift`): draws
   `baseline_total` labels with the proportions in the baseline
   `prediction_distribution`, the classes the model **predicted** on the
   validation set, then runs a KS test against the logged predictions. It
   reports drift if **p-value < 0.05**. The notebook compared against the true
   labels instead. Comparing predictions with predictions keeps the model's
   own validation errors from showing up as drift.
4. **Overall**: `overall_drift_detected = confidence_drift OR class_distribution_drift`.

If a test has too few samples, or the baseline section it needs is missing, it
returns a neutral result (`ks_pvalue = 1.0`, `drift_detected = false`) and does
not raise.

When `rng` is not given, both tests draw their baseline samples from a
generator with a **fixed seed**, so the same logs always give the same result.
`now` defaults to the current UTC time. Tests inject both.

### 3. `/drift` responses

With logged requests in the window:

```json
{
  "status": "drift_assessed",
  "overall_drift_detected": false,
  "num_samples": 42,
  "confidence_drift": {
    "ks_statistic": 0.14, "ks_pvalue": 0.71, "mean_diff": 0.03,
    "current_mean": 0.64, "baseline_mean": 0.61,
    "drift_detected": false, "threshold_ks": 0.05, "threshold_mean": 0.1
  },
  "class_distribution_drift": {
    "ks_statistic": 0.08, "ks_pvalue": 0.93, "drift_detected": false, "threshold_ks": 0.05
  },
  "confidence_stats": {"mean": 0.64, "std": 0.21, "min": 0.08, "max": 0.99},
  "class_distribution": {"class_0_count": 12, "class_1_count": 30, "total": 42},
  "baseline": { "image_statistics": { ... }, "class_distribution": { ... }, ... }
}
```

With no requests in the window, `/drift` still answers `200`, because drift
cannot be assessed yet:

```json
{
  "status": "baseline_only",
  "overall_drift_detected": false,
  "num_samples": 0,
  "baseline": { ... },
  "reason": "No inference requests logged in the last 7 days; drift cannot yet be assessed"
}
```

If `drift_baseline_stats.json` is missing, the response is
`503 Drift baseline is unavailable`.

> **Note:** the log is a file inside the container, so it starts empty after
> every restart or redeploy. `/drift` only covers traffic since the last
> start.

---

## Dagger pipeline (Go)

`dagger/main.go` defines the pipeline in code. Locally and in CI it runs with
`cd dagger && go run .` and needs only Go and a running Docker.

The pipeline is split into **stage functions**. Each stage takes the container
from the stage before and returns a new one, and `pipeline()` only runs them in
order. Each stage ends with `Sync`, so a failure names its stage (for example
`train: …` or `serve check: …`). Dagger caches finished steps, so syncing after
each stage does not run anything twice.

| Stage | What it does |
|---|---|
| `buildEnv` | Starts from `pythonImage` (`mirror.gcr.io/library/python:3.13-slim`, a mirror of Docker Hub's image that avoids its rate limit), mounts the project at `/project`, installs CPU-only `torch==2.9.1+cpu` / `torchvision==0.24.1` with `--no-deps`, then `pip install -e ".[dev,serve]"`. Pinning CPU wheels avoids the CUDA downloads and cut the pipeline from about **22m 34s to about 4m 29s**. |
| `runTests` | `vial-pipeline test`. The tests use synthetic data only, so they run **before** any download and a failure stops the pipeline early. |
| `fetchData` | Downloads `images/metadata.csv` and `test/metadata.csv` from the object store (with a script generated in Go), then runs `vial-pipeline acquire`. |
| `train` | Sets `VIAL_NUM_WORKERS=2` (after the tests, so the unit tests keep the default) and runs `vial-pipeline train`. |
| `validate` | `vial-pipeline validate`. |
| `serveCheck` | Turns the trained container, with a `uvicorn` entrypoint, into a Dagger **service** reachable as `model:5001`. This reuses the training environment, so PyTorch is not installed a second time. A client container calls, **in this order**, `/health` → `/invocations` with the first test image → `/drift`, and Go checks the answers (see below). |
| `exportArtifacts` | Exports `/project/artifacts` to `../artifacts` on the host, where the workflow uploads it. |

`checkServingResponse` in Go checks the following:

- `/health` is exactly `{"status": "ok"}`.
- `/drift` has `status == "drift_assessed"` and `num_samples == 1`: exactly
  the request just sent. More than one would mean something else, such as a
  unit test, wrote into the log that ends up in the serving image.
  `overall_drift_detected` and `baseline.image_statistics` must be present.
- `/invocations` has `prediction ∈ {0, 1}`, `class_name ∈ {clean, defective}`,
  and `0 ≤ confidence ≤ 1`.

`helpers.go` holds only pure functions (`objectURL`, `downloadScript`,
`serviceURL`, `checkServingResponse`), so `helpers_test.go` can test them
table-driven without a Dagger engine:

```bash
cd dagger && go test -v -cover ./...
```

---

## GitHub Actions workflow

`.github/workflows/dagger.yml` is the only workflow. It triggers on every pull
request, on pushes to `main`, and on tags matching `v*`.

### Job `train-and-validate`

Runs on `ubuntu-24.04` with a 60-minute timeout. The runner is pinned because
the Dagger engine failed to start on `ubuntu-latest`.

1. Checkout, then set up Go.
2. `go test -v -cover ./...` (Dagger helper unit tests).
3. Set up Dagger 0.19.3, then `go run .` (the full pipeline above).
4. On failure: dumps `docker ps`, the Dagger engine logs and `docker info`.
5. Uploads `artifacts/` as **`model-artifact`**.
6. Uploads `artifacts/model/model.pkl` as **`model`**.
7. Runs `lasselundstenjensen/itu-sdse-project-model-validator@v2` on the
   `model` artifact.

### Job `publish-image`

Push events only, after `train-and-validate`. Downloads `model-artifact`,
builds `docker/Dockerfile.model-serve` with Buildx and pushes it to GHCR:

| Event | Tags on `ghcr.io/chamiyeah/earl.e-bird-vial-classifier` |
|---|---|
| Push to `main` | `sha-<short-commit>` |
| Push of tag `v1.2.3` | `sha-<short-commit>`, `v1.2.3`, `latest` |
| Pull request | *(nothing is published)* |

Image names must be lowercase.

### Job `deploy-azure`

Runs only on pushes to `main` (not on pull requests and not on `v*` tags),
after `publish-image` has succeeded. It is the only job with the
`id-token: write` permission, which lets GitHub issue an OIDC token.

1. Logs in to Azure with **OIDC** (`azure/login@v2`), using the repository
   variables `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID`.
   No Azure password or secret is stored in GitHub.
2. Sets `IMAGE_TAG=sha-<first 7 characters of the commit>`, the same tag that
   `publish-image` gave the image.
3. Installs the Azure CLI `containerapp` extension, then runs
   `az containerapp update --image` on the Container App `earl-e-bird-api` in
   the resource group `earl-e-bird-rg`, with the image
   `ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-<short-commit>` that
   `publish-image` just pushed.

The job changes only the image. CPU, memory, probes and replicas stay as they
are configured on the Container App, and `infra/azure/app.yaml` is not read
by the workflow. Every deployment starts a new container, so the inference log
behind `/drift` starts empty again (see [Known limitations](#known-limitations)).

The Azure identity needs a federated credential (issuer
`https://token.actions.githubusercontent.com`, audience
`api://AzureADTokenExchange`) whose subject matches the token GitHub sends for
`refs/heads/main`, and permission to update the Container App in
`earl-e-bird-rg`. The manual commands and the Azure resources are described in
[`az_setup.md`](./az_setup.md).

---

## Data and artifact versioning (DVC)

| DVC file | Tracks |
|---|---|
| `data/images/metadata.csv.dvc` | Training metadata, `import-url` from the object store, **frozen** |
| `data/test/metadata.csv.dvc` | Test metadata, `import-url` from the object store, **frozen** |
| `data/images/raw.dvc` | 730 training images (~59 MB) |
| `artifacts.dvc` | The 7 validated model artifact files (~17 MB) |

The remote is Azure Blob Storage (`.dvc/config`):

```
['remote "azurestorage"']
    url = azure://dvc-artifacts
    account_name = earlebirddvcstore26
```

```bash
pip install "dvc[azure]"
```

```bash
dvc pull
```

Pulling needs Azure credentials for the storage account (for example
`az login`, or `AZURE_STORAGE_CONNECTION_STRING`). Without them, download the
public data as shown in [Quick start](#or-run-the-steps-by-hand), or run the
Dagger pipeline. Updating the versioned model after a CI run works like this:

```bash
dvc add artifacts && git add artifacts.dvc && dvc push
```

`artifacts/inference_log.json` is listed in `.dvcignore`, so running the API
locally does not change the artifact hash. `artifacts/` and `mlflow-state/`
are git-ignored.

---

## Docker and deployment

### Serving image

`docker/Dockerfile.model-serve` is based on `python:3.13-slim`. It installs
CPU-only PyTorch, then installs the package with `--no-deps` and only the
serving dependencies (`fastapi`, `uvicorn[standard]`, `numpy`, `pillow`,
`scipy`). It copies `artifacts/` into the image, sets
`VIAL_ARTIFACT_DIR=/app/artifacts` and runs uvicorn on port **5001**.

Because the package is installed with `--no-deps`, every runtime import must
be listed explicitly. That is why `scipy` (needed by the drift KS tests) was
added to the Dockerfile as well as to `pyproject.toml`.

```bash
docker build -f docker/Dockerfile.model-serve -t vial-classifier:local .
```

```bash
docker run --rm -p 5001:5001 vial-classifier:local
```

`artifacts/` must contain a trained model first (from `go run .`,
`vial-pipeline train` or `dvc pull`).

### Hosting on Azure Container Apps

The service runs on **Azure Container Apps**:

| Item | Value |
|---|---|
| Container App | `earl-e-bird-api` |
| Resource group / environment | `earl-e-bird-rg` / `earl-e-bird-env` |
| Region | Norway East |
| Image | `ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-<short-commit>` |
| Ingress | External, HTTPS only, target port 5001 (all paths go to the container) |
| Probes | Startup and liveness probes on `/health` |
| Size and scale | 0.5 vCPU / 1 GiB, exactly 1 replica |
| URL | `https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io` |

On every push to `main`, the `deploy-azure` job updates the Container App to
the image that was just published (see
[Job `deploy-azure`](#job-deploy-azure)). `infra/azure/app.yaml` documents the
full Container App configuration; the workflow does not apply it.
[`az_setup.md`](./az_setup.md) describes the Azure resources, the manual
update commands and how to call the live API. `infra/azure/app.yaml`
configures no registry credentials, so the GHCR package must stay public for
Azure to pull the image.

To deploy a specific image by hand (for example, to roll back to an earlier
`sha-<short-commit>` tag):

```bash
az containerapp update --name earl-e-bird-api --resource-group earl-e-bird-rg --image ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-<short-commit>
```

**Deprecated (historical):**
`infra/digitalocean/app.yaml` is the DigitalOcean App Platform spec that the
course provided at the start. The course later moved hosting to Azure, so this
spec is kept only for reference, still has its `__OWNER__` / `__TAG__`
placeholders, and is not used. 

---

## Testing

```bash
pytest -q
```

```bash
vial-pipeline test
```

The suite has 180 test functions (191 test cases with parametrization) in 19
modules. It runs on synthetic data (`tests/synthetic_data.py`), and an autouse
fixture in `tests/conftest.py` moves every test into its own temporary folder,
so it needs no network and never touches the real `data/` or `artifacts/`:

| Area | Test modules |
|---|---|
| Config and CLI | `test_config.py`, `test_cli.py`, `test_seed.py` |
| Data | `test_acquire.py`, `test_dataset.py`, `test_transforms.py` |
| Model and training | `test_cnn.py`, `test_train.py`, `test_threshold.py`, `test_evaluate.py`, `test_pipeline.py` |
| Artifacts and tracking | `test_artifacts.py`, `test_export.py`, `test_tracking.py` |
| Drift | `test_baseline.py`, `test_drift_detection.py`, `test_log_isolation.py` |
| Serving | `test_api.py`, `test_serving_consistency.py` |

Drift-specific coverage:

- **`test_drift_detection.py`**: log loading and appending (missing, corrupt,
  non-list, write failure), the time-window filter, KS confidence and class
  tests (no drift, shifted distribution, mean shift alone, flipped
  predictions, too few samples, missing baseline), and that the result is JSON
  serializable. All tests use a seeded `rng` and a fixed `now`.
- **`test_api.py`**: `/invocations` logs the raw probability (including for
  clean predictions), invalid images are not logged, `/drift` returns
  `drift_assessed` over logged requests, ignores logs older than `days`,
  returns `baseline_only` with no traffic, returns `422` for `days < 1` and
  `503` without a baseline.
- **`test_log_isolation.py`**: the tests never write into the real
  `artifacts/inference_log.json`, so no test traffic ends up in the serving
  image.

The Dagger helpers have their own Go tests (`dagger/helpers_test.go`, see
[Dagger pipeline](#dagger-pipeline-go)).

The API tests use FastAPI's `TestClient`, which needs `httpx` (in the `dev`
extra). Recent Starlette versions are strict about the `httpx` version, so if
the API tests fail on import, check that the installed Starlette and `httpx`
versions are compatible.

---

## Cookiecutter template

[`cookiecutter-template/`](./cookiecutter-template) is a reusable starter with
the same `src` layout, configuration, tests, DVC directories and ignore files:

```bash
pip install -e ".[dev]"
```

```bash
cookiecutter cookiecutter-template
```

It prompts for the project name, Python package name, description, author name
and email, Python version, and MLflow experiment and model names. The author
details go into the generated `pyproject.toml`.

---

## Known limitations

- **The inference log is ephemeral.** It lives inside the container and is
  reset on every restart or redeploy, so drift history does not persist.
- **The confidence baseline is approximated.** The baseline keeps only the
  confidence mean and std, so the KS test compares against synthetic normal
  samples drawn with a fixed seed. The result is repeatable, but it depends on
  that one sample and can be borderline for small `num_samples`.
- **Only prediction-level drift is tested.** Image statistics and `fc1`
  embedding statistics are stored in the baseline and returned by `/drift`,
  but no test runs on them.
- **The log file grows without bound,** and each request reads and rewrites
  the whole JSON list. We left it like that because the log it creates is small enough for this project, but not for high
  traffic.

---

## Project requirements for reference

Brief: restructure the provided notebooks (`notebooks/`) into a project that
follows course MLOps practices, with:

- a README describing the project structure and how to produce the model
  artifact,
- a GitHub automation workflow,
- a Dagger workflow written in Go,
- the full Git history (semantic commits, branches, pull requests, tests),
- model artifacts produced by the GitHub workflow and checked by the
  [course validator action](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator),
- a hosted endpoint exposing `/health`, `/invocations` and `/drift`. The
DigitalOcean deployment was deprecated and Azure was adopted.
