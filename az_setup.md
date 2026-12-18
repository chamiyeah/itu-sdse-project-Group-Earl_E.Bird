
# Earl E. Bird — Azure Deployment Guide

This guide explains how to deploy and verify our vial-classification API using Azure Container Apps.

Our Docker image is built and published automatically by GitHub Actions and Dagger. Azure Container Apps runs the published image.

## 1. Architecture

```text
GitHub Repository
       |
       v
GitHub Actions + Dagger
       |
       | Train, test and validate CNN
       v
GitHub Container Registry (GHCR)
       |
       | Published Docker image
       v
Azure Container Apps
       |
       v
Live FastAPI endpoints
  /health
  /invocations
  /drift
```

Separately, DVC stores versioned datasets and model artifacts in private Azure Blob Storage.

The current GitHub Actions pipeline trains and publishes its own validated model artifacts. It does not retrieve the model checkpoint from the Azure DVC remote.

## 2. Azure infrastructure

The following resources have already been created:

| Resource | Value |
|---|---|
| Resource group | `earl-e-bird-rg` |
| Container Apps environment | `earl-e-bird-env` |
| Container App | `earl-e-bird-api` |
| Region | `norwayeast` |
| Container port | `5001` |
| CPU | `0.5 vCPU` |
| Memory | `1Gi` |
| Minimum replicas | `1` |
| Maximum replicas | `1` |
| Container registry | GitHub Container Registry |
| DVC storage account | `earlebirddvcstore26` |
| DVC Blob container | `dvc-artifacts` |

**Important:** Do not create another resource group, Container Apps environment or Container App when updating the existing deployment.

## 3. Prerequisites

Install:

- Azure CLI
- Azure CLI Container Apps extension
- Git

The commands below are intended for Windows CMD.

Sign into the Azure account that has permission to update the existing Container App.

```bat
az login
```

Verify the active subscription:

```bat
az account show --output table
```

Install or update the Container Apps extension if needed:

```bat
az extension add --name containerapp --upgrade
```

Select the appropriate Azure subscription if multiple subscriptions are available.

Do not store Azure passwords, access tokens, storage account keys or other secrets in Git.

## 4. Docker image

The serving image is published automatically by the GitHub Actions workflow:

`.github/workflows/dagger.yml`

Image repository:

`ghcr.io/chamiyeah/earl.e-bird-vial-classifier`

Last image deployed manually, before the automatic deployment job existed (17 December 2026):

`ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-ef9741d`

Images are tagged using their Git commit SHA to support traceability.

For future deployments, use the image tag from the latest successful GitHub Actions run. Do not assume the previous tag is the latest.

The GHCR image must be publicly accessible for the current Azure configuration, which does not include private registry credentials.

## 5. Manually update Azure

Our Container App already exists. Update its image rather than creating a new application.

Example using the verified image:

```bat
az containerapp update --name earl-e-bird-api --resource-group earl-e-bird-rg --image ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-ef9741d
```

For future releases, replace `sha-ef9741d` with the new validated image tag.

This command updates the Docker image while preserving the existing Container App configuration.

Expected Azure result:

- Provisioning state: `Succeeded`
- Running status: `Running`
- Correct GHCR image configured

To inspect the deployed image:

```bat
az containerapp show --name earl-e-bird-api --resource-group earl-e-bird-rg --query "properties.template.containers[].image" -o tsv
```

To inspect scaling:

```bat
az containerapp show --name earl-e-bird-api --resource-group earl-e-bird-rg --query "properties.template.scale" -o json
```

The deployment specification is maintained in:

`infra/azure/app.yaml`

This file documents the intended Azure configuration. Updating the YAML in Git does not automatically update the live Azure app.

## 6. Live API

Base URL:

https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io

Interactive API documentation:

https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io/docs

### Health check

```bat
curl -i "https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io/health"
```

Expected:

```json
{"status":"ok"}
```

HTTP status should be `200`.

### Model inference

The `/invocations` endpoint accepts raw image bytes through an HTTP POST request.

Replace `PATH_TO_IMAGE.jpg` with a valid local image file.

```bat
curl -i -X POST "https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io/invocations" -H "Content-Type: image/jpeg" --data-binary "@PATH_TO_IMAGE.jpg"
```

Example response:

```json
{
  "prediction": 0,
  "class_name": "clean",
  "confidence": 0.5018
}
```

The values above are illustrative. Predictions depend on the input image.

Class labels:

- `0` = clean
- `1` = defective

A successful inference verifies the serving functionality, but not the model's real-world accuracy.

### Drift monitoring

```bat
curl -s "https://earl-e-bird-api.greenpond-09baf649.norwayeast.azurecontainerapps.io/drift"
```

Before any requests have been logged, the endpoint can return:

```json
{
  "status": "baseline_only",
  "num_samples": 0,
  "overall_drift_detected": false
}
```

After successful inference requests are logged, it can return:

```json
{
  "status": "drift_assessed",
  "num_samples": 1,
  "overall_drift_detected": false
}
```

These are abbreviated example responses; the actual endpoint includes additional statistics.

The validated baseline contains 108 images:

- 22 clean, 86 defective (true labels)
- 40 predicted clean, 68 predicted defective (model predictions)

Drift monitoring compares logged predictions with the predicted class counts, and logged confidence values with the baseline confidence statistics. These counts come from the baseline served by the live `/drift` endpoint and can change when the model is retrained.

**Monitoring limitation:** Inference logs are stored inside the container. They may be lost after a container restart, replacement or redeployment. Keeping one replica running reduces idle shutdowns but does not make logs persistent.

Test images are currently logged just like other successful inference requests. Avoid mixing synthetic test traffic with production monitoring when interpreting drift statistics.

## 7. Automated training and image publishing

The GitHub Actions workflow currently:

1. Runs Go unit tests.
2. Starts the Dagger pipeline.
3. Acquires and processes data.
4. Trains and validates the CNN.
5. Tests the serving API.
6. Uploads model artifacts to GitHub Actions.
7. Runs the course model validator.
8. Builds and publishes the serving Docker image to GHCR following successful validation.

The image-publishing job runs on pushes to `main` and matching version tags, rather than ordinary pull-request checks.

## 8. Azure deployment automation

**Status: Implemented.**

The `deploy-azure` job in `.github/workflows/dagger.yml` runs on every push to `main`, after `publish-image` has succeeded. It does not run on pull requests or `v*` tags.

It works like this:

1. A dedicated Azure automation identity trusts GitHub Actions through OpenID Connect (OIDC). Its federated credential subject must match the token GitHub sends for `refs/heads/main`.
2. The job logs in with `azure/login@v2`, using the repository variables `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_SUBSCRIPTION_ID`.
3. It runs `az containerapp update --image` on the existing Container App with the image `ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-<short-commit>` that was just published.

The job changes only the image. It does not apply `infra/azure/app.yaml`, and it does not check `/health` after the update. Use the commands in section 5 to inspect the deployed image.

OIDC is preferred over storing long-lived Azure passwords or client secrets in GitHub.

The existing training workflow does not require access to the Azure DVC storage account.

## 9. DVC and Azure Blob Storage

DVC manages separately versioned model artifacts and datasets.

Azure storage account:

`earlebirddvcstore26`

Blob container:

`dvc-artifacts`

Configured DVC remote:

`azurestorage`

To retrieve the validated model artifacts on an authorized local machine:

```bat
python -m dvc pull -r azurestorage artifacts.dvc
```

Azure Blob access requires appropriate Azure authentication and permissions.

The DVC artifacts are separate from the Docker image published by the current GitHub Actions pipeline.

## 10. Final deployment checklist

- [x] Azure infrastructure created.
- [x] DVC Blob storage configured.
- [x] GitHub Actions training and validation working.
- [x] Course model validator passing.
- [x] GHCR Docker image published.
- [x] First image deployed manually to Azure (later images are deployed by the `deploy-azure` job).
- [x] Live `/health` endpoint tested.
- [x] Live `/invocations` endpoint tested.
- [x] Live `/drift` endpoint tested.
- [x] Minimum replicas changed to 1.
- [x] Azure deployment YAML merged into `main`.
- [x] GitHub Actions OIDC/RBAC authentication configured.
- [x] Automated Azure deployment implemented and verified.
- [ ] Final README and submission requirements reviewed.

## 11. Notes

This project currently uses Azure Container Apps as its hosting platform.

The original course assignment referenced DigitalOcean for deployment. The course later moved hosting to Azure (upstream commit `fd7c27c`, which added this guide and `infra/azure/app.yaml`).

For troubleshooting, inspect GitHub Actions logs, Azure Container Apps status and the live API responses before changing infrastructure.
