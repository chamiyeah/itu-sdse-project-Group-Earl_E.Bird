package main

import (
	"context"
	"fmt"
	"os"

	"dagger.io/dagger"
)

const (
	projectDir = "/project"
	modelHost  = "model"
	appPort    = 5001

	// Same values as s3_endpoint and s3_bucket in src/vial_classifier/config.py
	//whenever the data moves from there, we need we need to change them in both files. metadata in one place and images in another!
	s3Endpoint = "https://itudsip.hel1.your-objectstorage.com"
	s3Bucket   = "data"

	// Docker Hub's python image, pulled through Google's mirror, pulling from dockerhub hots the rate limit.
	pythonImage = "mirror.gcr.io/library/python:3.13-slim"
)

// servingRequests calls /health, /invocations and then /drift of the model service, in that order, and prints the answers as one JSON object. The base
// URL is its first argument. The content of the answers is checked later, in Go, by checkServingResponse.

const servingRequests = `import csv
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

base_url = sys.argv[1]

def get_json(path):
    with urlopen(base_url + path, timeout=30) as response:
        return json.load(response)

health = get_json("/health")

with open("/test-data/metadata.csv", newline="") as metadata:
    sample = next(csv.DictReader(metadata))
payload = (Path("/test-data") / sample["filename"]).read_bytes()
request = Request(
    base_url + "/invocations",
    data=payload,
    headers={"Content-Type": "application/octet-stream"},
    method="POST",
)
with urlopen(request, timeout=60) as response:
    prediction = json.load(response)

# After /invocations, so /drift must count the request just logged
drift = get_json("/drift")
print(json.dumps({"health": health, "drift": drift, "inference": prediction}))
`

// Stages.
// Each one takes the container from the stage before and returns a new one, so they can be read and changed on their own. Dagger is lazy: nothing runs until a stage calls Sync, Stdout or Export, and finished steps are
// cached, so syncing after each stage does not run anything twice.

// buildEnv prepares the Python environment: source code, CPU-only PyTorch and the project with its dev and serve extras.

func buildEnv(client *dagger.Client) *dagger.Container {
	source := client.Host().Directory("..")
	return client.Container().
		From(pythonImage).
		WithDirectory(projectDir, source).
		WithWorkdir(projectDir).
		WithEnvVariable("VIAL_ARTIFACT_DIR", projectDir+"/artifacts").
		WithEnvVariable("VIAL_MLFLOW_STATE_DIR", projectDir+"/mlflow-state").
		WithExec([]string{
			"pip", "install", "--no-cache-dir", "--no-deps",
			"--index-url", "https://download.pytorch.org/whl/cpu",
			"torch==2.9.1+cpu", "torchvision==0.24.1",
		}).
		WithExec([]string{"pip", "install", "--no-cache-dir", "-e", ".[dev,serve]"})
}

// runTests runs the Python test suite. The tests use synthetic data, so they
// run before any download and a failure stops the pipeline early.
func runTests(ctx context.Context, env *dagger.Container) (*dagger.Container, error) {
	return env.WithExec([]string{"vial-pipeline", "test"}).Sync(ctx)
}

// fetchData downloads the training and test metadata, then the images.
func fetchData(ctx context.Context, env *dagger.Container) (*dagger.Container, error) {
	trainMetadataURL, err := objectURL(s3Endpoint, s3Bucket, "images/metadata.csv")
	if err != nil {
		return nil, fmt.Errorf("training metadata URL: %w", err)
	}
	testMetadataURL, err := objectURL(s3Endpoint, s3Bucket, "test/metadata.csv")
	if err != nil {
		return nil, fmt.Errorf("test metadata URL: %w", err)
	}
	script, err := downloadScript([]metadataFile{
		{target: "data/images/metadata.csv", url: trainMetadataURL},
		{target: "data/test/metadata.csv", url: testMetadataURL},
	})
	if err != nil {
		return nil, fmt.Errorf("metadata download script: %w", err)
	}
	return env.
		WithExec([]string{"python", "-c", script}).
		WithExec([]string{"vial-pipeline", "acquire"}).
		Sync(ctx)
}

// train trains the model and writes the artifacts to /project/artifacts.
func train(ctx context.Context, env *dagger.Container) (*dagger.Container, error) {
	return env.
		// Train with 2 DataLoader workers: this reproduces the course's reference
		// result (confusion matrix [[24,0],[13,75]]); with 0 workers the CI model
		// collapsed to a constant prediction. Set here, after the tests, so the
		// unit tests keep the default.
		WithEnvVariable("VIAL_NUM_WORKERS", "2").
		WithExec([]string{"vial-pipeline", "train"}).
		Sync(ctx)
}

// validate checks that the artifacts load and the model predicts.
func validate(ctx context.Context, trained *dagger.Container) (*dagger.Container, error) {
	return trained.WithExec([]string{"vial-pipeline", "validate"}).Sync(ctx)
}

// serveCheck starts the API on the trained artifacts, calls /health,
// /invocations (with a real test image) and then /drift, and checks the answers.
func serveCheck(ctx context.Context, client *dagger.Client, trained *dagger.Container) (string, error) {
	modelURL, err := serviceURL(modelHost, appPort)
	if err != nil {
		return "", fmt.Errorf("model service URL: %w", err)
	}
	service := trained.
		WithEntrypoint([]string{
			"uvicorn", "vial_classifier.api:app",
			"--host", "0.0.0.0", "--port", fmt.Sprint(appPort),
		}).
		WithExposedPort(appPort).
		AsService()

	output, err := client.Container().
		From(pythonImage).
		WithDirectory("/test-data", trained.Directory(projectDir+"/data/test")).
		WithServiceBinding(modelHost, service).
		WithExec([]string{"python", "-c", servingRequests, modelURL}).
		Stdout(ctx)
	if err != nil {
		return "", fmt.Errorf("serving requests: %w", err)
	}
	if err := checkServingResponse(output); err != nil {
		return "", fmt.Errorf("serving responses: %w", err)
	}
	return output, nil
}

// exportArtifacts copies the validated artifacts to ../artifacts on the host,
// where the GitHub workflow uploads them.
func exportArtifacts(ctx context.Context, trained *dagger.Container) error {
	_, err := trained.Directory(projectDir+"/artifacts").Export(ctx, "../artifacts")
	return err
}

// pipeline runs the stages in order and names the stage that failed.
func pipeline(ctx context.Context, client *dagger.Client) error {
	env, err := runTests(ctx, buildEnv(client))
	if err != nil {
		return fmt.Errorf("test: %w", err)
	}
	if env, err = fetchData(ctx, env); err != nil {
		return fmt.Errorf("fetch data: %w", err)
	}
	trained, err := train(ctx, env)
	if err != nil {
		return fmt.Errorf("train: %w", err)
	}
	if trained, err = validate(ctx, trained); err != nil {
		return fmt.Errorf("validate: %w", err)
	}
	output, err := serveCheck(ctx, client, trained)
	if err != nil {
		return fmt.Errorf("serve check: %w", err)
	}
	fmt.Println(output)
	if err := exportArtifacts(ctx, trained); err != nil {
		return fmt.Errorf("export artifacts: %w", err)
	}
	return nil
}

func main() {
	ctx := context.Background()
	client, err := dagger.Connect(ctx, dagger.WithLogOutput(os.Stderr))
	if err != nil {
		fmt.Fprintf(os.Stderr, "connect to dagger: %v\n", err)
		os.Exit(1)
	}
	defer client.Close()

	if err := pipeline(ctx, client); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
