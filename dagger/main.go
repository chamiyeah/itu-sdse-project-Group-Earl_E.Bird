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
	// (Go cannot import them from Python): change them in both places.
	s3Endpoint = "https://itudsip.hel1.your-objectstorage.com"
	s3Bucket   = "data"
)

// servingRequests calls /health, /invocations and then /drift of the model - in order!1!
// service and prints the answers as one JSON object. The base URL is its first argument. The content of
// the answers is checked later, in Go, by checkServingResponse.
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

func pipeline(ctx context.Context, client *dagger.Client) error {
	trainMetadataURL, err := objectURL(s3Endpoint, s3Bucket, "images/metadata.csv")
	if err != nil {
		return fmt.Errorf("training metadata URL: %w", err)
	}
	testMetadataURL, err := objectURL(s3Endpoint, s3Bucket, "test/metadata.csv")
	if err != nil {
		return fmt.Errorf("test metadata URL: %w", err)
	}
	downloadMetadata, err := downloadScript([]metadataFile{
		{target: "data/images/metadata.csv", url: trainMetadataURL},
		{target: "data/test/metadata.csv", url: testMetadataURL},
	})
	if err != nil {
		return fmt.Errorf("metadata download script: %w", err)
	}
	modelURL, err := serviceURL(modelHost, appPort)
	if err != nil {
		return fmt.Errorf("model service URL: %w", err)
	}

	source := client.Host().Directory("..")
	training := client.Container().
		From("python:3.13-slim").
		WithDirectory(projectDir, source).
		WithWorkdir(projectDir).
		WithEnvVariable("VIAL_ARTIFACT_DIR", projectDir+"/artifacts").
		WithEnvVariable("VIAL_MLFLOW_STATE_DIR", projectDir+"/mlflow-state").
		WithExec([]string{
			"pip", "install", "--no-cache-dir", "--no-deps",
			"--index-url", "https://download.pytorch.org/whl/cpu",
			"torch==2.9.1+cpu", "torchvision==0.24.1",
		}).
		WithExec([]string{"pip", "install", "--no-cache-dir", "-e", ".[dev,serve]"}).
		WithExec([]string{"python", "-c", downloadMetadata}).
		WithExec([]string{"vial-pipeline", "test"}).
		WithExec([]string{"vial-pipeline", "acquire"}).
		// Train with 2 DataLoader workers: this reproduces the course's reference
		// result (confusion matrix [[24,0],[13,75]]); with 0 workers the CI model
		// collapsed to a constant prediction. Set after "test" so the unit tests
		// keep the default.
		WithEnvVariable("VIAL_NUM_WORKERS", "2").
		WithExec([]string{"vial-pipeline", "train"}).
		WithExec([]string{"vial-pipeline", "validate"})

	if output, err := training.Stdout(ctx); err != nil {
		return fmt.Errorf("test, data acquisition, training, or artifact validation failed: %w", err)
	} else if output != "" {
		fmt.Print(output)
	}

	artifact := training.Directory(projectDir + "/artifacts")

	service := training.
		WithEntrypoint([]string{
			"uvicorn", "vial_classifier.api:app",
			"--host", "0.0.0.0", "--port", fmt.Sprint(appPort),
		}).
		WithExposedPort(appPort).
		AsService()

	servingTest := client.Container().
		//From("python:3.13-slim").
		From("mirror.gcr.io/library/python:3.13-slim"). // Workaround for docker failing due to rate limit hit. thris download from mirror
		WithDirectory("/test-data", training.Directory(projectDir+"/data/test")).
		WithServiceBinding(modelHost, service).
		WithExec([]string{"python", "-c", servingRequests, modelURL})
	output, err := servingTest.Stdout(ctx)
	if err != nil {
		return fmt.Errorf("serving requests failed: %w", err)
	}
	if err := checkServingResponse(output); err != nil {
		return fmt.Errorf("serving integration checks failed: %w", err)
	}
	fmt.Println(output)
	if _, err := artifact.Export(ctx, "../artifacts"); err != nil {
		return fmt.Errorf("export model artifacts: %w", err)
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
