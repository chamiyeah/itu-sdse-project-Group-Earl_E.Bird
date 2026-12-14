package main

import (
	"context"
	"fmt"
	"os"

	"dagger.io/dagger"
)

const (
	projectDir = "/project"
	appPort    = 5001
)

const downloadMetadata = `from pathlib import Path
from urllib.request import urlretrieve

files = {
    "data/images/metadata.csv": "https://itudsip.hel1.your-objectstorage.com/data/images/metadata.csv",
    "data/test/metadata.csv": "https://itudsip.hel1.your-objectstorage.com/data/test/metadata.csv",
}
for target, url in files.items():
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, path)
`

const servingContract = `import csv
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

def get_json(path):
    with urlopen("http://model:5001" + path, timeout=30) as response:
        return json.load(response)

health = get_json("/health")
assert health == {"status": "ok"}, f"unexpected health response: {health}"

drift = get_json("/drift")
assert drift.get("status") == "baseline_only", f"invalid drift response: {drift}"
assert isinstance(drift.get("baseline", {}).get("image_statistics"), dict), f"missing drift baseline: {drift}"

with open("/test-data/metadata.csv", newline="") as metadata:
    sample = next(csv.DictReader(metadata))
payload = (Path("/test-data") / sample["filename"]).read_bytes()
request = Request(
    "http://model:5001/invocations",
    data=payload,
    headers={"Content-Type": "application/octet-stream"},
    method="POST",
)
with urlopen(request, timeout=60) as response:
    prediction = json.load(response)
assert prediction.get("prediction") in (0, 1), f"invalid prediction: {prediction}"
assert prediction.get("class_name") in ("clean", "defective"), f"invalid class: {prediction}"
confidence = prediction.get("confidence")
assert isinstance(confidence, (int, float)) and math.isfinite(confidence) and 0 <= confidence <= 1, (
    f"invalid confidence: {prediction}"
)
print(json.dumps({"health": health, "drift": drift, "inference": prediction}))
`

func pipeline(ctx context.Context, client *dagger.Client) error {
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
		// Experiment: train with 2 DataLoader workers instead of the default 0.
		// The course's fix (commit 83318dd) measured its good metrics with 2
		// workers; with 0 our CI model predicted "defective" for every image.
		// Workers change the random augmentations, so the trained model differs
		// from the notebook. Set here, after "test", so the tests keep the default.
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
		From("python:3.13-slim").
		WithDirectory("/test-data", training.Directory(projectDir+"/data/test")).
		WithServiceBinding("model", service).
		WithExec([]string{"python", "-c", servingContract})
	output, err := servingTest.Stdout(ctx)
	if err != nil {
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
