package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"strings"
)

// The functions in this file are pure: they need no Dagger engine, no network
// and no files, so helpers_test.go can check them with "go test".

// metadataFile is one metadata CSV to download: where to save it and from where.
type metadataFile struct {
	target string
	url    string
}

// objectURL builds the public URL of one object in the object store.
func objectURL(endpoint, bucket, key string) (string, error) {
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return "", fmt.Errorf("invalid endpoint %q: %w", endpoint, err)
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return "", fmt.Errorf("endpoint %q must start with http:// or https://", endpoint)
	}
	if parsed.Host == "" {
		return "", fmt.Errorf("endpoint %q has no host", endpoint)
	}
	if bucket == "" {
		return "", errors.New("bucket is empty")
	}
	if key == "" {
		return "", errors.New("key is empty")
	}
	return strings.TrimSuffix(endpoint, "/") + "/" + bucket + "/" + key, nil
}

// downloadScript builds the Python script that downloads the metadata files.
func downloadScript(files []metadataFile) (string, error) {
	if len(files) == 0 {
		return "", errors.New("no metadata files to download")
	}

	lines := ""
	for _, file := range files {
		if file.target == "" {
			return "", fmt.Errorf("metadata file with URL %q has no target", file.url)
		}
		if file.url == "" {
			return "", fmt.Errorf("metadata file %q has no URL", file.target)
		}
		// %q adds the double quotes, which Python reads as a string too
		lines += fmt.Sprintf("    %q: %q,\n", file.target, file.url)
	}

	return `from pathlib import Path
from urllib.request import urlretrieve

files = {
` + lines + `}
for target, url in files.items():
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, path)
`, nil
}

// serviceURL builds the base URL of the model service inside the Dagger network.
func serviceURL(host string, port int) (string, error) {
	if host == "" {
		return "", errors.New("host is empty")
	}
	if port < 1 || port > 65535 {
		return "", fmt.Errorf("port %d is not between 1 and 65535", port)
	}
	return fmt.Sprintf("http://%s:%d", host, port), nil
}

// servingResponse is the JSON printed by servingRequests: one answer per route.
// Prediction, Confidence, OverallDrift and NumSamples are pointers because a missing field must be an
// error: without the pointer it would look like 0, which is a valid value.
type servingResponse struct {
	Health map[string]string `json:"health"`
	Drift  struct {
		Status       string `json:"status"`
		OverallDrift *bool  `json:"overall_drift_detected"`
		NumSamples   *int   `json:"num_samples"`
		Baseline     struct {
			ImageStatistics map[string]any `json:"image_statistics"`
		} `json:"baseline"`
	} `json:"drift"`
	Inference struct {
		Prediction *int     `json:"prediction"`
		ClassName  string   `json:"class_name"`
		Confidence *float64 `json:"confidence"`
	} `json:"inference"`
}

// checkServingResponse checks the answers of /health, /drift and /invocations.
func checkServingResponse(output string) error {
	var response servingResponse
	if err := json.Unmarshal([]byte(output), &response); err != nil {
		return fmt.Errorf("serving output is not the expected JSON: %w", err)
	}

	// Exactly {"status": "ok"}: no other fields
	if len(response.Health) != 1 || response.Health["status"] != "ok" {
		return fmt.Errorf("unexpected health response: %v", response.Health)
	}

	// The script calls /invocations once before /drift, so the log must hold
	// exactly that request. More than one means that something else, like a
	// unit test, wrote into the log that goes into the serving image.
	if response.Drift.Status != "drift_assessed" {
		return fmt.Errorf("invalid drift status: %q", response.Drift.Status)
	}
	if response.Drift.NumSamples == nil {
		return errors.New("drift has no num_samples")
	}
	if *response.Drift.NumSamples != 1 {
		return fmt.Errorf("drift reports %d logged requests after one /invocations, want 1", *response.Drift.NumSamples)
	}
	if response.Drift.OverallDrift == nil {
		return errors.New("drift has no overall_drift_detected")
	}
	if response.Drift.Baseline.ImageStatistics == nil {
		return errors.New("drift baseline has no image_statistics")
	}

	prediction := response.Inference.Prediction
	if prediction == nil {
		return errors.New("inference has no prediction")
	}
	if *prediction != 0 && *prediction != 1 {
		return fmt.Errorf("invalid prediction: %d", *prediction)
	}
	className := response.Inference.ClassName
	if className != "clean" && className != "defective" {
		return fmt.Errorf("invalid class name: %q", className)
	}
	confidence := response.Inference.Confidence
	if confidence == nil {
		return errors.New("inference has no confidence")
	}
	if *confidence < 0 || *confidence > 1 {
		return fmt.Errorf("confidence %v is not between 0 and 1", *confidence)
	}
	return nil
}
