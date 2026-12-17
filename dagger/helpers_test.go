package main

import "testing"

func TestObjectURL(t *testing.T) {
	tests := []struct {
		name     string
		endpoint string
		bucket   string
		key      string
		want     string
		wantErr  bool
	}{
		{name: "training metadata", endpoint: "https://host", bucket: "data", key: "images/metadata.csv", want: "https://host/data/images/metadata.csv"},
		{name: "http endpoint with port", endpoint: "http://host:9000", bucket: "data", key: "a.csv", want: "http://host:9000/data/a.csv"},
		{name: "trailing slash is not doubled", endpoint: "https://host/", bucket: "data", key: "test/metadata.csv", want: "https://host/data/test/metadata.csv"},
		{name: "empty endpoint", endpoint: "", bucket: "data", key: "a.csv", wantErr: true},
		{name: "malformed endpoint", endpoint: "https://bad host", bucket: "data", key: "a.csv", wantErr: true},
		{name: "endpoint without scheme", endpoint: "host", bucket: "data", key: "a.csv", wantErr: true},
		{name: "scheme is not http", endpoint: "ftp://host", bucket: "data", key: "a.csv", wantErr: true},
		{name: "endpoint without host", endpoint: "https://", bucket: "data", key: "a.csv", wantErr: true},
		{name: "empty bucket", endpoint: "https://host", bucket: "", key: "a.csv", wantErr: true},
		{name: "empty key", endpoint: "https://host", bucket: "data", key: "", wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := objectURL(tt.endpoint, tt.bucket, tt.key)
			if (err != nil) != tt.wantErr {
				t.Errorf("got error %v, want error %t", err, tt.wantErr)
			}
			// In the error cases want is "", so this also checks the empty result
			if got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

// wantPipelineScript is the script the pipeline used before downloadScript
// existed, copied as it was: the generated one must not differ in any byte.
const wantPipelineScript = `from pathlib import Path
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

const wantOneFileScript = `from pathlib import Path
from urllib.request import urlretrieve

files = {
    "a.csv": "https://host/a.csv",
}
for target, url in files.items():
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, path)
`

func TestDownloadScript(t *testing.T) {
	tests := []struct {
		name    string
		files   []metadataFile
		want    string
		wantErr bool
	}{
		{
			name: "the two files of the pipeline",
			files: []metadataFile{
				{target: "data/images/metadata.csv", url: "https://itudsip.hel1.your-objectstorage.com/data/images/metadata.csv"},
				{target: "data/test/metadata.csv", url: "https://itudsip.hel1.your-objectstorage.com/data/test/metadata.csv"},
			},
			want: wantPipelineScript,
		},
		{
			name:  "one file",
			files: []metadataFile{{target: "a.csv", url: "https://host/a.csv"}},
			want:  wantOneFileScript,
		},
		{name: "no files", files: nil, wantErr: true},
		{name: "empty target", files: []metadataFile{{target: "", url: "https://host/a.csv"}}, wantErr: true},
		{name: "empty URL", files: []metadataFile{{target: "a.csv", url: ""}}, wantErr: true},
		{
			name: "second file is invalid",
			files: []metadataFile{
				{target: "a.csv", url: "https://host/a.csv"},
				{target: "b.csv", url: ""},
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := downloadScript(tt.files)
			if (err != nil) != tt.wantErr {
				t.Errorf("got error %v, want error %t", err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

func TestServiceURL(t *testing.T) {
	tests := []struct {
		name    string
		host    string
		port    int
		want    string
		wantErr bool
	}{
		{name: "the model service", host: "model", port: 5001, want: "http://model:5001"},
		{name: "lowest port", host: "model", port: 1, want: "http://model:1"},
		{name: "highest port", host: "model", port: 65535, want: "http://model:65535"},
		{name: "empty host", host: "", port: 5001, wantErr: true},
		{name: "port zero", host: "model", port: 0, wantErr: true},
		{name: "negative port", host: "model", port: -1, wantErr: true},
		{name: "port too high", host: "model", port: 65536, wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := serviceURL(tt.host, tt.port)
			if (err != nil) != tt.wantErr {
				t.Errorf("got error %v, want error %t", err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("got %q, want %q", got, tt.want)
			}
		})
	}
}

func TestCheckServingResponse(t *testing.T) {
	// The valid answer of each route. Every error case changes only one of them,
	// so the case can fail for one reason only.
	const (
		health    = `{"status": "ok"}`
		drift     = `{"status": "drift_assessed", "overall_drift_detected": false, "num_samples": 1, "baseline": {"image_statistics": {"mean_r": -2.1}}}`
		inference = `{"prediction": 0, "class_name": "clean", "confidence": 0.9}`
	)
	// response joins the three answers like the Python script does
	response := func(health, drift, inference string) string {
		return `{"health": ` + health + `, "drift": ` + drift + `, "inference": ` + inference + "}\n"
	}

	tests := []struct {
		name    string
		output  string
		wantErr bool
	}{
		{name: "valid clean", output: response(health, drift, inference)},
		{name: "valid defective", output: response(health, drift, `{"prediction": 1, "class_name": "defective", "confidence": 0.7}`)},
		{name: "confidence 0", output: response(health, drift, `{"prediction": 0, "class_name": "clean", "confidence": 0}`)},
		{name: "confidence 1", output: response(health, drift, `{"prediction": 0, "class_name": "clean", "confidence": 1}`)},

		{name: "empty output", output: "", wantErr: true},
		{name: "not JSON", output: "not json", wantErr: true},

		{name: "health is not ok", output: response(`{"status": "down"}`, drift, inference), wantErr: true},
		{name: "health is empty", output: response(`{}`, drift, inference), wantErr: true},
		{name: "health has another field", output: response(`{"status": "ok", "x": "y"}`, drift, inference), wantErr: true},

		{name: "drift detected", output: response(health, `{"status": "drift_assessed", "overall_drift_detected": true, "num_samples": 1, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference)},
		{name: "unknown drift status", output: response(health, `{"status": "unknown", "overall_drift_detected": false, "num_samples": 1, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference), wantErr: true},
		{name: "drift is baseline only", output: response(health, `{"status": "baseline_only", "overall_drift_detected": false, "num_samples": 0, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference), wantErr: true},
		{name: "drift has 0 samples", output: response(health, `{"status": "drift_assessed", "overall_drift_detected": false, "num_samples": 0, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference), wantErr: true},
		{name: "drift has 2 samples", output: response(health, `{"status": "drift_assessed", "overall_drift_detected": false, "num_samples": 2, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference), wantErr: true},
		{name: "drift without num_samples", output: response(health, `{"status": "drift_assessed", "overall_drift_detected": false, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference), wantErr: true},
		{name: "drift without overall_drift_detected", output: response(health, `{"status": "drift_assessed", "num_samples": 1, "baseline": {"image_statistics": {"mean_r": -2.1}}}`, inference), wantErr: true},
		{name: "drift without baseline", output: response(health, `{"status": "drift_assessed", "overall_drift_detected": false, "num_samples": 1}`, inference), wantErr: true},
		{name: "baseline without image_statistics", output: response(health, `{"status": "drift_assessed", "overall_drift_detected": false, "num_samples": 1, "baseline": {}}`, inference), wantErr: true},

		{name: "prediction 2", output: response(health, drift, `{"prediction": 2, "class_name": "clean", "confidence": 0.9}`), wantErr: true},
		{name: "prediction -1", output: response(health, drift, `{"prediction": -1, "class_name": "clean", "confidence": 0.9}`), wantErr: true},
		{name: "prediction is missing", output: response(health, drift, `{"class_name": "clean", "confidence": 0.9}`), wantErr: true},
		{name: "unknown class name", output: response(health, drift, `{"prediction": 0, "class_name": "good", "confidence": 0.9}`), wantErr: true},
		{name: "confidence above 1", output: response(health, drift, `{"prediction": 0, "class_name": "clean", "confidence": 1.5}`), wantErr: true},
		{name: "confidence below 0", output: response(health, drift, `{"prediction": 0, "class_name": "clean", "confidence": -0.1}`), wantErr: true},
		{name: "confidence is missing", output: response(health, drift, `{"prediction": 0, "class_name": "clean"}`), wantErr: true},
		{name: "confidence is NaN", output: response(health, drift, `{"prediction": 0, "class_name": "clean", "confidence": NaN}`), wantErr: true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := checkServingResponse(tt.output)
			if (err != nil) != tt.wantErr {
				t.Errorf("got error %v, want error %t", err, tt.wantErr)
			}
		})
	}
}
