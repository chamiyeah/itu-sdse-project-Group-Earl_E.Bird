
# Docker Model-Serving Validation

**Date:** 3 December 2026  
**Environment:** Windows, Docker Desktop (Linux containers)

## Objective

Verify that the vial classifier Docker image builds, starts,
and responds correctly to real HTTP requests.

## Test Results

| Test | Result |
|---|---|
| Docker image build | PASS |
| Container startup | PASS |
| GET /health | PASS |
| GET /drift | PASS |
| POST /invocations | PASS |

## Reproduction Commands

Build the image:

```cmd
docker build -f docker/Dockerfile.model-serve -t vial-classifier:test .
```

Start the container:

```cmd
docker run --rm -p 5001:5001 --name vial-api-test vial-classifier:test
```

In a second terminal, test the endpoints:

```cmd
curl http://localhost:5001/health
curl http://localhost:5001/drift
curl -X POST http://localhost:5001/invocations --data-binary "@data\images\raw\vial_0_000.jpg" -H "Content-Type: image/jpeg"
```

## Observed Responses

**Health:** `{"status":"ok"}`

**Drift:** Returned baseline statistics with `status: "baseline_only"`.

**Prediction:** Returned `prediction: 1`, `class_name: "defective"`,
and `confidence: 0.4145`.

## Limitations

- Tests used synthetic smoke-test images and model artifacts.
- Successful inference does not establish model accuracy.
- Drift detection currently reports a baseline only.
- Automated CI and cloud deployment were not verified.

## Conclusion

The Docker model-serving application successfully built, started,
and handled health, drift, and image-prediction HTTP requests locally.
