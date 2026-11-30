# ITU BDS MLOPS'26 - Project (V2)

## Task

Based on the input provided (see below), fork the repository and restructure the code to adhere to the concepts and ideas you have seen throughout the course. The diagram below provides a detailed overview of the structure that the solution is expected to follow.

![Project architecture](./docs/project-architecture.png)

For the exam submission, we expect you to submit a pdf containing:
- the list of members of the group
- the link to the github.com public repository hosting your solution
  - following the above, there is *no need* to invite the teaching staff as collaborators

The repository linked in the submission should contain:

- A README.md file that describes the project
- GitHub automation workflow
- Dagger workflow (in Go)
- All history

## Create a new project from the Cookiecutter template

This repository includes a reusable starter template in
[`cookiecutter-template/`](./cookiecutter-template). Install the development
dependencies and render a new project with:

```bash
pip install -e ".[dev]"
cookiecutter cookiecutter-template
```

Cookiecutter prompts for the project name, Python package name, and MLflow
experiment/model names. The generated project includes the `src` layout,
configuration, tests, DVC directories, and artifact/state ignores used by
this repository.


## Inputs

You are given the following material:
- Python monoliths (see `notebooks` folder)
- Raw input data (pulled from the object store by the training notebook)
- Group login to https://sdse-event-engine-r5ih8.ondigitalocean.app/ for monitoring deployed model
- DigitalOcean App Platform spec for the deployment (see `infra/digitalocean/app.yaml`)

## Outputs

- Your GitHub repository (including all history)
  - A README.md file that describes the project
  - GitHub automation workflow
  - Dagger workflow (in Go)
- Model artifacts produced by GitHub workflow
- Hosted endpoint in DigitalOcean
  - /health that returns {"status": "ok"}
  - /invocations that take binary image payload
  - /drift that returns model/data drift information

> **NOTE:**
> The Dagger workflow can be run locally or inside the GitHub workflow—both are viable options during development.
>
> The Dagger workflow can run locally and can also be made to produce outputs locally during development. But when wrapping the Dagger workflow in a GitHub workflow, the output is instead stored inside the GitHub runner (i.e. a virtual machine).
>
> Use the publicly available [`actions/upload-artifact`](https://github.com/actions/upload-artifact) to store the model artifact in the GitHub worklow pipeline.
>
> This model artifact can then be picked up by the [action provided](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator), which will run some inference tests to ensure that the correct model was trained.

## How will we assess

Below, we provide information on how we will assess the submission clustered around several aspects. The groups are expected to be of size 4, and you're expected to use pull requests and tests.

### Versioning

- Use of Git (semantic commit messages, branches, branch longevity, commit frequency/size)
- Management of data and artifacts
- Use of pull requests

### Programming

- Decomposition of Python notebook
- Adherance to standard data science MLOps project structure
- Presence of tests

### Workflow automation

- Presence of a workflow that trains the model
- Presence of a workflow that tests the model
- Structure of Dagger workflow
- Orchestration of Dagger workflow through GitHub workflow

### Documentation (README.md)

- Description of project structure
- How to run the code and generate the model artifact

## Questions

If you have any questions about the information shared here, please feel free to post them on Learnit. Answers to private emails on this topic will also be shared on Learnit, along with the original email content, so that everyone has access to the same information.



# NEW README


## Run the Go/Dagger training pipeline

From the repository root, run:

```bash
cd dagger
go run .
```

dagger pipeline install the project, then runs the test suite > retrieves the
training and test metadata and images from the public object store > 
trains the model using the full configured dataset, validates the resulting
artifact, checks `/health` and a real `/invocations` request, and verifies that
`/drift` returns the training baseline.
validated model artifacts are exported to `artifacts/`.

Dagger pins CPU-only PyTorch wheels and reuses the training environment for
serving checks, avoiding CUDA downloads and a second PyTorch installation. before was 22m 34s, after 4m 29s

## Published serving image - Tags

On pushes to `main`, the workflow publishes the validated serving container to
GitHub Container Registry as

`ghcr.io/chamiyeah/earl.e-bird-vial-classifier:sha-<short-commit>`. 

Pull requests run the training and serving checks without publishing an image. Pushing a version tag such as `v1.2.3` publishes the same image with `v1.2.3`, `latest`, and its commit-SHA tag.
 Lowercase only !

## todo
since the service does not yet retain inference logs, `/drift` reports the baseline and indicates that current drift cannot be assessed!!! 

> This model artifact can then be picked up by the [action provided](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator), which will run some inference tests to ensure that the correct model was trained. !!!


