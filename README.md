# ML Automation Pipeline

Production-style machine learning automation project built with Python, OOP design, unit tests, Docker, and GitHub Actions CI/CD.

## What This Project Does

This pipeline trains and evaluates a classification model from end to end, then exports artifacts that can be used in local development and CI.

Pipeline flow:

```
DataLoader -> ModelTrainer -> Evaluator -> Reporter
```

- `DataLoader`: loads and splits the dataset
- `ModelTrainer`: builds, trains, and saves a model
- `Evaluator`: computes metrics and enforces an accuracy threshold
- `Reporter`: writes structured run outputs (`report.json`, `pipeline.log`)

The pipeline entrypoint is `run_pipeline.py`.

## Tech Stack

- Python 3.10+
- scikit-learn
- numpy
- pytest
- Docker / Docker Compose
- GitHub Actions

## Repository Structure

```
.
├── .github/workflows/pipeline.yml
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── model_trainer.py
│   ├── evaluator.py
│   └── reporter.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_trainer.py
│   ├── test_evaluator.py
│   └── test_pipeline_smoke.py
├── run_pipeline.py
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Getting Started

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Run tests

```bash
python -m pytest tests/ -v
```

### 3) Run the pipeline

```bash
python run_pipeline.py
```

## Docker Usage

Run pipeline in Docker:

```bash
docker-compose up pipeline
```

Run tests in Docker:

```bash
docker-compose up test
```

## Runtime Configuration

All runtime settings can be overridden with environment variables.

| Variable | Default | Description |
|---|---|---|
| `PIPELINE_TEST_SIZE` | `0.2` | Fraction of data used for test split |
| `PIPELINE_RANDOM_STATE` | `42` | Random seed for reproducibility |
| `PIPELINE_N_ESTIMATORS` | `100` | Number of trees in RandomForest |
| `PIPELINE_ACCURACY_THRESHOLD` | `0.85` | Minimum accuracy required to pass |
| `PIPELINE_RESULTS_DIR` | `results` | Base directory for outputs |
| `PIPELINE_MODEL_PATH` | `results/model.pkl` | Trained model output path |
| `PIPELINE_REPORT_PATH` | `results/report.json` | JSON report output path |
| `PIPELINE_LOG_PATH` | `results/pipeline.log` | Run log output path |

Windows PowerShell example:

```powershell
$env:PIPELINE_ACCURACY_THRESHOLD="0.90"
python run_pipeline.py
```

## Expected Output

After a successful run, the `results/` folder contains:

- `model.pkl`: serialized trained model
- `report.json`: structured run report with metrics and status
- `pipeline.log`: append-only run history summary

Console output includes:

- stage-wise logs for loading/training/evaluation
- final report summary block
- exit code `0` on success, `1` if threshold check fails

## Demo Result

Latest local run snapshot:

- Status: `success`
- Accuracy: `0.9`
- F1 (macro): `0.8997`
- Precision (macro): `0.9024`
- Recall (macro): `0.9`
- Threshold: `0.85` (`passed_threshold: true`)
- Training time: `0.1305s`

Artifacts produced:

- `results/report.json`
- `results/pipeline.log`
- `results/model.pkl`

## CI/CD Workflow

GitHub Actions workflow: `.github/workflows/pipeline.yml`

Triggers:

- Push to `main` or `develop`
- Pull request targeting `main`
- Scheduled weekly run
- Manual workflow dispatch

Job sequence:

1. Run unit tests
2. Run ML pipeline (only if tests pass)
3. Build and run Docker image (only if tests pass)

Pipeline artifacts from `results/` are uploaded for inspection.

## Notes

- Use `python -m pytest` instead of `pytest` if `pytest` is not in PATH.
- Generated runtime files under `results/` are intentionally ignored by Git.
