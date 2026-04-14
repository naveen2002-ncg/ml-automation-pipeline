# ML Automation Pipeline — CI/CD Integrated

A modular Python automation framework for ML model training, evaluation, and reporting — containerised with Docker and integrated with GitHub Actions CI/CD.

## Architecture

```
DataLoader → ModelTrainer → Evaluator → Reporter
```

Each stage is an independent OOP class. The pipeline orchestrator (`run_pipeline.py`) wires them together and uses multithreading for parallel data loading and reporter initialisation.

## Project structure

```
ml-automation-pipeline/
├── .github/workflows/pipeline.yml   ← CI/CD: tests → pipeline → Docker build
├── src/
│   ├── data_loader.py               ← DataLoader class
│   ├── model_trainer.py             ← ModelTrainer class
│   ├── evaluator.py                 ← Evaluator class (with CI quality gate)
│   └── reporter.py                  ← Reporter class (JSON report + log)
├── tests/                           ← pytest unit tests for each class
├── results/                         ← auto-generated reports and logs
├── run_pipeline.py                  ← pipeline entrypoint
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Key features

- **OOP design** — each pipeline stage is a separate class with clear responsibilities
- **Multithreading** — data loading and reporter initialisation run in parallel threads
- **CI/CD quality gate** — pipeline exits with code 1 if model accuracy drops below threshold, failing the GitHub Actions run automatically
- **Docker** — fully containerised; runs identically in local and CI environments
- **Automated tests** — pytest suite covering all classes; tests must pass before pipeline runs

## Running locally

**Without Docker:**
```bash
pip install -r requirements.txt
python run_pipeline.py
```

**With Docker:**
```bash
docker-compose up pipeline
```

**Run tests:**
```bash
python -m pytest tests/ -v
# or with Docker:
docker-compose up test
```

## Runtime configuration

You can override defaults with environment variables:

- `PIPELINE_TEST_SIZE` (default `0.2`)
- `PIPELINE_RANDOM_STATE` (default `42`)
- `PIPELINE_N_ESTIMATORS` (default `100`)
- `PIPELINE_ACCURACY_THRESHOLD` (default `0.85`)
- `PIPELINE_RESULTS_DIR` (default `results`)
- `PIPELINE_MODEL_PATH` (default `results/model.pkl`)
- `PIPELINE_REPORT_PATH` (default `results/report.json`)
- `PIPELINE_LOG_PATH` (default `results/pipeline.log`)

Example:
```bash
set PIPELINE_ACCURACY_THRESHOLD=0.9
python run_pipeline.py
```

## CI/CD pipeline (GitHub Actions)

| Trigger | What runs |
|---|---|
| Push / PR to `main` or `develop` | Tests → Pipeline → Docker build |
| Every Monday 6am UTC | Scheduled pipeline run |
| Manual dispatch | Full pipeline on demand |

The `pipeline` and `docker` jobs only run if the `test` job passes. Pipeline reports are uploaded as GitHub Actions artifacts on every run.

## Output

After each run, `results/` contains:
- `report.json` — structured metrics (accuracy, F1, training time, status)
- `pipeline.log` — one-line summary per run
- `model.pkl` — serialised trained model
