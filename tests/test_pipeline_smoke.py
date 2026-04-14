"""Smoke test for pipeline entrypoint."""

import importlib


def test_pipeline_main_success_creates_artifacts(monkeypatch, tmp_path):
    model_path = tmp_path / "model.pkl"
    report_path = tmp_path / "report.json"
    log_path = tmp_path / "pipeline.log"

    monkeypatch.setenv("PIPELINE_MODEL_PATH", str(model_path))
    monkeypatch.setenv("PIPELINE_REPORT_PATH", str(report_path))
    monkeypatch.setenv("PIPELINE_LOG_PATH", str(log_path))
    monkeypatch.setenv("PIPELINE_RESULTS_DIR", str(tmp_path))

    src_config = importlib.import_module("src.config")
    importlib.reload(src_config)
    importlib.reload(importlib.import_module("src.model_trainer"))
    importlib.reload(importlib.import_module("src.reporter"))
    importlib.reload(importlib.import_module("src.evaluator"))
    run_pipeline = importlib.reload(importlib.import_module("run_pipeline"))

    assert run_pipeline.main() == 0
    assert model_path.exists()
    assert report_path.exists()
    assert log_path.exists()
