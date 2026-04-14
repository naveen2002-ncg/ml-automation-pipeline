"""
Centralized runtime configuration for the ML pipeline.
"""

import os


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def get_test_size() -> float:
    return _env_float("PIPELINE_TEST_SIZE", 0.2)


def get_random_state() -> int:
    return _env_int("PIPELINE_RANDOM_STATE", 42)


def get_n_estimators() -> int:
    return _env_int("PIPELINE_N_ESTIMATORS", 100)


def get_accuracy_threshold() -> float:
    return _env_float("PIPELINE_ACCURACY_THRESHOLD", 0.85)


def get_results_dir() -> str:
    return os.getenv("PIPELINE_RESULTS_DIR", "results")


def get_model_path() -> str:
    return os.getenv("PIPELINE_MODEL_PATH", os.path.join(get_results_dir(), "model.pkl"))


def get_report_path() -> str:
    return os.getenv("PIPELINE_REPORT_PATH", os.path.join(get_results_dir(), "report.json"))


def get_log_path() -> str:
    return os.getenv("PIPELINE_LOG_PATH", os.path.join(get_results_dir(), "pipeline.log"))
