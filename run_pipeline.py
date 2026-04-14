"""
run_pipeline.py — Pipeline entrypoint.

Orchestrates DataLoader → ModelTrainer → Evaluator → Reporter
using multithreading for parallel pre-processing and logging.
"""

import logging
import sys
import threading
from src import DataLoader, ModelTrainer, Evaluator, Reporter
from src.config import (
    get_test_size,
    get_random_state,
    get_n_estimators,
    get_accuracy_threshold,
)

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("pipeline")


# ── Thread-safe result store ─────────────────────────────────────────────────
_results = {}
_lock = threading.Lock()


def _load_data(loader: DataLoader) -> None:
    """Run in a thread — load and split data, store result."""
    splits = loader.load().split()
    with _lock:
        _results["splits"] = splits
        _results["data_meta"] = loader.get_metadata()
    logger.info("[thread] Data loading complete.")


def _init_reporter(reporter: Reporter) -> None:
    """Run in a thread — pre-configure reporter while data loads."""
    reporter.log("pipeline_config", {"entrypoint": "run_pipeline.py", "version": "1.0.0"})
    logger.info("[thread] Reporter initialised.")


def main() -> int:
    """
    Main pipeline execution.
    Returns 0 on success, 1 on failure (used by CI/CD exit code check).
    """
    logger.info("=== ML Automation Pipeline starting ===")

    reporter = Reporter()
    loader = DataLoader(test_size=get_test_size(), random_state=get_random_state())

    # ── Stage 1: parallel data loading + reporter init ────────────────────
    t1 = threading.Thread(target=_load_data, args=(loader,), name="data-loader")
    t2 = threading.Thread(target=_init_reporter, args=(reporter,), name="reporter-init")
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    X_train, X_test, y_train, y_test = _results["splits"]
    reporter.log("data", _results["data_meta"])

    # ── Stage 2: Training ─────────────────────────────────────────────────
    trainer = ModelTrainer(
        n_estimators=get_n_estimators(),
        random_state=get_random_state(),
    )
    trainer.train(X_train, y_train)
    trainer.save()
    reporter.log("training", trainer.get_metadata())

    # ── Stage 3: Evaluation ───────────────────────────────────────────────
    evaluator = Evaluator(threshold=get_accuracy_threshold())
    evaluator.score(trainer.model, X_test, y_test)
    reporter.log("evaluation", evaluator.metrics())

    # ── Stage 4: Report + CI gate ─────────────────────────────────────────
    try:
        evaluator.assert_threshold()
        reporter.set_status("success")
        reporter.export()
        logger.info("=== Pipeline completed successfully ===")
        return 0
    except ValueError as e:
        logger.error(f"Pipeline failed quality gate: {e}")
        reporter.set_status("failed")
        reporter.export()
        return 1


if __name__ == "__main__":
    sys.exit(main())
