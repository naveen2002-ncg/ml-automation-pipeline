"""
Reporter: Aggregates pipeline results and writes structured logs and JSON reports.
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional
from .config import get_report_path, get_log_path

logger = logging.getLogger(__name__)

class Reporter:
    """
    Collects metadata from all pipeline stages and produces a
    structured JSON report + human-readable log entry per run.
    """

    def __init__(self, report_path: Optional[str] = None):
        self.report_path = report_path or get_report_path()
        self._report: dict = {
            "run_timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "pending",
        }

    def log(self, section: str, data: dict) -> "Reporter":
        """Append a section (e.g. 'data', 'training', 'evaluation') to the report."""
        self._report[section] = data
        logger.info(f"Report section '{section}' recorded.")
        return self

    def set_status(self, status: str) -> "Reporter":
        """Set final run status: 'success' or 'failed'."""
        assert status in ("success", "failed"), "Status must be 'success' or 'failed'."
        self._report["status"] = status
        return self

    def export(self) -> str:
        """Write the final report to disk as JSON and append a log entry."""
        os.makedirs(os.path.dirname(self.report_path), exist_ok=True)

        # Write JSON report
        with open(self.report_path, "w") as f:
            json.dump(self._report, f, indent=2)
        logger.info(f"Report written to {self.report_path}.")

        # Append a one-line summary to pipeline.log
        summary = (
            f"[{self._report['run_timestamp']}] "
            f"status={self._report['status']} "
            f"accuracy={self._report.get('evaluation', {}).get('accuracy', 'N/A')} "
            f"training_time={self._report.get('training', {}).get('training_time_seconds', 'N/A')}s"
        )
        log_path = get_log_path()
        with open(log_path, "a") as f:
            f.write(summary + "\n")
        logger.info(f"Pipeline log updated: {log_path}")

        print("\n" + "=" * 55)
        print("  PIPELINE REPORT SUMMARY")
        print("=" * 55)
        print(f"  Status    : {self._report['status'].upper()}")
        print(f"  Accuracy  : {self._report.get('evaluation', {}).get('accuracy', 'N/A')}")
        print(f"  F1 (macro): {self._report.get('evaluation', {}).get('f1_macro', 'N/A')}")
        print(f"  Train time: {self._report.get('training', {}).get('training_time_seconds', 'N/A')}s")
        print(f"  Report    : {self.report_path}")
        print("=" * 55 + "\n")

        return self.report_path

    def get_report(self) -> dict:
        return self._report
