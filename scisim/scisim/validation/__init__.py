"""Scientific validation: every model checked against something it did not produce itself."""

from .registry import CHECKS, Check, Outcome, run_checks, write_report

__all__ = ["CHECKS", "Check", "Outcome", "run_checks", "write_report"]
