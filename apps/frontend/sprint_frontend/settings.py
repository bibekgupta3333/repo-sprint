"""Configuration for the Sprint Intelligence web app."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from sprint_common.paths import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT

STATIC_DIR = Path(__file__).resolve().parent / "static"
INFERENCE_HISTORY_DIR = ARTIFACTS_DIR / "inference_history"
MAX_ORG_RUNS = 50
PIPELINE_TIMEOUT_SECONDS = 60 * 60
PIPELINE_OUTPUT_LIMIT = 200_000
MAX_ORG_PIPELINE_JOBS = 25


@dataclass(frozen=True)
class FrontendSettings:
    """Filesystem locations and limits used by the web app's services."""

    static_dir: Path = field(default=STATIC_DIR)
    data_dir: Path = field(default=DATA_DIR)
    inference_history_dir: Path = field(default=INFERENCE_HISTORY_DIR)
    project_root: Path = field(default=PROJECT_ROOT)
    max_org_runs: int = MAX_ORG_RUNS
    pipeline_timeout_seconds: int = PIPELINE_TIMEOUT_SECONDS
    pipeline_output_limit: int = PIPELINE_OUTPUT_LIMIT
    max_org_pipeline_jobs: int = MAX_ORG_PIPELINE_JOBS
