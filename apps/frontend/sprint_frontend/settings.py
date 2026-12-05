"""Configuration for the Sprint Intelligence web app."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from sprint_common.paths import ARTIFACTS_DIR, DATA_DIR, PROJECT_ROOT

STATIC_DIR = Path(__file__).resolve().parent / "static"
ARTIFACTS_DIR_ENV_VAR = "REPO_SPRINT_ARTIFACTS_DIR"
INFERENCE_HISTORY_DIR = ARTIFACTS_DIR / "inference_history"
MAX_ORG_RUNS = 50
PIPELINE_TIMEOUT_SECONDS = 60 * 60
PIPELINE_OUTPUT_LIMIT = 200_000
MAX_ORG_PIPELINE_JOBS = 25


def resolve_artifacts_dir() -> Path:
    """``$REPO_SPRINT_ARTIFACTS_DIR`` if set, else ``<project>/artifacts``."""
    override = os.getenv(ARTIFACTS_DIR_ENV_VAR, "").strip()
    return Path(override).expanduser().resolve() if override else ARTIFACTS_DIR


def default_inference_history_dir() -> Path:
    return resolve_artifacts_dir() / "inference_history"


@dataclass(frozen=True)
class FrontendSettings:
    """Filesystem locations and limits used by the web app's services."""

    static_dir: Path = field(default=STATIC_DIR)
    data_dir: Path = field(default=DATA_DIR)
    inference_history_dir: Path = field(default_factory=default_inference_history_dir)
    project_root: Path = field(default=PROJECT_ROOT)
    max_org_runs: int = MAX_ORG_RUNS
    pipeline_timeout_seconds: int = PIPELINE_TIMEOUT_SECONDS
    pipeline_output_limit: int = PIPELINE_OUTPUT_LIMIT
    max_org_pipeline_jobs: int = MAX_ORG_PIPELINE_JOBS
