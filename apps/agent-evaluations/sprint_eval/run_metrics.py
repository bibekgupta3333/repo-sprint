"""Keep orchestrator run-metrics artifacts inside an evaluation's own output dir.

``MasterOrchestrator.invoke`` persists every run through
``sprint_agents.metrics_logger.persist_run_metrics``, whose default output dir
is the cwd-relative ``artifacts/runs``. Evaluations must not write there (and
must not mix their runs with unrelated production runs), so they wrap the
orchestrator calls in :func:`redirect_run_metrics`.
"""

from __future__ import annotations

import functools
import glob
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock


@contextmanager
def redirect_run_metrics(runs_dir: Path) -> Iterator[Path]:
    """Within the block, orchestrator run metrics are written to ``runs_dir``."""
    import sprint_agents.orchestrator as orchestrator_module
    from sprint_agents.metrics_logger import persist_run_metrics

    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    patched = functools.partial(persist_run_metrics, output_dir=str(runs_dir))
    with mock.patch.object(orchestrator_module, "persist_run_metrics", patched):
        yield runs_dir


def read_run_metrics(paths: list[str | Path]) -> list[dict[str, Any]]:
    """Load run-metrics JSON payloads, skipping unreadable files."""
    runs = []
    for p in paths:
        try:
            with open(p) as f:
                runs.append(json.load(f))
        except (OSError, json.JSONDecodeError):
            continue
    return runs


def glob_run_metrics(runs_dir: Path) -> list[str]:
    """Sorted ``run_metrics_*.json`` paths directly under ``runs_dir``."""
    return sorted(glob.glob(str(Path(runs_dir) / "run_metrics_*.json")))
