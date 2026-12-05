"""Where the agent pipeline writes at runtime.

Everything resolves from :mod:`sprint_common.paths` (never the working
directory), so ``python -m sprint_cli.agent_cli`` behaves the same from any
folder. ``REPO_SPRINT_ARTIFACTS_DIR`` redirects artifacts (run metrics) and the
GitHub cache, e.g. to a scratch directory; the frontend honours the same
variable.
"""

from __future__ import annotations

import os
from pathlib import Path

from sprint_common.paths import ARTIFACTS_DIR, CHROMA_DIR, PROJECT_ROOT

ARTIFACTS_DIR_ENV_VAR = "REPO_SPRINT_ARTIFACTS_DIR"


def _override() -> Path | None:
    raw = os.getenv(ARTIFACTS_DIR_ENV_VAR, "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def artifacts_dir(override: str | Path | None = None) -> Path:
    """``override`` if given, else ``$REPO_SPRINT_ARTIFACTS_DIR``, else ``<project>/artifacts``."""
    if override:
        return Path(override).expanduser().resolve()
    return _override() or ARTIFACTS_DIR


def runs_dir(override: str | Path | None = None) -> Path:
    """Directory for per-run metrics JSON (``<artifacts>/runs``)."""
    return artifacts_dir(override) / "runs"


def github_cache_dir() -> Path:
    """GitHub response cache: ``<artifacts override>/.cache/github`` or ``<project>/.cache/github``."""
    base = _override()
    return (base / ".cache" if base else PROJECT_ROOT / ".cache") / "github"


def chroma_dir() -> Path:
    """The project's ChromaDB store (only read by the agent pipeline)."""
    return CHROMA_DIR
