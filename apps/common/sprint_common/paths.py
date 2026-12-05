"""Project-wide filesystem locations.

Code lives under ``apps/<app>/``; runtime data (``data/``, ``chroma_db/``,
``artifacts/``) stays at the repository root. Everything resolves from here so
moving a module never changes where it reads or writes.
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_project_root(start: Path) -> Path:
    override = os.getenv("REPO_SPRINT_ROOT")
    if override:
        return Path(override).resolve()
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "apps").is_dir():
            return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = _find_project_root(Path(__file__).resolve())
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPOS_DIR = PROJECT_ROOT / "repos"

APP_SOURCE_DIRS = tuple(
    PROJECT_ROOT / "apps" / name
    for name in ("common", "agents", "frontend", "cli", "agent-evaluations")
)


def subprocess_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for child Python processes so ``python -m sprint_*`` resolves
    even when the project is not pip-installed."""
    env = dict(os.environ if base is None else base)
    extra = os.pathsep.join(str(p) for p in APP_SOURCE_DIRS)
    env["PYTHONPATH"] = extra + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env
