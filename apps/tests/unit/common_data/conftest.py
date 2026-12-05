"""Shared in-memory fixtures for the common_data characterization tests."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

GOLDEN_DIR = Path(__file__).parent / "golden"


def canonical(value: Any) -> Any:
    """JSON round-trip so tuples/lists and key order compare like on disk."""
    return json.loads(json.dumps(value, sort_keys=True))


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_golden(name: str) -> Any:
    return json.loads((GOLDEN_DIR / name).read_text(encoding="utf-8"))


def check_golden(name: str, value: Any) -> None:
    """Compare ``value`` with ``golden/<name>.json``.

    Set ``COMMON_DATA_REGEN=1`` to (re)capture the golden file from the current code.
    """
    path = GOLDEN_DIR / f"{name}.json"
    if os.getenv("COMMON_DATA_REGEN") == "1":
        GOLDEN_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        return
    assert canonical(value) == load_golden(path.name)


_REPO_DATA: dict[str, Any] = {
    "owner": "acme",
    "name": "widgets",
    "issues": [
        {
            "number": 1,
            "title": "Crash on start",
            "body": "Stack trace here",
            "state": "open",
            "labels": ["bug"],
            "created_at": "2024-01-01T10:00:00Z",
            "author": {"login": "alice"},
            "age": 4,
        },
        {
            "number": 2,
            "title": "Docs typo",
            "body": "",
            "state": "closed",
            "labels": [],
            "created_at": "2024-01-03T08:00:00Z",
            "author": "bob",
            "age": 1,
        },
        {
            "number": 3,
            "title": "Slow query",
            "body": "p99 is bad",
            "state": "open",
            "labels": ["perf", "db"],
            "created_at": "2024-01-05T12:00:00Z",
            "author": {"login": None},
        },
        {
            "number": 4,
            "title": "Feature request",
            "body": "Add dark mode",
            "state": "open",
            "labels": ["feature"],
            "created_at": "2024-01-20T12:00:00Z",
            "author": "carol",
            "age": 9,
        },
    ],
    "prs": [
        {
            "number": 10,
            "title": "Fix crash",
            "body": "Fixes #1",
            "state": "closed",
            "merged_at": "2024-01-04T00:00:00Z",
            "additions": 120,
            "deletions": 30,
            "created_at": "2024-01-02T09:00:00Z",
            "author": {"login": "alice"},
            "age": 2,
            "commits": [{"sha": "aaaaaaa1111"}],
        },
        {
            "number": 11,
            "title": "Abandoned refactor",
            "body": None,
            "state": "closed",
            "merged_at": None,
            "additions": 400,
            "deletions": 380,
            "created_at": "2024-01-06T09:00:00Z",
            "author": "dave",
            "age": 6,
        },
        {
            "number": 12,
            "title": "WIP",
            "body": "draft",
            "state": "open",
            "merged_at": None,
            "additions": 5,
            "deletions": 0,
            "created_at": "2024-01-07T09:00:00Z",
            "author": "bob",
        },
        {
            "number": 13,
            "title": "Merged via state",
            "body": "ok",
            "state": "merged",
            "additions": 50,
            "deletions": 10,
            "created_at": "2024-01-22T09:00:00Z",
            "author": "carol",
            "age": 3,
        },
    ],
    "commits": [
        {
            "sha": "aaaaaaa1111",
            "message": "fix: crash on start",
            "created_at": "2024-01-02T11:00:00Z",
            "author": {"login": "alice"},
        },
        {
            "sha": "bbbbbbb2222",
            "message": "chore: bump deps",
            "created_at": "2024-01-08T11:00:00Z",
            "author": "bob",
        },
        {
            "sha": "ccccccc3333",
            "message": "feat: dark mode",
            "created_at": "2024-01-21T11:00:00Z",
            "author": {"url": "https://x"},
        },
    ],
    "commit_diffs": [
        {
            "sha": "aaaaaaa1111",
            "created_at": "2024-01-02T11:00:00Z",
            "total_additions": 100,
            "total_deletions": 20,
            "files_changed": 3,
            "language_breakdown": {"Python": 90, "Markdown": 10},
            "file_diffs": [
                {"filename": "app.py", "status": "modified", "additions": 90, "deletions": 20},
                {"filename": "README.md", "additions": 10},
            ],
        },
        {
            "sha": "ccccccc3333",
            "created_at": "2024-01-21T11:00:00Z",
            "total_additions": 40,
            "total_deletions": 5,
            "files_changed": 2,
            "language_breakdown": {"Python": 30, "CSS": 15},
        },
        {
            "sha": "ddddddd4444",
            "created_at": "2024-02-10T11:00:00Z",
            "total_additions": 7,
            "total_deletions": 1,
            "files_changed": 1,
        },
    ],
}


@pytest.fixture
def repo_data() -> dict[str, Any]:
    """Small real-shaped repository payload spanning several sprints."""
    return copy.deepcopy(_REPO_DATA)


@pytest.fixture
def broken_age_repo_data() -> dict[str, Any]:
    """Payload whose issue age is non-numeric, forcing the labeler fallback path."""
    data = copy.deepcopy(_REPO_DATA)
    data["issues"][0]["age"] = "four"
    return data


def real_sprints_fixture() -> list[dict[str, Any]]:
    """Deterministic 'real' sprint records used to drive auto-calibration."""
    sprints = []
    for i in range(24):
        adds = 200 + 137 * i
        dels = 40 + 29 * (i % 7)
        prs = 3 + (i * 5) % 17
        issues = (i * 3) % 11
        sprints.append(
            {
                "sprint_id": f"sprint_{i:03d}",
                "repo": "acme/widgets",
                "metrics": {
                    "total_commits": 4 + (i * 7) % 23,
                    "total_prs": prs,
                    "total_issues": issues,
                    "unique_authors": 1 + i % 6,
                    "total_additions": adds,
                    "total_deletions": dels,
                    "files_changed": 2 + i % 9,
                    "total_code_changes": adds + dels if i % 4 else 0,
                    "avg_pr_size": (adds + dels) // prs,
                    "code_concentration": round(0.3 + (i % 5) * 0.12, 4),
                    "issue_resolution_rate": 1.0 if i % 3 == 0 else round(0.2 + (i % 8) * 0.09, 4),
                    "pr_merge_rate": round(0.4 + (i % 6) * 0.1, 4),
                    "stalled_issues": i % 4,
                    "unreviewed_prs": 0 if i % 3 else i % 5,
                    "commit_frequency": round((4 + (i * 7) % 23) / 13.0, 4),
                },
                "risk_label": {"is_at_risk": i % 5 == 0, "risk_score": 0.1 * (i % 6)},
            }
        )
    return sprints


@pytest.fixture
def real_data_dir(tmp_path: Path) -> Path:
    """A temp data dir holding a real sprints file and a synthetic one (ignored)."""
    (tmp_path / "acme_widgets_sprints.json").write_text(json.dumps(real_sprints_fixture()))
    (tmp_path / "synthetic_sprints.json").write_text(json.dumps([{"bogus": True}]))
    return tmp_path


@pytest.fixture
def golden():
    """``golden(name, value)`` asserts ``value`` matches the captured golden file."""
    return check_golden


@pytest.fixture
def sha():
    """``sha(value)`` returns a stable digest of a JSON-serialisable value."""
    return digest
