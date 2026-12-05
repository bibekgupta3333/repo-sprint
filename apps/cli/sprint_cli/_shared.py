"""Helpers shared by the ingestion CLIs (``ingest`` and ``ingest_local``).

Pure time-window functions plus the sprint/Chroma output writers that both
pipelines run as their final step.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sprint_common.data.formatter import ChromaFormatter
from sprint_common.data.preprocessor import SprintPreprocessor
from sprint_common.paths import DATA_DIR

BANNER = "=" * 60

# Ingestion CLIs write ``<out>/raw``, ``<out>/processed`` and the sprint/document
# JSON files under this directory unless ``--output`` says otherwise.  Absolute,
# so the result does not depend on the current working directory.
DEFAULT_OUTPUT_DIR = str(DATA_DIR)


def parse_iso8601(value: str) -> datetime:
    """Parse an ISO 8601 string and return a timezone-aware datetime (UTC if naive)."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt


def to_github_iso(dt: datetime) -> str:
    """Format a datetime in the UTC timestamp format the GitHub API expects."""
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_time_window(
    since: str | None,
    until: str | None,
    days: int | None,
) -> tuple[str | None, str | None]:
    """Resolve and validate ``--since/--until/--days`` into GitHub ISO strings."""
    since_dt = parse_iso8601(since) if since else None
    until_dt = parse_iso8601(until) if until else None

    if days is not None:
        if days <= 0:
            raise ValueError("--days must be a positive integer")
        if since_dt or until_dt:
            raise ValueError("--days cannot be used together with --since or --until")
        since_dt = datetime.now(UTC) - timedelta(days=days)

    if since_dt and until_dt and since_dt > until_dt:
        raise ValueError("--since must be earlier than or equal to --until")

    return (
        to_github_iso(since_dt) if since_dt else None,
        to_github_iso(until_dt) if until_dt else None,
    )


def _write_json(path: Path, payload: object) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_sprints(repo_data: dict, output_dir: str, owner: str, repo: str, result: dict) -> list:
    """Build sprints from ``repo_data``, write ``<owner>_<repo>_sprints.json``
    and record its path in ``result["sprints_file"]``."""
    sprints = SprintPreprocessor(repo_data).create_sprints()
    sprint_file = Path(output_dir) / f"{owner}_{repo}_sprints.json"
    _write_json(sprint_file, sprints)
    result["sprints_file"] = str(sprint_file)
    return sprints


def save_documents(
    sprints: list, output_dir: str, owner: str, repo: str, result: dict
) -> tuple[list, list]:
    """Write the sprint-aligned and flat Chroma document files.

    Returns ``(sprint_aligned_docs, flat_docs)`` and records both paths in ``result``.
    """
    flat_docs: list = []
    sprint_aligned_docs: list = []
    for sprint in sprints:
        formatter = ChromaFormatter(sprint)
        sprint_aligned_docs.append(formatter.format_documents_by_sprint())
        flat_docs.extend(formatter.format_documents())

    docs_file = Path(output_dir) / f"{owner}_{repo}_documents.json"
    _write_json(docs_file, sprint_aligned_docs)
    result["documents_file"] = str(docs_file)

    chroma_file = Path(output_dir) / f"{owner}_{repo}_chroma_documents.json"
    _write_json(chroma_file, flat_docs)
    result["chroma_documents_file"] = str(chroma_file)
    return sprint_aligned_docs, flat_docs


def language_totals(commit_diffs: list[dict]) -> dict[str, int]:
    """Sum ``language_breakdown`` counts across commit diffs (insertion ordered)."""
    totals: dict[str, int] = {}
    for diff in commit_diffs:
        for lang, count in diff.get("language_breakdown", {}).items():
            totals[lang] = totals.get(lang, 0) + count
    return totals


def print_banner(title: str, *, leading_newline: bool = False) -> None:
    """Print a ``====`` framed step title."""
    print(f"\n{BANNER}" if leading_newline else BANNER)
    print(title)
    print(BANNER)
