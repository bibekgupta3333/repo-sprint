"""Read-only access to sprint JSON files in the data directory."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SPRINT_FILE_SUFFIX = "_sprints.json"


class InvalidSprintFileError(ValueError):
    """A sprint file exists but is not valid UTF-8 JSON."""


class SprintDataFiles:
    """Lists and loads ``*_sprints*.json`` files from one directory."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def list_files(self) -> list[str]:
        """Return ``data/<name>`` entries, sorted."""
        files = sorted(self.data_dir.glob("*_sprints*.json"))
        return [f"data/{f.name}" for f in files]

    def resolve(self, filename: str) -> tuple[str, Path]:
        """Map a user-supplied name to a file inside the data dir (basename only)."""
        safe_name = Path(filename).name
        return safe_name, self.data_dir / safe_name

    @staticmethod
    def load(file_path: Path) -> Any:
        """Parse a JSON file; raise :class:`InvalidSprintFileError` if it is not JSON."""
        try:
            with open(file_path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise InvalidSprintFileError(
                f"{Path(file_path).name} is not valid JSON: {exc}"
            ) from exc

    def find_repo_file(self, repository: str) -> Path | None:
        """``<owner>_<repo>_sprints.json`` for ``owner/repo`` (case-insensitive), if present."""
        parts = [p for p in repository.strip().strip("/").split("/") if p]
        if len(parts) < 2:
            return None
        wanted = f"{parts[-2]}_{parts[-1]}{SPRINT_FILE_SUFFIX}".lower()
        for candidate in self.data_dir.glob(f"*{SPRINT_FILE_SUFFIX}"):
            if candidate.name.lower() == wanted and candidate.is_file():
                return candidate
        return None

    def load_latest_sprint(self, repository: str) -> tuple[Path, dict[str, Any]] | None:
        """Newest sprint (by ``end_date``) from the repo's local sprint file, or None."""
        path = self.find_repo_file(repository)
        if path is None:
            return None
        return path, latest_sprint(self.load(path))


def latest_sprint(sprint_data: Any) -> dict[str, Any]:
    """Pick the sprint with the latest ``end_date`` from a list (or return the dict)."""
    if isinstance(sprint_data, dict):
        return sprint_data
    sprints = (
        [s for s in sprint_data or [] if isinstance(s, dict)]
        if isinstance(sprint_data, list)
        else []
    )
    if not sprints:
        return {}
    return max(sprints, key=lambda s: _end_timestamp(s.get("end_date")))


def _end_timestamp(value: Any) -> float:
    """POSIX timestamp of an ISO ``end_date`` (naive = UTC); unparsable sorts first."""
    if not isinstance(value, str) or not value:
        return float("-inf")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return float("-inf")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()
