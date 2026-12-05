"""Read-only access to sprint JSON files in the data directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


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
        with open(file_path) as f:
            return json.load(f)
