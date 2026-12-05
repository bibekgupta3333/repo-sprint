"""Per-organisation inference history persisted as JSON files."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from sprint_agents.tools import sanitize_result_payload

from ..payloads import build_result_summary, entry_summary, org_slug
from ..settings import MAX_ORG_RUNS

logger = logging.getLogger(__name__)


class InferenceHistoryStore:
    """Reads and appends run entries in ``<directory>/<org_slug>.json``."""

    def __init__(self, directory: Path, max_runs: int = MAX_ORG_RUNS) -> None:
        self.directory = Path(directory)
        self.max_runs = max_runs

    def path_for(self, org: str) -> Path:
        return self.directory / f"{org_slug(org)}.json"

    def load(self, org: str) -> dict[str, Any] | None:
        """Return the stored history dict for ``org`` or None if missing/unreadable."""
        history_path = self.path_for(org)
        if not history_path.exists():
            return None

        try:
            with history_path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning("Failed to read org history %s: %s", history_path, exc)
            return None

        if not isinstance(payload, dict):
            return None

        return payload

    def persist(
        self,
        *,
        organization: str,
        repositories: list[str],
        eval_mode: str,
        source: str,
        result_json: dict[str, Any],
    ) -> dict[str, Any]:
        """Append a run entry (keeping the newest ``max_runs``) and return it."""
        self.directory.mkdir(parents=True, exist_ok=True)
        sanitized_result = sanitize_result_payload(result_json)

        now = datetime.now().isoformat()
        run_id = datetime.now().strftime("%Y%m%d%H%M%S%f")
        entry = {
            "run_id": run_id,
            "created_at": now,
            "organization": organization,
            "repositories": repositories,
            "source": source,
            "eval_mode": eval_mode,
            "summary": build_result_summary(sanitized_result),
            "result": sanitized_result,
        }

        history = self.load(organization)
        if history is None:
            history = {
                "organization": organization,
                "slug": org_slug(organization),
                "updated_at": now,
                "runs": [],
            }

        runs = history.get("runs", [])
        if not isinstance(runs, list):
            runs = []

        runs.append(entry)
        history["organization"] = organization
        history["slug"] = org_slug(organization)
        history["updated_at"] = now
        history["runs"] = runs[-self.max_runs :]

        with self.path_for(organization).open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=True)

        return entry

    def collect_index(self) -> list[dict[str, Any]]:
        """One summary row per stored organisation, newest first."""
        if not self.directory.exists():
            return []

        org_index: list[dict[str, Any]] = []
        for history_path in sorted(self.directory.glob("*.json")):
            try:
                with history_path.open("r", encoding="utf-8") as f:
                    history = json.load(f)
            except Exception as exc:
                logger.warning("Skipping unreadable org history %s: %s", history_path, exc)
                continue

            if not isinstance(history, dict):
                continue

            org_index.append(_index_row(history, history_path.stem))

        org_index.sort(key=lambda item: item.get("latest_timestamp") or "", reverse=True)
        return org_index


def _index_row(history: dict[str, Any], stem: str) -> dict[str, Any]:
    runs = history.get("runs", [])
    if not isinstance(runs, list):
        runs = []

    latest = runs[-1] if runs else {}
    if not isinstance(latest, dict):
        latest = {}

    return {
        "organization": history.get("organization", stem),
        "slug": history.get("slug", stem),
        "run_count": len(runs),
        "latest_timestamp": latest.get("created_at"),
        "latest_run_id": latest.get("run_id"),
        "latest_summary": entry_summary(latest),
    }
