"""Core processor module: flatten a raw repo JSON into per-item features."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def _parse_ts(value: str) -> datetime:
    """Parse a GitHub ISO timestamp (``Z`` suffix allowed)."""
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _days_open(created_at: str, ended_at: str | None) -> int:
    """Whole days from ``created_at`` to ``ended_at`` (or to now, if not ended)."""
    created = _parse_ts(created_at)
    if ended_at:
        return (_parse_ts(ended_at) - created).days
    return (datetime.now(created.tzinfo) - created).days


def _activity_counter() -> defaultdict:
    return defaultdict(lambda: {"issues": 0, "prs": 0, "commits": 0})


class Processor:
    """Process raw GitHub data into issue/PR features, a timeline and contributors."""

    def __init__(self, repo_file: str):
        """Load raw repository data."""
        with open(repo_file, encoding="utf-8") as f:
            self.data = json.load(f)
        self.repo_name = f"{self.data['owner']}/{self.data['name']}"

    @property
    def _prs(self) -> list[dict]:
        return self.data.get("prs", self.data.get("pull_requests", []))

    def extract_issues(self) -> list[dict]:
        """Extract issue features (``days_open`` runs to ``closed_at`` or now)."""
        return [
            {
                "repo": self.repo_name,
                "type": "issue",
                "number": issue["number"],
                "title": issue["title"],
                "state": issue["state"],
                "author": issue["author"]["login"],
                "labels": issue["labels"],
                "created_at": issue["created_at"],
                "days_open": _days_open(issue["created_at"], issue["closed_at"]),
                "has_body": bool(issue.get("body")),
                "url": issue["url"],
            }
            for issue in self.data["issues"]
        ]

    def extract_prs(self) -> list[dict]:
        """Extract PR features (``days_open`` runs to ``merged_at`` or now)."""
        return [
            {
                "repo": self.repo_name,
                "type": "pr",
                "number": pr["number"],
                "title": pr["title"],
                "state": pr["state"],
                "author": pr["author"]["login"],
                "labels": pr["labels"],
                "created_at": pr["created_at"],
                "days_open": _days_open(pr["created_at"], pr["merged_at"]),
                "additions": pr["additions"],
                "deletions": pr["deletions"],
                "has_body": bool(pr.get("body")),
                "url": pr["url"],
            }
            for pr in self._prs
        ]

    def extract_timeline(self) -> dict:
        """Extract activity timeline keyed by ``YYYY-MM-DD``."""
        timeline = _activity_counter()
        for issue in self.data["issues"]:
            timeline[issue["created_at"][:10]]["issues"] += 1
        for pr in self._prs:
            timeline[pr["created_at"][:10]]["prs"] += 1
        for commit in self.data["commits"]:
            timeline[commit["created_at"][:10]]["commits"] += 1
        return dict(sorted(timeline.items()))

    def extract_contributors(self) -> dict:
        """Extract contributor stats keyed by login."""
        contributors = _activity_counter()
        for issue in self.data["issues"]:
            contributors[issue["author"]["login"]]["issues"] += 1
        for pr in self._prs:
            contributors[pr["author"]["login"]]["prs"] += 1
        for commit in self.data["commits"]:
            contributors[commit["author"]["login"]]["commits"] += 1
        return dict(contributors)

    def process(self) -> dict:
        """Process all features."""
        return {
            "repo": self.repo_name,
            "metadata": {
                "stars": self.data["stars"],
                "forks": self.data["forks"],
                "language": self.data.get("language"),
                "description": self.data.get("description"),
            },
            "issues": self.extract_issues(),
            "prs": self.extract_prs(),
            "timeline": self.extract_timeline(),
            "contributors": self.extract_contributors(),
        }

    @staticmethod
    def save(processed_data: dict, output_dir: str = "data/processed") -> str:
        """Save processed data to ``<output_dir>/<owner>_<repo>_processed.json``."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        repo = processed_data["repo"].replace("/", "_")
        filename = f"{output_dir}/{repo}_processed.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(processed_data, f, indent=2)
        return filename
