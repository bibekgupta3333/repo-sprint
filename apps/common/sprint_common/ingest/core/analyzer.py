"""Core analyzer module: summary statistics over a raw ``<owner>_<repo>.json`` file."""

from __future__ import annotations

import json


class Analyzer:
    """Analyze raw repository data and print a human-readable summary."""

    def __init__(self, repo_file: str):
        """Load repository data."""
        with open(repo_file, encoding="utf-8") as f:
            self.data = json.load(f)

    @property
    def _prs(self) -> list[dict]:
        return self.data.get("prs", self.data.get("pull_requests", []))

    def repo_info(self) -> dict:
        """Get repository metadata."""
        return {
            "name": f"{self.data['owner']}/{self.data['name']}",
            "url": self.data["url"],
            "language": self.data.get("language"),
            "stars": self.data["stars"],
            "forks": self.data["forks"],
            "description": (self.data.get("description") or "N/A")[:100],
        }

    def issue_stats(self) -> dict:
        """Get issue statistics."""
        issues = self.data["issues"]
        return {
            "total": len(issues),
            "open": sum(1 for i in issues if i["state"] == "open"),
            "closed": sum(1 for i in issues if i["state"] == "closed"),
        }

    def pr_stats(self) -> dict:
        """Get PR statistics."""
        prs = self._prs
        return {
            "total": len(prs),
            "merged": sum(1 for p in prs if p["state"] == "merged"),
            "open": sum(1 for p in prs if p["state"] == "open"),
            "closed": sum(1 for p in prs if p["state"] == "closed"),
            "total_additions": sum(p.get("additions", 0) for p in prs),
            "total_deletions": sum(p.get("deletions", 0) for p in prs),
        }

    def commit_stats(self) -> dict:
        """Get commit statistics."""
        commits = self.data["commits"]
        authors = {c["author"]["login"] for c in commits}
        return {"total": len(commits), "unique_authors": len(authors)}

    def analyze(self) -> None:
        """Print full analysis."""
        print(f"\n{'=' * 60}")
        print(f"Repository: {self.data['owner']}/{self.data['name']}")
        print(f"{'=' * 60}")

        for key, val in self.repo_info().items():
            print(f"{key:15}: {val}")

        for title, stats in (
            ("Issues", self.issue_stats()),
            ("Pull Requests", self.pr_stats()),
            ("Commits", self.commit_stats()),
        ):
            print(f"\n{title}:")
            for key, val in stats.items():
                print(f"  {key:15}: {val}")

        print(f"\n{'=' * 60}\n")
