"""Preprocess GitHub data into 2-week sprints.

Pure helpers handle date parsing, sprint-window assignment, grouping and diff
lookup; ``SprintPreprocessor`` wires them together for one repository.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, TypedDict

from .features import FeatureExtractor, RiskLabeler, is_merged_pr, merge_language_breakdowns

logger = logging.getLogger(__name__)

SPRINT_LENGTH_DAYS = 14

_EMPTY_RISK_LABEL: dict[str, Any] = {
    "risk_score": 0,
    "is_at_risk": False,
    "risk_factors": [],
    "blocker_indicators": [],
}


class SprintData(TypedDict):
    """Sprint data structure."""

    sprint_id: str
    start_date: str
    end_date: str
    repo: str
    issues: list
    prs: list
    commits: list
    metrics: dict


# ------------------------------------------------------------------ #
#  Pure helpers                                                       #
# ------------------------------------------------------------------ #


def parse_item_date(item: dict, date_field: str = "created_at") -> datetime:
    """Parse an item's ISO-8601 timestamp (``Z`` suffix allowed)."""
    date_str = item.get(date_field, item.get("created_at", ""))
    return datetime.fromisoformat(date_str.replace("Z", "+00:00"))


def build_sprint_windows(all_dates: set[date]) -> dict[str, tuple[date, date]]:
    """Consecutive 14-day windows ``sprint_NNN -> (first_day, last_day)`` covering
    every date, starting at the earliest one."""
    min_date = min(all_dates)
    max_date = max(all_dates)
    windows: dict[str, tuple[date, date]] = {}
    current = min_date
    sprint_num = 0
    while current <= max_date:
        sprint_end = current + timedelta(days=SPRINT_LENGTH_DAYS - 1)
        windows[f"sprint_{sprint_num:03d}"] = (current, sprint_end)
        current = sprint_end + timedelta(days=1)
        sprint_num += 1
    return windows


def build_sprint_mapping(all_dates: set[date]) -> dict[date, str]:
    """Assign every date to a consecutive 14-day window ``sprint_NNN``
    starting at the earliest date."""
    first = min(all_dates)
    return {d: f"sprint_{(d - first).days // SPRINT_LENGTH_DAYS:03d}" for d in all_dates}


def window_bounds(first_day: date, last_day: date) -> tuple[str, str]:
    """ISO-8601 UTC timestamps spanning a sprint window (start of first day to
    end of last day)."""
    start = datetime.combine(first_day, time.min, tzinfo=UTC)
    end = datetime.combine(last_day, time(23, 59, 59), tzinfo=UTC)
    return start.isoformat(), end.isoformat()


def group_by_sprint(items: Iterable[dict], sprint_mapping: dict[date, str]) -> dict[str, list]:
    """Bucket items by the sprint of their ``created_at`` date; unmapped dates are dropped."""
    sprints: dict[str, list] = defaultdict(list)
    for item in items:
        sprint_id = sprint_mapping.get(parse_item_date(item).date())
        if sprint_id:
            sprints[sprint_id].append(item)
    return sprints


def build_sha_index(commit_diffs: Iterable[dict]) -> dict[str, dict]:
    """Map both full and 7-char short SHA to the commit diff."""
    sha_to_diff: dict[str, dict] = {}
    for diff in commit_diffs:
        sha = diff.get("sha", "") or ""
        sha_to_diff[sha] = diff
        sha_to_diff[sha[:7]] = diff
    return sha_to_diff


def attach_diff(commit: dict, sha_to_diff: dict[str, dict]) -> None:
    """Set ``commit["diff"]`` from the index unless ingest already provided one (mutates)."""
    if commit.get("diff") is None:
        key = (commit.get("sha") or "")[:7]
        commit["diff"] = sha_to_diff.get(key) or sha_to_diff.get(commit.get("sha", ""))


def base_sprint_metrics(issues: list, prs: list, commits: list, commit_diffs: list) -> dict:
    """Count/churn metrics computed directly by the preprocessor."""
    return {
        "total_issues": len(issues),
        "total_prs": len(prs),
        "total_commits": len(commits),
        "closed_issues": len([i for i in issues if i["state"] == "closed"]),
        "merged_prs": len([p for p in prs if is_merged_pr(p)]),
        "code_changes": sum(p.get("additions", 0) + p.get("deletions", 0) for p in prs),
        "total_additions": sum(d.get("total_additions", 0) for d in commit_diffs),
        "total_deletions": sum(d.get("total_deletions", 0) for d in commit_diffs),
        "files_changed": sum(d.get("files_changed", 0) for d in commit_diffs),
        "language_breakdown": merge_language_breakdowns(commit_diffs),
    }


# ------------------------------------------------------------------ #
#  Preprocessor                                                       #
# ------------------------------------------------------------------ #


class SprintPreprocessor:
    """Preprocess repository data into 2-week sprints."""

    def __init__(self, repo_data: dict):
        self.repo = f"{repo_data['owner']}/{repo_data['name']}"
        self.issues = repo_data["issues"]
        self.prs = repo_data["prs"]
        self.commits = repo_data["commits"]
        self.commit_diffs = repo_data.get("commit_diffs", [])

    def create_sprints(self) -> list[SprintData]:
        """Create synthetic 2-week sprints."""
        if not self.issues and not self.prs and not self.commits:
            return []

        all_dates = {parse_item_date(item).date() for item in self.issues + self.prs + self.commits}
        if not all_dates:
            return []

        mapping = build_sprint_mapping(all_dates)
        windows = build_sprint_windows(all_dates)
        issue_sprints = group_by_sprint(self.issues, mapping)
        pr_sprints = group_by_sprint(self.prs, mapping)
        commit_sprints = group_by_sprint(self.commits, mapping)
        diff_sprints = group_by_sprint(self.commit_diffs, mapping)
        sha_to_diff = build_sha_index(self.commit_diffs)

        sprint_ids = set(issue_sprints) | set(pr_sprints) | set(commit_sprints) | set(diff_sprints)
        return [
            self._build_sprint(
                sprint_id,
                issue_sprints.get(sprint_id, []),
                pr_sprints.get(sprint_id, []),
                commit_sprints.get(sprint_id, []),
                diff_sprints.get(sprint_id, []),
                sha_to_diff,
                windows[sprint_id],
            )
            for sprint_id in sorted(sprint_ids)
        ]

    def _build_sprint(
        self,
        sprint_id: str,
        issues: list,
        prs: list,
        commits: list,
        commit_diffs: list,
        sha_to_diff: dict[str, dict],
        window: tuple[date, date],
    ) -> dict:
        # Enrich branch commits and PR commits with their diff (mutates the items).
        for commit in commits:
            attach_diff(commit, sha_to_diff)
        for pr in prs:
            for pr_commit in pr.get("commits") or []:
                attach_diff(pr_commit, sha_to_diff)

        # The sprint spans its whole 14-day window, not the first item's timestamp
        # (items arrive newest-first from git, which pushed end_date into the future).
        start_date, end_date = window_bounds(*window)

        sprint = {
            "sprint_id": sprint_id,
            "start_date": start_date,
            "end_date": end_date,
            "repo": self.repo,
            "issues": issues,
            "prs": prs,
            "commits": commits,
            "commit_diffs": commit_diffs,
            "metrics": base_sprint_metrics(issues, prs, commits, commit_diffs),
        }
        sprint["risk_label"] = self._label(sprint)
        return sprint

    def _label(self, sprint: dict) -> dict:
        """Merge the full feature set into ``sprint["metrics"]`` and return the risk label.

        Any extractor error falls back to an all-clear label (behaviour preserved).
        """
        try:
            owner, name = self.repo.split("/")[0], self.repo.split("/")[1]
            computed = FeatureExtractor({"owner": owner, "name": name}, sprint).extract_metrics()
            sprint["metrics"].update(computed)
            return RiskLabeler.label_sprint(computed)
        except Exception:
            logger.debug("Feature extraction failed for %s", sprint["sprint_id"], exc_info=True)
            return dict(_EMPTY_RISK_LABEL, risk_factors=[], blocker_indicators=[])
