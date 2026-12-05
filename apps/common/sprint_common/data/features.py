"""
Feature extraction from sprint data.

Computes 25 metrics per sprint for risk classification.
Grouped into: temporal (3), activity (9), code (6), risk (4), team (2),
plus a ``language_breakdown`` dict.

The metric math lives in pure module-level functions
(``temporal_metrics``, ``activity_metrics``, ``code_metrics``,
``risk_indicators``, ``team_metrics``, ``extract_sprint_metrics`` and
``label_sprint_risk``). ``FeatureExtractor`` and ``RiskLabeler`` are thin
class wrappers kept for the existing public API.

The ``SprintMetrics`` TypedDict is the canonical schema shared by:
  - ``SprintPreprocessor``  (real sprints from git data)
  - ``SyntheticSprintGenerator``  (synthetic training data)
  - ``FeatureExtractor``  (standalone metric computation)
  - ``RiskLabeler``  (binary risk classification)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

SPRINT_DAYS = 13  # sprints are 2 weeks; metrics use a 13-day span


class SprintMetrics(TypedDict):
    """25 metrics per sprint (canonical schema).

    Temporal (3):
        days_span, issue_age_avg, pr_age_avg
    Activity (9):
        total_issues, total_prs, total_commits,
        closed_issues, merged_prs,
        issue_resolution_rate, pr_merge_rate,
        commit_frequency, code_changes
    Code (6):
        total_code_changes, avg_pr_size, code_concentration,
        total_additions, total_deletions, files_changed
    Risk (4):
        stalled_issues, unreviewed_prs, abandoned_prs,
        long_open_issues
    Team (2):
        unique_authors, author_participation
    Other:
        language_breakdown (dict)
    """

    # Temporal
    days_span: int
    issue_age_avg: float
    pr_age_avg: float
    # Activity
    total_issues: int
    total_prs: int
    total_commits: int
    closed_issues: int
    merged_prs: int
    issue_resolution_rate: float
    pr_merge_rate: float
    commit_frequency: float
    code_changes: int
    # Code
    total_code_changes: int
    avg_pr_size: int
    code_concentration: float
    total_additions: int
    total_deletions: int
    files_changed: int
    # Risk
    stalled_issues: int
    unreviewed_prs: int
    abandoned_prs: int
    long_open_issues: int
    # Team
    unique_authors: int
    author_participation: float
    # Other
    language_breakdown: dict


Items = Sequence[Mapping[str, Any]]


# ------------------------------------------------------------------ #
#  Small pure helpers                                                 #
# ------------------------------------------------------------------ #


def author_login(author: object) -> str:
    """Normalize a GitHub user field (dict from the API, or a string)."""
    if author is None:
        return "unknown"
    if isinstance(author, dict):
        return author.get("login") or "unknown"
    return str(author)


_author_login = author_login  # backward-compatible private alias


def average_age(items: Items) -> float:
    """Average ``age`` (days since creation) over items that carry one."""
    if not items:
        return 0
    ages = [item.get("age", 0) for item in items if "age" in item]
    return sum(ages) / len(ages) if ages else 0


def is_merged_pr(pr: Mapping[str, Any]) -> bool:
    """A PR counts as merged if its state is ``merged`` or it has ``merged_at``."""
    return pr.get("state") == "merged" or pr.get("merged_at") is not None


def pr_churn(prs: Items) -> int:
    """Sum of additions + deletions over PRs."""
    return sum(p.get("additions", 0) + p.get("deletions", 0) for p in prs)


def merge_language_breakdowns(commit_diffs: Items) -> dict[str, int]:
    """Sum per-language line counts across commit diffs (first-seen key order)."""
    breakdown: dict[str, int] = {}
    for diff in commit_diffs:
        for lang, count in diff.get("language_breakdown", {}).items():
            breakdown[lang] = breakdown.get(lang, 0) + count
    return breakdown


def _top_two_concentration(prs: Items, total_changes: int) -> float:
    """Share of all PR churn held by the two largest PRs."""
    if not prs:
        return 0
    changes_per_pr = sorted(
        (int(p.get("additions") or 0) + int(p.get("deletions") or 0) for p in prs),
        reverse=True,
    )
    top_2 = sum(changes_per_pr[:2])
    return top_2 / total_changes if total_changes > 0 else 0


def _count_state(items: Items, state: str) -> int:
    return sum(1 for item in items if item.get("state") == state)


# ------------------------------------------------------------------ #
#  Metric groups (pure)                                               #
# ------------------------------------------------------------------ #


def temporal_metrics(issues: Items, prs: Items) -> dict:
    """Days span, issue age, PR age."""
    return {
        "days_span": SPRINT_DAYS,  # Always 2-week sprint
        "issue_age_avg": average_age(issues) if issues else 0,
        "pr_age_avg": average_age(prs) if prs else 0,
    }


def activity_metrics(issues: Items, prs: Items, commits: Items) -> dict:
    """Issue/PR/commit counts and resolution rates."""
    total_issues = len(issues)
    total_prs = len(prs)
    closed_issues = _count_state(issues, "closed")
    merged_prs = sum(1 for p in prs if is_merged_pr(p))
    return {
        "total_issues": total_issues,
        "total_prs": total_prs,
        "total_commits": len(commits),
        "closed_issues": closed_issues,
        "merged_prs": merged_prs,
        "issue_resolution_rate": closed_issues / total_issues if total_issues > 0 else 0,
        "pr_merge_rate": merged_prs / total_prs if total_prs > 0 else 0,
        "commit_frequency": len(commits) / 13.0,
        "code_changes": pr_churn(prs),
    }


def code_metrics(prs: Items, commit_diffs: Items) -> dict:
    """Code churn, PR size, concentration, language breakdown."""
    total_changes = pr_churn(prs)
    avg_size = total_changes / len(prs) if prs else 0
    concentration = _top_two_concentration(prs, total_changes)
    return {
        "total_code_changes": total_changes,
        "avg_pr_size": int(avg_size),
        "code_concentration": min(concentration, 1.0),
        "total_additions": sum(d.get("total_additions", 0) for d in commit_diffs),
        "total_deletions": sum(d.get("total_deletions", 0) for d in commit_diffs),
        "files_changed": sum(d.get("files_changed", 0) for d in commit_diffs),
        "language_breakdown": merge_language_breakdowns(commit_diffs),
    }


def risk_indicators(issues: Items, prs: Items) -> dict:
    """Stalled, unreviewed, abandoned, long-open.

    Known, intentionally preserved quirks (see refactor report):
    ``stalled_issues`` and ``long_open_issues`` are both "open issues", and
    ``abandoned_prs`` checks a ``merged`` key that GitHub PR payloads do not
    carry, so closed-and-merged PRs are counted as abandoned.
    """
    open_issues = _count_state(issues, "open")
    unreviewed = _count_state(prs, "open")
    abandoned = sum(1 for p in prs if p.get("state") == "closed" and not p.get("merged"))
    n_issues = len(issues)
    n_prs = len(prs)
    return {
        "stalled_issues": min(open_issues, n_issues) if issues else 0,
        "unreviewed_prs": min(unreviewed, n_prs) if prs else 0,
        "abandoned_prs": abandoned,
        "long_open_issues": min(open_issues, n_issues) if issues else 0,
    }


def team_metrics(issues: Items, prs: Items, commits: Items) -> dict:
    """Unique authors, participation rate."""
    authors = {
        author_login(item.get("author"))
        for group in (issues, prs, commits)
        for item in group
        if item.get("author")
    }
    total_items = len(issues) + len(prs) + len(commits)
    unique_authors = len(authors)
    participation = unique_authors / total_items if total_items > 0 else 0
    return {
        "unique_authors": unique_authors,
        "author_participation": min(participation, 1.0),
    }


def extract_sprint_metrics(
    issues: Items,
    prs: Items,
    commits: Items,
    commit_diffs: Items,
) -> dict:
    """Compute all 25 metrics; returns a dict conforming to ``SprintMetrics``."""
    result: dict = {}
    result.update(temporal_metrics(issues, prs))
    result.update(activity_metrics(issues, prs, commits))
    result.update(code_metrics(prs, commit_diffs))
    result.update(risk_indicators(issues, prs))
    result.update(team_metrics(issues, prs, commits))
    return result


# Rule table for the heuristic risk label: (factor, weight, predicate).
_RISK_RULES: tuple[tuple[str, float, Any], ...] = (
    ("stalled_issues", 0.3, lambda m: m["stalled_issues"] >= 3),
    (
        "low_issue_resolution",
        0.2,
        lambda m: m["total_issues"] > 0 and m["issue_resolution_rate"] < 0.5,
    ),
    ("low_pr_merge_rate", 0.2, lambda m: m["total_prs"] > 0 and m["pr_merge_rate"] < 0.5),
    ("long_open_issues", 0.15, lambda m: m["long_open_issues"] >= 2),
    (
        "no_activity",
        0.1,
        lambda m: m["total_issues"] == 0 and m["total_prs"] == 0 and m["total_commits"] == 0,
    ),
)

AT_RISK_THRESHOLD = 0.4


def label_sprint_risk(metrics: Mapping[str, Any]) -> dict:
    """Compute ``risk_score`` (0-1), ``is_at_risk`` and contributing factors."""
    risk_score = 0.0
    risk_factors = []
    for factor, weight, applies in _RISK_RULES:
        if applies(metrics):
            risk_score += weight
            risk_factors.append(factor)
    risk_score = min(risk_score, 1.0)

    return {
        "risk_score": risk_score,
        "is_at_risk": risk_score >= AT_RISK_THRESHOLD,
        "risk_factors": risk_factors,
        "blocker_indicators": [
            f"stalled: {metrics['stalled_issues']}" if metrics["stalled_issues"] > 0 else None,
            f"unreviewed: {metrics['unreviewed_prs']}" if metrics["unreviewed_prs"] > 0 else None,
        ],
    }


# ------------------------------------------------------------------ #
#  Public classes (thin wrappers)                                     #
# ------------------------------------------------------------------ #


class FeatureExtractor:
    """Extract 25 metrics from sprint data.

    Can be used standalone (without ``SprintPreprocessor``) to
    compute the full ``SprintMetrics`` schema from raw sprint items.
    """

    def __init__(self, repo_data: dict, sprint: dict):
        self.repo = repo_data.get("name", "unknown")
        self.issues = sprint.get("issues", [])
        self.prs = sprint.get("prs", [])
        self.commits = sprint.get("commits", [])
        self.commit_diffs = sprint.get("commit_diffs", [])

    def extract_metrics(self) -> dict:
        """Compute all 25 metrics.

        Returns a dict conforming to the ``SprintMetrics`` schema.
        """
        return extract_sprint_metrics(self.issues, self.prs, self.commits, self.commit_diffs)


class RiskLabeler:
    """Label sprints as at-risk (binary classification)."""

    @staticmethod
    def label_sprint(metrics: SprintMetrics) -> dict:
        """Compute risk_score (0-1) and is_at_risk flag."""
        return label_sprint_risk(metrics)


# Features RiskLabeler reads when computing is_at_risk. Training a classifier
# on any of these reproduces the labeler formula exactly and yields F1 ~= 1.0.
# See ControlKeel finding ml.target_leakage.
LABEL_DERIVING_FEATURES: tuple[str, ...] = (
    "stalled_issues",
    "total_issues",
    "issue_resolution_rate",
    "total_prs",
    "pr_merge_rate",
    "long_open_issues",
    "total_commits",
)

# Algebraic neighbors of LABEL_DERIVING_FEATURES (numerators or quotients).
# Excluded from training as a defensive measure against residual leakage.
TIGHTLY_COUPLED_FEATURES: tuple[str, ...] = (
    "closed_issues",  # numerator of issue_resolution_rate
    "merged_prs",  # numerator of pr_merge_rate
    "commit_frequency",  # total_commits / days_span
)

# Default feature set for any classifier training. Use this in place of the
# full SprintMetrics schema when feeding XGBoost or any supervised model.
LEAKAGE_FREE_FEATURES: tuple[str, ...] = (
    "days_span",
    "issue_age_avg",
    "pr_age_avg",
    "total_code_changes",
    "avg_pr_size",
    "code_concentration",
    "total_additions",
    "total_deletions",
    "files_changed",
    "unreviewed_prs",
    "abandoned_prs",
    "unique_authors",
    "author_participation",
)
