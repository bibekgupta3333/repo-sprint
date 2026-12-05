"""Characterization tests for sprint_common.data.features."""

from __future__ import annotations

import pytest

from sprint_common.data.features import (
    LEAKAGE_FREE_FEATURES,
    FeatureExtractor,
    RiskLabeler,
)


def _sprints(repo_data):
    return {
        "full": {
            "issues": repo_data["issues"],
            "prs": repo_data["prs"],
            "commits": repo_data["commits"],
            "commit_diffs": repo_data["commit_diffs"],
        },
        "empty": {},
        "prs_only": {"prs": repo_data["prs"][:1]},
        "issues_no_age": {"issues": [repo_data["issues"][2]]},
        "single_pr_zero_changes": {"prs": [{"state": "open", "additions": 0, "deletions": 0}]},
        "commits_only": {"commits": repo_data["commits"]},
    }


def test_extract_metrics_golden(repo_data, golden):
    out = {
        name: FeatureExtractor({"name": "acme"}, sprint).extract_metrics()
        for name, sprint in _sprints(repo_data).items()
    }
    golden("features_extract", out)


def test_extract_metrics_exact_values(repo_data):
    m = FeatureExtractor(repo_data, _sprints(repo_data)["full"]).extract_metrics()
    assert m["days_span"] == 13
    assert m["issue_age_avg"] == pytest.approx((4 + 1 + 9) / 3)
    assert m["pr_age_avg"] == pytest.approx((2 + 6 + 3) / 3)
    assert m["total_issues"] == 4
    assert m["closed_issues"] == 1
    assert m["merged_prs"] == 2  # merged_at set OR state == "merged"
    assert m["pr_merge_rate"] == 0.5
    assert m["total_code_changes"] == 995
    assert m["avg_pr_size"] == 248
    assert m["code_concentration"] == pytest.approx((780 + 150) / 995)
    assert m["total_additions"] == 147
    assert m["language_breakdown"] == {"Python": 120, "Markdown": 10, "CSS": 15}
    assert m["unique_authors"] == 5  # alice, bob, unknown (dict without login), carol, dave
    assert m["author_participation"] == pytest.approx(5 / 11)


def test_empty_sprint_types_are_ints():
    m = FeatureExtractor({}, {}).extract_metrics()
    # Zero-valued rates are int 0 (not 0.0): this shows up in JSON output.
    for key in ("issue_age_avg", "pr_age_avg", "issue_resolution_rate", "pr_merge_rate"):
        assert m[key] == 0 and type(m[key]) is int
    assert type(m["code_concentration"]) is int
    assert type(m["commit_frequency"]) is float


def test_known_bug_abandoned_prs_counts_merged_prs(repo_data):
    """PR #10 is closed with merged_at set (i.e. merged) but has no ``merged``
    key, so it is counted as abandoned. Pinned on purpose; do not fix here."""
    m = FeatureExtractor({}, {"prs": repo_data["prs"][:2]}).extract_metrics()
    assert m["merged_prs"] == 1
    assert m["abandoned_prs"] == 2


def test_known_bug_stalled_equals_long_open(repo_data):
    m = FeatureExtractor({}, {"issues": repo_data["issues"]}).extract_metrics()
    assert m["stalled_issues"] == m["long_open_issues"] == 3


def test_risk_labeler_golden(golden):
    base = {
        "stalled_issues": 0,
        "total_issues": 0,
        "issue_resolution_rate": 0,
        "total_prs": 0,
        "pr_merge_rate": 0,
        "long_open_issues": 0,
        "total_commits": 0,
        "unreviewed_prs": 0,
    }
    variants = {
        "no_activity": {},
        "healthy": {
            "total_issues": 5,
            "issue_resolution_rate": 0.9,
            "total_prs": 3,
            "pr_merge_rate": 1.0,
            "total_commits": 9,
        },
        "everything_bad": {
            "stalled_issues": 4,
            "total_issues": 6,
            "issue_resolution_rate": 0.1,
            "total_prs": 4,
            "pr_merge_rate": 0.2,
            "long_open_issues": 4,
            "unreviewed_prs": 2,
        },
        "threshold_edge": {
            "stalled_issues": 3,
            "total_issues": 3,
            "issue_resolution_rate": 0.5,
            "total_commits": 1,
        },
        "just_at_risk": {
            "total_issues": 1,
            "issue_resolution_rate": 0.0,
            "total_prs": 1,
            "pr_merge_rate": 0.0,
        },
    }
    out = {name: RiskLabeler.label_sprint({**base, **v}) for name, v in variants.items()}
    assert out["just_at_risk"]["is_at_risk"] is True
    assert out["no_activity"]["risk_score"] == 0.1
    assert out["everything_bad"]["blocker_indicators"] == ["stalled: 4", "unreviewed: 2"]
    golden("features_risk_labeler", out)


def test_leakage_free_features_pinned():
    assert LEAKAGE_FREE_FEATURES == (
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
