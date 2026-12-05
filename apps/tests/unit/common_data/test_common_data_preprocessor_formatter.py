"""Characterization tests for SprintPreprocessor and ChromaFormatter."""

from __future__ import annotations

from sprint_common.data import ChromaFormatter, SprintPreprocessor


def test_create_sprints_golden(repo_data, golden):
    sprints = SprintPreprocessor(repo_data).create_sprints()
    # Known quirk: sprint windows come from issue/PR/commit dates only, so the
    # 2024-02-10 commit diff (no matching commit) is silently dropped.
    assert [s["sprint_id"] for s in sprints] == ["sprint_000", "sprint_001"]
    golden("preprocessor_create_sprints", sprints)


def test_create_sprints_mutates_commits_with_diff(repo_data):
    SprintPreprocessor(repo_data).create_sprints()
    by_sha = {c["sha"]: c for c in repo_data["commits"]}
    assert by_sha["aaaaaaa1111"]["diff"]["total_additions"] == 100
    assert by_sha["bbbbbbb2222"]["diff"] is None
    assert repo_data["prs"][0]["commits"][0]["diff"]["sha"] == "aaaaaaa1111"


def test_create_sprints_label_fallback_on_extractor_error(broken_age_repo_data, golden):
    sprints = SprintPreprocessor(broken_age_repo_data).create_sprints()
    assert sprints[0]["risk_label"] == {
        "risk_score": 0,
        "is_at_risk": False,
        "risk_factors": [],
        "blocker_indicators": [],
    }
    # Metrics keep only the preprocessor-computed subset in the fallback path.
    assert "days_span" not in sprints[0]["metrics"]
    golden("preprocessor_fallback", sprints)


def test_create_sprints_empty():
    empty = {"owner": "a", "name": "b", "issues": [], "prs": [], "commits": []}
    assert SprintPreprocessor(empty).create_sprints() == []


def test_formatter_golden(repo_data, golden):
    sprints = SprintPreprocessor(repo_data).create_sprints()
    out = []
    for sprint in sprints:
        fmt = ChromaFormatter(sprint)
        out.append({"flat": fmt.format_documents(), "by_sprint": fmt.format_documents_by_sprint()})
    first = out[0]["flat"]
    assert first[0]["id"] == "sprint_000_summary"
    assert [d["metadata"]["type"] for d in first].count("commit") == 2
    golden("formatter_documents", out)


def test_sprint_dates_are_window_bounds_even_for_newest_first_items():
    """Git yields commits newest-first; start/end must still be the 14-day window,
    not ``first item + 13 days`` (which pushed end_date past the data)."""
    commits = [
        {"sha": "c3", "created_at": "2024-01-20T09:00:00Z", "author": {"login": "a"}},
        {"sha": "c2", "created_at": "2024-01-10T09:00:00Z", "author": {"login": "a"}},
        {"sha": "c1", "created_at": "2024-01-01T09:00:00Z", "author": {"login": "b"}},
    ]
    sprints = SprintPreprocessor(
        {"owner": "o", "name": "r", "issues": [], "prs": [], "commits": commits}
    ).create_sprints()
    assert [(s["sprint_id"], s["start_date"], s["end_date"]) for s in sprints] == [
        ("sprint_000", "2024-01-01T00:00:00+00:00", "2024-01-14T23:59:59+00:00"),
        ("sprint_001", "2024-01-15T00:00:00+00:00", "2024-01-28T23:59:59+00:00"),
    ]
    assert [len(s["commits"]) for s in sprints] == [2, 1]
