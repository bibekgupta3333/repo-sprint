"""Characterization tests for the pure payload/validation helpers of sprint_frontend."""

from __future__ import annotations

import sys

import pytest

from sprint_frontend.payloads import (
    build_result_summary,
    commit_author_key,
    extract_org_from_repo,
    org_slug,
    run_metadata,
    seed_features_from_sprint,
    truncate_output,
)
from sprint_frontend.validation import build_org_pipeline_command, parse_repo_names


@pytest.mark.parametrize(
    "ref,expected",
    [
        ("", "unknown-org"),
        ("  ", "unknown-org"),
        ("https://github.com/acme/widget", "acme"),
        ("https://github.com/", "https:"),
        ("acme/widget", "acme"),
        ("/widget", "unknown-org"),
        ("solo", "solo"),
    ],
)
def test_extract_org_from_repo(ref, expected):
    assert extract_org_from_repo(ref) == expected


@pytest.mark.parametrize(
    "org,expected",
    [("acme", "acme"), (" a b/c ", "a_b_c"), ("..", "unknown-org"), ("_x.y-", "x.y")],
)
def test_org_slug(org, expected):
    assert org_slug(org) == expected


@pytest.mark.parametrize(
    "commit,expected",
    [
        ({"author": " alice "}, "alice"),
        ({"author": {"name": "Bob", "login": "bob"}}, "bob"),
        ({"author": {"email": "e@x"}}, "e@x"),
        ({"author": "", "user": "u"}, "u"),
        ({"committer": {"name": "c"}}, "c"),
        ({}, ""),
    ],
)
def test_commit_author_key(commit, expected):
    assert commit_author_key(commit) == expected


def test_seed_features_from_sprint_golden():
    sprint = {
        "start_date": "2024-01-01T00:00:00Z",
        "end_date": "2024-01-06T00:00:00Z",
        "issues": [{"state": "closed"}, {"state": "OPEN"}, "junk", {}],
        "prs": [{"merged": True}, {"merged_at": "x"}, {"state": "closed"}, {"state": "open"}],
        "commits": [{"author": "a"}, {"author": "b"}, {"author": ""}, "junk"],
    }
    assert seed_features_from_sprint(sprint) == {
        "activity": {
            "issue_resolution_rate": 0.25,
            "pr_merge_rate": 0.75,
            "commit_frequency": 0.8,
            "stalled_issues": 3.0,
            "unreviewed_prs": 1.0,
        },
        "code": {"code_concentration": 0.0},
        "team": {"author_participation": 0.2, "unique_authors": 2},
        "temporal": {"sprint_duration_days": 5.0},
    }


def test_seed_features_defaults_and_bad_dates():
    out = seed_features_from_sprint({"start_date": "bad", "end_date": "worse"})
    assert out["temporal"] == {"sprint_duration_days": 14.0}
    assert out["activity"]["issue_resolution_rate"] == 0.0
    assert out["activity"]["pr_merge_rate"] == 0.0


def test_truncate_output():
    assert truncate_output("abc", max_chars=5) == ("abc", False)
    assert truncate_output("abcdefgh", max_chars=3) == (
        "...[truncated; showing latest output]\nfgh",
        True,
    )


def test_build_result_summary():
    assert build_result_summary({"identified_risks": "x", "recommendations": [1, 2]}) == {
        "health_score": None,
        "completion_probability": None,
        "health_status": None,
        "risk_count": 0,
        "recommendation_count": 2,
    }


def test_run_metadata_uses_stored_summary_when_result_not_dict():
    entry = {"run_id": "1", "result": "bad", "summary": {"k": 1}}
    assert run_metadata(entry) == {
        "run_id": "1",
        "created_at": None,
        "organization": None,
        "repositories": [],
        "source": None,
        "eval_mode": None,
        "summary": {"k": 1},
    }


def test_parse_repo_names():
    assert parse_repo_names(None) == []
    assert parse_repo_names(
        "one\nacme/Two, https://github.com/acme/three.git?x=1, two,  ,four#frag"
    ) == ["one", "Two", "three", "four"]
    assert parse_repo_names(["a", "b/c/"]) == ["a", "c"]
    with pytest.raises(ValueError, match="repos must be a list"):
        parse_repo_names(5)
    with pytest.raises(ValueError, match="Invalid repository 'b@d'"):
        parse_repo_names("b@d")
    with pytest.raises(ValueError, match="Invalid repository value provided"):
        parse_repo_names([".git"])


def test_build_org_pipeline_command_full():
    cmd, ctx = build_org_pipeline_command(
        {
            "org_link": " acme ",
            "repos": ["x", "y"],
            "repo_count": "1",
            "include_forks": 1,
            "no_query_test": True,
            "dry_run": True,
            "synthetic_step": " GENERATE ",
            "synthetic_personas": "Startup",
            "synthetic_count": "7",
        }
    )
    assert cmd == [
        sys.executable,
        "-m",
        "sprint_cli.run_org_pipeline",
        "acme",
        "--repo-count",
        "2",
        "--repos",
        "x",
        "y",
        "--include-forks",
        "--synthetic-step",
        "generate",
        "--synthetic-count",
        "7",
        "--synthetic-personas",
        "startup",
        "--no-query-test",
        "--dry-run",
    ]
    assert ctx == {"org_link": "acme", "repos": ["x", "y"], "repo_count": 2}


@pytest.mark.parametrize(
    "body,error",
    [
        ({}, "org_link is required"),
        ({"org_link": "a", "repo_count": "x"}, "repo_count must be an integer."),
        ({"org_link": "a", "repo_count": 0}, "repo_count must be >= 1."),
        ({"org_link": "a", "synthetic_step": "x"}, "synthetic_step must be one of"),
        ({"org_link": "a", "synthetic_personas": "x"}, "synthetic_personas must be one of"),
        ({"org_link": "a", "synthetic_count": "x"}, "synthetic_count must be an integer."),
        ({"org_link": "a", "synthetic_count": 0}, "synthetic_count must be >= 1."),
    ],
)
def test_build_org_pipeline_command_errors(body, error):
    with pytest.raises(ValueError, match=error.replace("(", r"\(").replace(".", r"\.")):
        build_org_pipeline_command(body)
