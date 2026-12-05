"""Characterization tests for ``ingest.core.Analyzer`` and ``ingest.core.Processor``."""

from __future__ import annotations

import json

import pytest

from sprint_common.ingest.core import Analyzer, Processor

REPO = {
    "owner": "o",
    "name": "r",
    "url": "https://github.com/o/r",
    "description": "d" * 150,
    "stars": 5,
    "forks": 2,
    "language": "Go",
    "issues": [
        {
            "number": 1,
            "title": "a",
            "state": "closed",
            "created_at": "2026-01-01T00:00:00Z",
            "closed_at": "2026-01-04T12:00:00+00:00",
            "author": {"login": "u1"},
            "labels": ["bug"],
            "body": "x",
            "url": "i1",
        },
        {
            "number": 2,
            "title": "b",
            "state": "open",
            "created_at": "2026-01-02T00:00:00Z",
            "closed_at": None,
            "author": {"login": "u2"},
            "labels": [],
            "body": None,
            "url": "i2",
        },
    ],
    "prs": [
        {
            "number": 3,
            "title": "p",
            "state": "merged",
            "created_at": "2026-01-02T00:00:00Z",
            "merged_at": "2026-01-09T00:00:00Z",
            "author": {"login": "u1"},
            "labels": [],
            "additions": 10,
            "deletions": 4,
            "body": "b",
            "url": "p3",
        },
        {
            "number": 4,
            "title": "q",
            "state": "closed",
            "created_at": "2026-01-03T00:00:00Z",
            "merged_at": "2026-01-03T05:00:00Z",
            "author": {"login": "u3"},
            "labels": ["x"],
            "additions": 1,
            "deletions": 0,
            "body": "",
            "url": "p4",
        },
    ],
    "commits": [
        {"created_at": "2026-01-02T10:00:00Z", "author": {"login": "u1"}},
        {"created_at": "2026-01-05T10:00:00Z", "author": {"login": "u4"}},
    ],
}


@pytest.fixture
def repo_file(tmp_path):
    p = tmp_path / "o_r.json"
    p.write_text(json.dumps(REPO), encoding="utf-8")
    return str(p)


def test_analyzer(repo_file, capsys, golden):
    a = Analyzer(repo_file)
    out = {
        "repo": a.repo_info(),
        "issues": a.issue_stats(),
        "prs": a.pr_stats(),
        "commits": a.commit_stats(),
    }
    a.analyze()
    out["printed"] = capsys.readouterr().out
    golden("analyzer", out)


def test_analyzer_pull_requests_key(tmp_path):
    data = dict(REPO)
    data["pull_requests"] = data.pop("prs")
    p = tmp_path / "x.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    assert Analyzer(str(p)).pr_stats()["total"] == 2


def test_processor(repo_file, golden, tmp_path):
    proc = Processor(repo_file)
    result = proc.process()
    open_issue = result["issues"][1]
    assert open_issue["days_open"] >= 0
    open_issue["days_open"] = "<now-dependent>"
    golden("processor", result)
    out = Processor.save(result, output_dir=str(tmp_path / "proc"))
    assert out == f"{tmp_path}/proc/o_r_processed.json"
    with open(out, encoding="utf-8") as f:
        assert json.load(f)["repo"] == "o/r"
