"""Characterization tests for ``sprint_common.ingest.github.GitHubScraper``."""

from __future__ import annotations

import pytest
import requests

from sprint_common.ingest.github import GitHubScraper


def _sha(i: int) -> str:
    return f"{i:x}" * 40


def _seed(fake, gh):
    fake.issues = [gh.issue(i, i, pr=(i == 4)) for i in range(1, 7)]
    fake.pulls = [
        gh.pull(4, 3, body="Fixes #1 and closes #3"),
        gh.pull(7, 5, body=None, title="resolve #3"),
        gh.pull(8, 6, body="nothing"),
    ]
    fake.commits = [gh.commit(_sha(i), i, msg=f"commit {i}\n\ndetails") for i in (1, 2, 3)]
    fake.pull_commits[4] = [gh.commit(_sha(2), 2), gh.commit(_sha(9), 9)]
    fake.pull_files[4] = [
        {
            "filename": "src/a.py",
            "status": "modified",
            "additions": 2,
            "deletions": 1,
            "patch": "@@ a",
        },
        {"filename": "img.png", "additions": 0, "deletions": 0, "patch": None},
    ]
    for i in (1, 2, 9):
        fake.commit_details[_sha(i)] = {
            "sha": _sha(i),
            "commit": {"message": f"detail {i}\nbody", "author": {"name": "Dev", "date": gh.ts(i)}},
            "files": [
                {
                    "filename": "x.py",
                    "status": "added",
                    "additions": i,
                    "deletions": 1,
                    "patch": "+x",
                },
                {"filename": "Makefile", "additions": 1, "deletions": 0},
                {"filename": "notes.MD", "additions": 2, "deletions": 2, "changes": 7},
                {"filename": "a.s", "additions": 1, "deletions": 0, "patch": None},
            ],
        }
    # sha 3 has no detail -> 404 -> get_commit_diff returns None


def test_scrape_without_diffs(fake_github, gh, golden):
    _seed(fake_github, gh)
    data = GitHubScraper(per_page=50).scrape("o", "r")
    golden("github_scrape_no_diffs", {"data": data, "calls": fake_github.calls})


def test_scrape_with_diffs(fake_github, gh, golden):
    _seed(fake_github, gh)
    data = GitHubScraper(per_page=50).scrape("o", "r", fetch_diffs=True, pr_diff_limit=1)
    golden("github_scrape_diffs", {"data": data, "calls": fake_github.calls})


def test_scrape_with_diffs_zero_pr_limit(fake_github, gh, golden):
    _seed(fake_github, gh)
    data = GitHubScraper().scrape("o", "r", fetch_diffs=True, pr_diff_limit=0)
    assert all(pr["commits"] == [] and pr["file_diffs"] == [] for pr in data["prs"])
    golden("github_scrape_diffs_zero_limit", {"data": data, "calls": fake_github.calls})


def test_get_pagination_caps_at_five_pages(fake_github, gh):
    fake_github.commits = [gh.commit(_sha(i % 16), 1) for i in range(30)]
    out = GitHubScraper(per_page=2)._get("/repos/o/r/commits")
    assert len(out) == 10
    assert [dict(c[1])["page"] for c in fake_github.calls] == [1, 2, 3, 4, 5]


def test_get_422_breaks_and_errors_raise(fake_github, gh):
    s = GitHubScraper()
    fake_github.overrides["/repos/o/r/commits"] = [gh.Response(422, {})]
    assert s._get("/repos/o/r/commits") == []
    fake_github.overrides["/repos/o/r/commits"] = [gh.Response(500, {})]
    with pytest.raises(requests.HTTPError):
        s._get("/repos/o/r/commits")


def test_scrape_endpoint_failures_become_empty(fake_github, gh):
    _seed(fake_github, gh)
    for path in ("/repos/o/r/issues", "/repos/o/r/pulls", "/repos/o/r/commits"):
        fake_github.overrides[path] = [gh.Response(503, {})]
    data = GitHubScraper().scrape("o", "r")
    assert (data["issues"], data["prs"], data["commits"]) == ([], [], [])
    assert data["stars"] == 7


def test_scrape_repo_info_error_returns_none(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", boom)
    assert GitHubScraper().scrape("o", "r") is None


def test_token_and_headers(monkeypatch):
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "abc")
    s = GitHubScraper()
    assert s.headers == {"Accept": "application/vnd.github.v3+json", "Authorization": "token abc"}
    assert s.per_page == 50


def test_get_commit_diff_blank_sha(fake_github):
    assert GitHubScraper().get_commit_diff("o", "r", "  ") is None
    assert fake_github.calls == []


def test_language_from_filename():
    f = GitHubScraper()._extract_language_from_filename
    assert f("a.PY") == "Python"
    assert f("Makefile") == "Other"
    assert f("a.s") == "Other"  # no Assembly entry, unlike local_git
    assert f("dir.d/Makefile") == "Other"
    assert f("x.yml") == "YAML"
