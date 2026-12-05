"""Characterization tests for ``sprint_common.ingest.core.scraper``."""

from __future__ import annotations

import json
import time

import pytest
import requests

from sprint_common.ingest.core import scraper as scraper_mod
from sprint_common.ingest.core.scraper import (
    Scraper,
    link_issues_to_pull_requests,
    parse_author,
    parse_commit,
    parse_issue,
    parse_pr,
    parse_pr_from_issue,
)

API = "https://api.github.com/repos/o/r"


@pytest.fixture
def sleeps(monkeypatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(time, "sleep", recorded.append)
    return recorded


@pytest.fixture
def scraper(fake_github, sleeps) -> Scraper:
    return Scraper(throttle_delay=0)


# --------------------------------------------------------------------------- #
#  Pure parsers                                                               #
# --------------------------------------------------------------------------- #


def test_parsers_golden(gh, golden):
    long_body = "x" * 600
    out = {
        "author_none": parse_author(None),
        "author_empty": parse_author({}),
        "author": parse_author({"login": "a", "html_url": "u"}),
        "issue": parse_issue(gh.issue(3, 2, body=long_body)),
        "issue_open_no_body": parse_issue(gh.issue(4, 2, body=None)),
        "pr": parse_pr(gh.pull(9, 3)),
        "pr_no_body": parse_pr(gh.pull(10, 3, body="", merged_at=None)),
        "pr_from_issue": parse_pr_from_issue(gh.issue(11, 4, pr=True, merged=gh.ts(5))),
        "commit": parse_commit(gh.commit("abcdef1234567", 6, msg="Subj\nmore")),
        "commit_no_sha": parse_commit(gh.commit("", 6, msg="y" * 300)),
    }
    golden("scraper_parsers", out)


def test_parse_commit_missing_date_uses_now():
    out = parse_commit({"sha": "1234567890", "commit": {"message": "m"}})
    assert out["created_at"][:4].isdigit()
    assert out["author"] == {"login": "unknown", "url": ""}


def test_link_issues_to_pull_requests():
    issues = [{"number": 1}, {"number": 2}, {"number": 3}]
    prs = [
        {"number": 10, "title": "Fixes #1", "body": None},
        {"number": 11, "title": "x", "body": "closes #1 and RESOLVED #2"},
        {"number": 9, "title": "fix #2", "body": "fixed #2"},
        {"number": 12, "body": "refs #3"},
    ]
    link_issues_to_pull_requests(issues, prs)
    assert [i["related_prs"] for i in issues] == [[10, 11], [9, 11], []]


# --------------------------------------------------------------------------- #
#  HTTP GET with retries                                                      #
# --------------------------------------------------------------------------- #


def test_get_status_handling(fake_github, scraper, gh, sleeps):
    path = "/repos/o/r/x"
    url = f"https://api.github.com{path}"
    fake_github.overrides[path] = [gh.Response(404, {})]
    assert scraper.get(url) is None
    fake_github.overrides[path] = [gh.Response(500, {})]
    assert scraper.get(url) is None
    fake_github.overrides[path] = [gh.Response(422, {})]
    assert scraper.get(url) is None
    # 403 without rate-limit headers -> raise_for_status -> swallowed -> None
    fake_github.overrides[path] = [gh.Response(403, {}, {"x-ratelimit-remaining": "10"})]
    assert scraper.get(url) is None
    assert sleeps == []


def test_get_rate_limit_retry_after(fake_github, scraper, gh, sleeps):
    path = "/repos/o/r/x"
    fake_github.overrides[path] = [
        gh.Response(429, {}, {"Retry-After": "0.2"}),
        gh.Response(403, {}, {"x-ratelimit-remaining": "0"}),
        gh.Response(200, [{"ok": 1}]),
    ]
    assert scraper.get(f"https://api.github.com{path}", {"a": 1}) == [{"ok": 1}]
    # Retry-After clamps to >= 1; no header -> exponential backoff 2**(attempt+1)
    assert sleeps == [1.0, 4]


def test_get_rate_limit_exhausted(fake_github, gh, sleeps):
    s = Scraper(throttle_delay=0, max_retries=1)
    path = "/repos/o/r/x"
    fake_github.overrides[path] = [gh.Response(429, {}, {}), gh.Response(429, {}, {})]
    assert s.get(f"https://api.github.com{path}") is None
    assert sleeps == [2]


def test_rate_limit_wait_headers(gh, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    wait = Scraper._rate_limit_wait
    assert wait(gh.Response(429, {}, {"Retry-After": "30"})) == 30.0
    assert wait(gh.Response(429, {}, {"Retry-After": "bad", "x-ratelimit-reset": "1010"})) == 10.0
    assert wait(gh.Response(429, {}, {"x-ratelimit-reset": "900"})) == 1.0
    assert wait(gh.Response(429, {}, {"x-ratelimit-reset": "nope"})) == 0.0
    assert wait(gh.Response(429, {}, {})) == 0.0


def test_get_connection_error_retries(monkeypatch, fake_github, sleeps):
    s = Scraper(throttle_delay=0, max_retries=2)
    calls = []

    def boom(self, url, **kw):
        calls.append(url)
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(requests.Session, "get", boom)
    assert s.get("https://api.github.com/x") is None
    assert len(calls) == 3
    assert sleeps == [2, 4]


def test_throttle_sleeps_between_requests(fake_github, sleeps, monkeypatch):
    s = Scraper(throttle_delay=0.5)
    clock = iter([100.0, 100.0, 100.1, 100.1])
    monkeypatch.setattr(time, "time", lambda: next(clock))
    s.get(f"{API}")
    s.get(f"{API}")
    assert sleeps == [pytest.approx(0.4)]


def test_token_header(monkeypatch, fake_github):
    monkeypatch.setenv("GH_TOKEN", "tok")
    s = Scraper()
    assert s.session.headers["Authorization"] == "token tok"
    assert s.session.headers["User-Agent"] == "ResearchBot/1.0"


# --------------------------------------------------------------------------- #
#  Paginated collectors                                                       #
# --------------------------------------------------------------------------- #


def _seed(fake, gh, n_issues=230, n_pulls=120, n_commits=130):
    fake.issues = [gh.issue(i, 1 + i % 28, pr=(i % 5 == 0)) for i in range(1, n_issues + 1)]
    fake.pulls = [gh.pull(i, 1 + i % 28) for i in range(1, n_pulls + 1)]
    fake.commits = [gh.commit(f"{i:040x}", 1 + i % 28) for i in range(1, n_commits + 1)]


def test_get_issues_paginates_and_limits(fake_github, scraper, gh, golden):
    _seed(fake_github, gh)
    issues = scraper.get_issues("o", "r", limit=150)
    assert len(issues) == 150
    assert all(i["number"] % 5 for i in issues)
    golden("scraper_get_issues_calls", fake_github.calls)
    golden("scraper_get_issues_head", issues[:3])


def test_get_issues_stops_on_short_page(fake_github, scraper, gh):
    _seed(fake_github, gh, n_issues=30)
    assert len(scraper.get_issues("o", "r", limit=100)) == 24
    assert len(fake_github.calls) == 1


def test_get_prs_and_commits(fake_github, scraper, gh, golden):
    _seed(fake_github, gh)
    prs = scraper.get_prs("o", "r", limit=105)
    commits = scraper.get_commits("o", "r", limit=120, since="2026-01-02", until="2026-01-30")
    assert len(prs) == 105
    golden(
        "scraper_prs_commits",
        {"calls": fake_github.calls, "pr0": prs[0], "commit0": commits[0], "n": len(commits)},
    )


def test_pull_commits_and_files(fake_github, scraper, gh, golden):
    fake_github.pull_commits[5] = [gh.commit(f"{i:040x}", 2) for i in range(101)]
    fake_github.pull_files[5] = [
        {"filename": "a.py", "status": "added", "additions": 3, "deletions": 1, "patch": "@@"},
        {"filename": "b.bin", "additions": 0, "deletions": 0, "patch": None},
        {"filename": "c.md", "changes": 99},
    ]
    commits = scraper.get_pull_commits("o", "r", 5)
    files = scraper.get_pull_files("o", "r", 5)
    assert len(commits) == 101
    golden("scraper_pull_files", {"files": files, "calls": fake_github.calls})


def test_get_issues_and_prs_windowing(fake_github, scraper, gh, monkeypatch, golden):
    monkeypatch.setattr(scraper_mod, "_MAX_PAGES_PER_WINDOW", 2)
    items = []
    for i in range(1, 451):
        day, hour = 1 + i // 24, i % 24
        updated = f"2026-01-{day:02d}T{hour:02d}:00:00Z"
        items.append(gh.issue(i, 1, pr=(i % 3 == 0), merged=None, updated_at=updated))
    fake_github.issues = items
    # /pulls only knows about some of the PRs -> the rest fall back to /issues data
    fake_github.pulls = [gh.pull(i, 2) for i in range(3, 200, 3)]
    issues, prs = scraper.get_issues_and_prs("o", "r", issues_limit=280, prs_limit=120)
    assert len(issues) == 280
    assert len(prs) == 120
    golden(
        "scraper_issues_and_prs",
        {
            "calls": fake_github.calls,
            "issue_numbers": [i["number"] for i in issues],
            "pr_numbers": [p["number"] for p in prs],
            "pr_additions": [p["additions"] for p in prs],
        },
    )


def test_get_issues_and_prs_no_prs(fake_github, scraper, gh):
    fake_github.issues = [gh.issue(i, 3) for i in range(1, 6)]
    issues, prs = scraper.get_issues_and_prs("o", "r")
    assert [i["number"] for i in issues] == [1, 2, 3, 4, 5]
    assert prs == []
    assert all("/pulls" not in url for url, _ in fake_github.calls)


# --------------------------------------------------------------------------- #
#  ingest / save                                                              #
# --------------------------------------------------------------------------- #


def test_ingest_golden(fake_github, scraper, gh, golden):
    _seed(fake_github, gh, n_issues=12, n_pulls=6, n_commits=4)
    data = scraper.ingest("o", "r", issues_limit=5, prs_limit=4, commits_limit=3)
    golden("scraper_ingest", data)


def test_ingest_missing_repo(fake_github, scraper, gh):
    fake_github.overrides["/repos/o/r"] = [gh.Response(404, {})]
    assert scraper.ingest("o", "r") is None


def test_save(tmp_path, scraper):
    out = scraper.save({"owner": "o", "name": "r", "x": [1]}, output_dir=str(tmp_path / "raw"))
    assert out == f"{tmp_path}/raw/o_r.json"
    with open(out, encoding="utf-8") as f:
        text = f.read()
    assert json.loads(text) == {"owner": "o", "name": "r", "x": [1]}
    assert text == json.dumps({"owner": "o", "name": "r", "x": [1]}, indent=2)
