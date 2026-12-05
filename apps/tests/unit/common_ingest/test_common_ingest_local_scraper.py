"""Characterization tests for ``sprint_common.ingest.core.local_scraper.LocalScraper``."""

from __future__ import annotations

import json

import pytest

from sprint_common.ingest.core.local_scraper import LocalScraper


@pytest.fixture
def ls(local_repo, fake_github) -> LocalScraper:
    s = LocalScraper(str(local_repo))
    s.api.throttle_delay = 0
    return s


def test_offline(ls, fake_github, golden):
    data = ls.ingest("o", "r", offline=True, fetch_diffs=True)
    assert fake_github.calls == []
    golden("local_scraper_offline", data)


def test_hybrid_merges_api_first(ls, fake_github, gh, golden):
    # API knows issue 12 and PR 4242 too -> API copies win, local fills gaps.
    fake_github.issues = [
        gh.issue(12, 2, body="api version of 12"),
        gh.issue(20, 3),
        gh.issue(4242, 4, pr=True, merged=gh.ts(4)),
        gh.issue(21, 5, pr=True, merged=None),
    ]
    fake_github.pulls = [gh.pull(4242, 4, body="Fixes #20")]
    data = ls.ingest("o", "r", issues_limit=10, prs_limit=10, verbose=False)
    golden("local_scraper_hybrid", {"data": data, "calls": fake_github.calls})


def test_api_failure_falls_back_to_local(ls, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("api down")

    monkeypatch.setattr(ls.api, "get_issues_and_prs", boom)
    data = ls.ingest("o", "r", verbose=False)
    # newest commit reuses Change-Id I0001 without Reviewed-on -> CL number 0 wins the dedupe
    assert [p["number"] for p in data["prs"]] == [0, 4243]
    assert sorted(i["number"] for i in data["issues"]) == [12, 13, 14]
    # linking still runs (by closing keyword in PR text) and overwrites related_prs
    assert {i["number"]: i["related_prs"] for i in data["issues"]} == {
        12: [],
        13: [4243],
        14: [4243],
    }


def test_local_failure_returns_none(ls, monkeypatch):
    monkeypatch.setattr(ls.git, "scrape", lambda **kw: {})
    assert ls.ingest("o", "r", offline=True) is None


def test_save(ls, tmp_path):
    out = ls.save({"owner": "o", "name": "r"}, output_dir=str(tmp_path / "raw"))
    assert out == f"{tmp_path}/raw/o_r.json"
    with open(out, encoding="utf-8") as f:
        assert f.read() == json.dumps({"owner": "o", "name": "r"}, indent=2)
