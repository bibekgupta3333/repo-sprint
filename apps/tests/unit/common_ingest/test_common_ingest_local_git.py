"""Characterization tests for ``sprint_common.ingest.local_git.LocalGitScraper``.

Runs against a tiny deterministic git repo built by the ``local_repo`` fixture.
"""

from __future__ import annotations

import subprocess

import pytest

from sprint_common.ingest import local_git
from sprint_common.ingest.local_git import LocalGitScraper


@pytest.fixture
def lg(local_repo) -> LocalGitScraper:
    return LocalGitScraper(str(local_repo))


def test_not_a_repo(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalGitScraper(str(tmp_path))


def test_get_commits(lg, golden):
    golden("local_git_commits", lg.get_commits())
    assert len(lg.get_commits(limit=2)) == 2
    ranged = lg.get_commits(since="2026-02-02", until="2026-02-06")
    assert [c["message"] for c in ranged] == ["cmd: remove readme", "net/http: add util"]


def test_commit_count(lg):
    assert lg.get_commit_count() == 4
    assert lg.get_commit_count(since="2026-02-04") == 2


def test_get_commit_diff(lg, golden):
    shas = [c["sha_full"] for c in lg.get_commits()]
    out = {
        "diffs": [lg.get_commit_diff(s) for s in shas],
        "with_patch": [lg.get_commit_diff_with_patch(s) for s in shas],
        "empty": lg.get_commit_diff(""),
        "missing": lg.get_commit_diff("deadbeef"),
        "missing_patch": lg.get_commit_diff_with_patch("deadbeef"),
    }
    golden("local_git_commit_diffs", out)


def test_get_commit_diffs_batch(lg, golden):
    golden(
        "local_git_batch",
        {
            "patches": lg.get_commit_diffs_batch(verbose=False),
            "no_patches": lg.get_commit_diffs_batch(include_patches=False, limit=2, verbose=False),
            "ranged": lg.get_commit_diffs_batch(since="2026-02-04", verbose=True),
        },
    )


def test_contributors_and_repo_info(lg, local_repo, golden, git_env):
    info = lg.get_repo_info("o", "r")
    assert info == {
        "owner": "o",
        "name": "r",
        "url": "https://github.com/o/r",
        "stars": 0,
        "forks": 0,
        "language": info["language"],
        "description": "",
    }
    subprocess.run(
        ["git", "-C", str(local_repo), "remote", "add", "origin", "git@github.com:acme/widget.git"],
        check=True,
        env=git_env,
    )
    golden(
        "local_git_info",
        {"info_ssh": lg.get_repo_info("o", "r"), "contributors": lg.get_contributors()},
    )


def test_prs_and_issues_from_commits(lg, golden):
    commits = lg.get_commits()
    golden(
        "local_git_trailers",
        {"prs": lg.get_prs_from_commits(commits), "issues": lg.get_issues_from_commits(commits)},
    )


def test_prs_from_commits_uses_diff_stats():
    commit = {
        "sha": "abc1234",
        "message": "pkg: thing",
        "created_at": "t",
        "body": "Change-Id: I9\nReviewed-on: https://r/+/77",
        "diff": {"total_additions": 5, "total_deletions": 2, "file_diffs": [{"filename": "f"}]},
    }
    pr = LocalGitScraper.get_prs_from_commits(None, [commit])[0]
    assert (pr["number"], pr["additions"], pr["deletions"]) == (77, 5, 2)
    assert pr["file_diffs"] == [{"filename": "f"}]
    assert pr["author"] == {"login": "", "url": ""}
    assert pr["body"] == ""


@pytest.mark.parametrize("fetch_diffs", [False, True])
def test_scrape(lg, golden, fetch_diffs):
    golden(f"local_git_scrape_diffs_{fetch_diffs}", lg.scrape("o", "r", fetch_diffs=fetch_diffs))


def test_scrape_flags(lg):
    data = lg.scrape("o", "r", limit=1, skip_local_prs=True, skip_local_issues=True, verbose=False)
    assert data["prs"] == [] and data["issues"] == []
    assert len(data["commits"]) == 1
    only_prs = lg.scrape("o", "r", skip_local_issues=True, verbose=False)
    assert only_prs["issues"] == [] and len(only_prs["prs"]) == 2


def test_parse_numstat_and_status_helpers():
    files, langs, adds, dels = LocalGitScraper._parse_numstat_lines(
        "3\t1\ta.py\n-\t-\tb.bin\nbad line\n\n2\t2\tc.s",
        {"a.py": "added"},
    )
    assert [f["status"] for f in files] == ["added", "modified", "modified"]
    assert langs == {"Python": 4, "Other": 0, "Assembly": 4}
    assert (adds, dels) == (5, 3)
    assert LocalGitScraper._git_status_to_api("R100") == "renamed"
    assert LocalGitScraper._git_status_to_api("x") == "modified"


def test_split_patches():
    lines = ["diff --git a/x b/x", "+1", "diff --git a/old b/new", "-2"]
    assert LocalGitScraper._split_patches(lines) == {
        "x": "diff --git a/x b/x\n+1",
        "new": "diff --git a/old b/new\n-2",
    }
    assert LocalGitScraper._split_patches(["junk"]) == {}


def test_run_git_error(local_repo):
    with pytest.raises(subprocess.CalledProcessError):
        local_git._run_git(str(local_repo), ["no-such-command"])


def test_issue_urls_use_real_owner_repo(lg, local_repo, git_env):
    """Issue stubs link to the ingested repo, never a hard-coded golang/go."""
    commits = lg.get_commits()
    urls = {i["url"] for i in lg.get_issues_from_commits(commits, owner="acme", repo="widget")}
    assert urls and all(u.startswith("https://github.com/acme/widget/issues/") for u in urls)
    assert all(i["url"] == "" for i in lg.get_issues_from_commits(commits))
    subprocess.run(
        ["git", "-C", str(local_repo), "remote", "add", "origin", "git@github.com:org/proj.git"],
        check=True,
        env=git_env,
    )
    urls = {i["url"] for i in lg.get_issues_from_commits(commits)}
    assert all(u.startswith("https://github.com/org/proj/issues/") for u in urls)


def test_github_merge_and_squash_commits_become_prs(lg):
    """Offline ingestion of a GitHub-hosted repo recovers merged PRs from subjects."""
    commits = [
        {
            "sha": "m1",
            "message": "Merge pull request #12 from acme/feature",
            "body": "Add the feature\n\nFixes #3",
            "created_at": "2026-01-02T00:00:00Z",
            "author": {"login": "alice", "url": ""},
            "diff": {"total_additions": 4, "total_deletions": 1, "file_diffs": [{"filename": "a"}]},
        },
        {"sha": "s1", "message": "fix: typo (#7)", "body": "", "created_at": "t"},
        {"sha": "s2", "message": "fix: typo again (#7)", "body": "", "created_at": "t"},
        {"sha": "n1", "message": "plain commit #5 in the middle", "body": "", "created_at": "t"},
    ]
    prs = lg.get_prs_from_commits(commits, owner="acme", repo="widget")
    assert [(p["number"], p["title"], p["url"]) for p in prs] == [
        (12, "Add the feature", "https://github.com/acme/widget/pull/12"),
        (7, "fix: typo (#7)", "https://github.com/acme/widget/pull/7"),
    ]
    assert prs[0]["state"] == "merged" and prs[0]["merged_at"] == "2026-01-02T00:00:00Z"
    assert (prs[0]["additions"], prs[0]["deletions"], prs[0]["related_issues"]) == (4, 1, [3])
    assert lg.get_prs_from_commits(commits[1:2])[0]["url"] == ""  # no owner/repo, no origin
