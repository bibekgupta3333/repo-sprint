"""Simple GitHub scraper for a single repository (plain ``requests``, no retries)."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from typing import TypedDict

import requests

from sprint_common.ingest.shared import (
    BASE_EXT_TO_LANG,
    github_token,
    link_issues_to_pull_requests,
    parse_pr_file,
)

logger = logging.getLogger(__name__)

# ``_get`` never requests more than this many pages per endpoint.
_MAX_PAGES = 5


class IssueData(TypedDict):
    """GitHub issue data."""

    number: int
    title: str
    body: str
    state: str
    created_at: str
    updated_at: str
    labels: list


class PRData(TypedDict):
    """GitHub pull request data."""

    number: int
    title: str
    body: str
    state: str
    created_at: str
    updated_at: str
    additions: int
    deletions: int
    labels: list


class CommitData(TypedDict):
    """GitHub commit data."""

    sha: str
    message: str
    author: str
    created_at: str


class FileDiffData(TypedDict):
    """Per-file diff data."""

    filename: str
    status: str
    additions: int
    deletions: int
    changes: int
    patch: str


class CommitDiffData(TypedDict):
    """Detailed commit diff data."""

    sha: str
    message: str
    author: str
    created_at: str
    total_additions: int
    total_deletions: int
    files_changed: int
    file_diffs: list[FileDiffData]
    language_breakdown: dict


class RepoData(TypedDict):
    """GitHub repository data."""

    owner: str
    name: str
    url: str
    stars: int
    forks: int
    language: str
    description: str
    issues: list[IssueData]
    prs: list[PRData]
    commits: list[CommitData]
    commit_diffs: list[CommitDiffData]


# --------------------------------------------------------------------------- #
#  Pure helpers                                                               #
# --------------------------------------------------------------------------- #


def _language_for(filename: str) -> str:
    """Map a filename to a language label (last dot-suffix, lower-cased)."""
    file_ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
    return BASE_EXT_TO_LANG.get(file_ext, "Other")


def _commit_file_entry(file_info: dict) -> dict:
    """Normalise one ``files`` entry of a ``/commits/{sha}`` response.

    Unlike :func:`~sprint_common.ingest.shared.parse_pr_file` this requires
    ``filename`` and keeps a ``None`` patch as ``None``.
    """
    additions = file_info.get("additions", 0)
    deletions = file_info.get("deletions", 0)
    return {
        "filename": file_info["filename"],
        "status": file_info.get("status", "modified"),
        "additions": additions,
        "deletions": deletions,
        "changes": file_info.get("changes", additions + deletions),
        "patch": file_info.get("patch", ""),
    }


def _commit_diff_from_payload(commit: dict) -> CommitDiffData:
    """Build a ``CommitDiffData`` record from a ``/commits/{sha}`` payload."""
    file_diffs = []
    language_breakdown: dict[str, int] = defaultdict(int)
    total_additions = 0
    total_deletions = 0

    for file_info in commit.get("files", []):
        entry = _commit_file_entry(file_info)
        language_breakdown[_language_for(entry["filename"])] += (
            entry["additions"] + entry["deletions"]
        )
        total_additions += entry["additions"]
        total_deletions += entry["deletions"]
        file_diffs.append(entry)

    return {
        "sha": commit["sha"][:7],
        "message": commit["commit"]["message"].split("\n")[0],
        "author": commit["commit"]["author"]["name"],
        "created_at": commit["commit"]["author"]["date"],
        "total_additions": total_additions,
        "total_deletions": total_deletions,
        "files_changed": len(file_diffs),
        "file_diffs": file_diffs,
        "language_breakdown": dict(language_breakdown),
    }


def _unique_commit_shas(commits: list[dict], prs: list[dict]) -> list[str]:
    """Full SHAs of repo commits then PR commits, de-duplicated by 7-char prefix."""
    ordered: list[str] = []
    seen_short: set[str] = set()
    for c in [*commits, *(c for pr in prs for c in pr.get("commits") or [])]:
        full = (c.get("sha_full") or c.get("sha") or "").strip()
        if full and full[:7] not in seen_short:
            seen_short.add(full[:7])
            ordered.append(full)
    return ordered


def _attach_diffs(commits: list[dict], prs: list[dict], diff_by_short: dict[str, dict]) -> None:
    """Set ``commit['diff']`` on repo and PR commits from a short-SHA lookup."""
    for c in commits:
        c["diff"] = diff_by_short.get((c.get("sha") or "")[:7])
    for pr in prs:
        for c in pr.get("commits") or []:
            c["diff"] = diff_by_short.get((c.get("sha") or "")[:7])


# --------------------------------------------------------------------------- #
#  Scraper                                                                    #
# --------------------------------------------------------------------------- #


class GitHubScraper:
    """Scrape one repository's issues, PRs, commits and (optionally) diffs.

    Uses plain ``requests.get`` with at most five pages per endpoint; see
    :class:`~sprint_common.ingest.core.scraper.Scraper` for the throttled,
    retrying scraper used by the CLIs.
    """

    BASE_URL = "https://api.github.com"

    def __init__(self, per_page: int = 50):
        self.per_page = per_page
        self.headers = {"Accept": "application/vnd.github.v3+json"}
        token = github_token()
        if token:
            self.headers["Authorization"] = f"token {token}"

    def _get(self, endpoint: str, params: dict | None = None) -> list:
        """Fetch paginated data from GitHub API (raises on non-200 except 422)."""
        url = f"{self.BASE_URL}{endpoint}"
        all_data = []
        for page in range(1, _MAX_PAGES + 1):
            parms = params or {}  # NB: a non-empty ``params`` dict is mutated in place
            parms["page"] = page
            parms["per_page"] = self.per_page

            resp = requests.get(url, headers=self.headers, params=parms, timeout=10)
            if resp.status_code == 422:
                break
            if resp.status_code != 200:
                resp.raise_for_status()

            data = resp.json()
            if not data:
                break
            all_data.extend(data)
        return all_data

    # -- record parsers -------------------------------------------------- #

    def _parse_issue(self, issue: dict) -> IssueData:
        """Parse GitHub issue."""
        return {
            "number": issue["number"],
            "title": issue["title"],
            "body": issue["body"] or "",
            "state": issue["state"],
            "created_at": issue["created_at"],
            "updated_at": issue["updated_at"],
            "labels": [label["name"] for label in issue.get("labels", [])],
            "related_prs": [],
        }

    def _parse_pr(self, pr: dict) -> PRData:
        """Parse GitHub pull request (``merged_at`` is not kept)."""
        return {
            "number": pr["number"],
            "title": pr["title"],
            "body": pr["body"] or "",
            "state": pr["state"],
            "created_at": pr["created_at"],
            "updated_at": pr["updated_at"],
            "additions": pr.get("additions", 0),
            "deletions": pr.get("deletions", 0),
            "labels": [label["name"] for label in pr.get("labels", [])],
            "url": pr.get("html_url", ""),
            "commits": [],
            "file_diffs": [],
        }

    def _parse_commit(self, commit: dict) -> CommitData:
        """Parse GitHub commit (author is the git author *name*, not a login)."""
        full_sha = commit.get("sha", "") or ""
        return {
            "sha": full_sha[:7] if full_sha else "",
            "sha_full": full_sha,
            "message": commit["commit"]["message"].split("\n")[0],
            "author": commit["commit"]["author"]["name"],
            "created_at": commit["commit"]["author"]["date"],
            "url": commit.get("html_url", ""),
        }

    def _extract_language_from_filename(self, filename: str) -> str:
        """Extract language from filename extension."""
        return _language_for(filename)

    # -- public API ------------------------------------------------------ #

    def get_commit_diff(self, owner: str, repo: str, commit_sha: str) -> CommitDiffData | None:
        """Fetch detailed diff for a single commit (``None`` on blank SHA or error)."""
        if not (commit_sha or "").strip():
            return None
        try:
            url = f"{self.BASE_URL}/repos/{owner}/{repo}/commits/{commit_sha}"
            resp = requests.get(url, headers=self.headers, timeout=30)
            resp.raise_for_status()
            return _commit_diff_from_payload(resp.json())
        except Exception as e:
            logger.warning("Could not fetch diff for %s: %s", commit_sha, e)
            return None

    def scrape(
        self,
        owner: str,
        repo: str,
        fetch_diffs: bool = False,
        pr_diff_limit: int = 20,
    ) -> RepoData | None:
        """Scrape a single repository; ``None`` if the repo metadata request fails."""
        print(f"Scraping {owner}/{repo}...")
        base = f"/repos/{owner}/{repo}"

        try:
            repo_info = requests.get(
                f"{self.BASE_URL}{base}", headers=self.headers, timeout=10
            ).json()
        except Exception as e:
            logger.error("Error fetching repo info: %s", e)
            return None

        issues = self._fetch_records(
            "issues",
            f"{base}/issues",
            {"state": "all", "pullRequest": False},
            self._parse_issue,
            keep=lambda i: "pull_request" not in i,
        )
        prs = self._fetch_records("PRs", f"{base}/pulls", {"state": "all"}, self._parse_pr)
        link_issues_to_pull_requests(issues, prs)
        commits = self._fetch_records("commits", f"{base}/commits", None, self._parse_commit)

        commit_diffs: list = []
        if fetch_diffs:
            self._attach_pr_details(base, prs, pr_diff_limit)
            commit_diffs = self._fetch_commit_diffs(owner, repo, commits, prs)
        else:
            _attach_diffs(commits, prs, {})

        return {
            "owner": owner,
            "name": repo,
            "url": repo_info.get("html_url", ""),
            "stars": repo_info.get("stargazers_count", 0),
            "forks": repo_info.get("forks_count", 0),
            "language": repo_info.get("language", ""),
            "description": repo_info.get("description", ""),
            "issues": issues,
            "prs": prs,
            "commits": commits,
            "commit_diffs": commit_diffs,
        }

    # -- scrape steps ---------------------------------------------------- #

    def _fetch_records(
        self,
        label: str,
        endpoint: str,
        params: dict | None,
        parse: Callable[[dict], dict],
        keep: Callable[[dict], bool] = lambda _item: True,
    ) -> list[dict]:
        """Fetch + parse one endpoint; any failure yields ``[]`` with a warning."""
        print(f"  Fetching {label}...")
        try:
            return [parse(item) for item in self._get(endpoint, params) if keep(item)]
        except Exception as e:
            logger.warning("Could not fetch %s: %s", label, e)
            return []

    def _attach_pr_details(self, base: str, prs: list[dict], pr_diff_limit: int) -> None:
        """Fill ``commits`` and ``file_diffs`` for the first ``pr_diff_limit`` PRs."""
        if pr_diff_limit > 0:
            print(f"  Fetching PR commits and file lists (up to {pr_diff_limit} PRs)...")
            for pr in prs[:pr_diff_limit]:
                raw_pc = self._get(f"{base}/pulls/{pr['number']}/commits", {})
                pr["commits"] = [self._parse_commit(c) for c in raw_pc]
                raw_files = self._get(f"{base}/pulls/{pr['number']}/files", {})
                pr["file_diffs"] = [parse_pr_file(item) for item in raw_files]
        for pr in prs[max(pr_diff_limit, 0) :]:
            pr.setdefault("commits", [])
            pr.setdefault("file_diffs", [])

    def _fetch_commit_diffs(
        self, owner: str, repo: str, commits: list[dict], prs: list[dict]
    ) -> list[dict]:
        """Fetch one diff per unique commit and attach it to repo/PR commits."""
        ordered_shas = _unique_commit_shas(commits, prs)
        print(f"  Fetching commit diffs for {len(ordered_shas)} unique commit(s)...")
        commit_diffs: list[dict] = []
        diff_by_short: dict[str, dict] = {}
        for i, sha in enumerate(ordered_shas, 1):
            diff = self.get_commit_diff(owner, repo, sha)
            if diff:
                short = diff["sha"][:7]
                if short not in diff_by_short:
                    diff_by_short[short] = diff
                    commit_diffs.append(diff)
            if i % 10 == 0 or i == len(ordered_shas):
                print(f"    Diffs fetched: {i}/{len(ordered_shas)}")
        _attach_diffs(commits, prs, diff_by_short)
        return commit_diffs
