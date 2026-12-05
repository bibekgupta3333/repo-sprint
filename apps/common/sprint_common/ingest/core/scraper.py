"""Core GitHub REST scraper with throttling and rate-limit retries."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from datetime import datetime

import requests

from sprint_common.ingest.shared import (
    github_token,
    link_issues_to_pull_requests,
    parse_pr_file,
    write_repo_json,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Scraper",
    "link_issues_to_pull_requests",
    "parse_author",
    "parse_commit",
    "parse_issue",
    "parse_pr",
    "parse_pr_from_issue",
]

# GitHub REST API limits page-based pagination to 1000 results
# (10 pages x 100 per_page).  This constant caps the inner loop.
_MAX_PAGES_PER_WINDOW = 10
_PAGE_SIZE = 100


# --------------------------------------------------------------------------- #
#  Record parsers (pure)                                                      #
# --------------------------------------------------------------------------- #


def parse_author(user_data: dict | None) -> dict:
    """Extract author information."""
    if not user_data:
        return {"login": "unknown", "url": ""}
    return {"login": user_data.get("login", "unknown"), "url": user_data.get("html_url", "")}


def _truncated_body(item: dict) -> str | None:
    body = item.get("body")
    return body[:500] if body else None


def _label_names(item: dict) -> list[str]:
    return [label["name"] for label in item.get("labels", [])]


def parse_issue(issue_data: dict) -> dict:
    """Parse issue from GitHub API."""
    closed = issue_data.get("closed_at")
    closed_at = datetime.fromisoformat(closed.replace("Z", "+00:00")) if closed else None

    return {
        "number": issue_data["number"],
        "title": issue_data["title"],
        "state": issue_data["state"],
        "created_at": issue_data["created_at"],
        "updated_at": issue_data["updated_at"],
        "closed_at": closed_at.isoformat() if closed_at else None,
        "author": parse_author(issue_data.get("user")),
        "url": issue_data["html_url"],
        "labels": _label_names(issue_data),
        "body": _truncated_body(issue_data),
        "related_prs": [],
    }


def _pr_record(item: dict, merged_at: str | None, additions: int, deletions: int) -> dict:
    return {
        "number": item["number"],
        "title": item["title"],
        "state": item["state"],
        "created_at": item["created_at"],
        "updated_at": item["updated_at"],
        "merged_at": merged_at,
        "closed_at": item.get("closed_at"),
        "author": parse_author(item.get("user")),
        "url": item["html_url"],
        "labels": _label_names(item),
        "body": _truncated_body(item),
        "additions": additions,
        "deletions": deletions,
        "commits": [],
        "file_diffs": [],
    }


def parse_pr(pr_data: dict) -> dict:
    """Parse pull request from GitHub API."""
    return _pr_record(
        pr_data,
        merged_at=pr_data.get("merged_at"),
        additions=pr_data.get("additions", 0),
        deletions=pr_data.get("deletions", 0),
    )


def parse_pr_from_issue(item: dict) -> dict:
    """Parse PR data from the ``/issues`` endpoint response.

    The ``/issues`` endpoint includes a ``pull_request`` sub-object with
    ``merged_at``.  ``additions``/``deletions`` are not available and
    default to 0.
    """
    return _pr_record(
        item,
        merged_at=item.get("pull_request", {}).get("merged_at"),
        additions=0,
        deletions=0,
    )


def parse_commit(commit_data: dict) -> dict:
    """Parse commit from GitHub API."""
    commit_info = commit_data.get("commit", {})
    author_info = commit_info.get("author", {})

    full_sha = commit_data.get("sha", "") or ""
    return {
        "sha": full_sha[:7] if full_sha else "",
        "sha_full": full_sha,
        "message": commit_info.get("message", "").split("\n")[0][:200],
        "author": parse_author(commit_data.get("author")),
        "created_at": author_info.get("date", datetime.now().isoformat()),
        "url": commit_data.get("html_url", ""),
    }


# --------------------------------------------------------------------------- #
#  Scraper                                                                    #
# --------------------------------------------------------------------------- #


class Scraper:
    """GitHub API scraper with rate-limit resilience.

    Every request goes through :meth:`get`, which throttles, retries on
    rate limits / connection errors and returns ``None`` instead of raising.
    """

    BASE_URL = "https://api.github.com"

    def __init__(self, throttle_delay: float = 0.1, max_retries: int = 3):
        """Initialize scraper.

        Args:
            throttle_delay: Seconds to wait between successive
                API calls (prevents bursting into rate limits).
            max_retries: Number of times to retry on 429/403
                rate-limit errors before giving up.
        """
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "ResearchBot/1.0",
            }
        )
        self.throttle_delay = throttle_delay
        self.max_retries = max_retries
        self._last_request_time: float = 0.0

        token = github_token()
        if token:
            self.session.headers["Authorization"] = f"token {token}"
            logger.info("Using GITHUB_TOKEN (5,000 requests/hr)")
        else:
            logger.warning(
                "No GITHUB_TOKEN set — rate limit is 60 requests/hr. "
                "Set GITHUB_TOKEN or GH_TOKEN for 5,000/hr."
            )

    # ---------------------------------------------------------- #
    #  Throttled + retrying HTTP GET                              #
    # ---------------------------------------------------------- #

    def _throttle(self) -> None:
        """Enforce minimum delay between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.throttle_delay:
            time.sleep(self.throttle_delay - elapsed)

    @staticmethod
    def _rate_limit_wait(response) -> float:
        """Compute how long to wait from rate-limit headers.

        GitHub sends either ``Retry-After`` (seconds) or
        ``x-ratelimit-reset`` (UTC epoch) on 429/403.
        """
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), 1.0)
            except ValueError:
                pass

        reset_epoch = response.headers.get("x-ratelimit-reset")
        if reset_epoch:
            try:
                return max(float(reset_epoch) - time.time(), 1.0)
            except ValueError:
                pass

        return 0.0  # no header found

    @staticmethod
    def _is_rate_limited(response) -> bool:
        if response.status_code == 429:
            return True
        return (
            response.status_code == 403 and response.headers.get("x-ratelimit-remaining", "") == "0"
        )

    def get(self, url: str, params: dict | None = None):
        """Make GET request with rate-limit retry.

        On 429 or 403 (rate limit), the method reads
        GitHub's ``Retry-After`` / ``x-ratelimit-reset``
        headers and sleeps accordingly.  If no header is
        present it uses exponential backoff (2 / 4 / 8 s).
        Returns the decoded JSON, or ``None`` on 404/500/422 or failure.
        """
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                response = self.session.get(url, params=params, timeout=30)
                self._last_request_time = time.time()

                if response.status_code in (404, 500):
                    return None

                if self._is_rate_limited(response):
                    if attempt < self.max_retries:
                        wait = self._rate_limit_wait(response)
                        if wait <= 0:
                            wait = 2 ** (attempt + 1)  # exponential backoff fallback
                        logger.warning(
                            "Rate limited — waiting %.0fs (retry %d/%d)",
                            wait,
                            attempt + 1,
                            self.max_retries,
                        )
                        time.sleep(wait)
                        continue
                    logger.warning("Rate limit: retries exhausted, skipping")
                    return None

                if response.status_code == 422:  # pagination limit
                    return None

                response.raise_for_status()
                return response.json()

            except requests.exceptions.ConnectionError:
                if attempt < self.max_retries:
                    wait = 2 ** (attempt + 1)
                    logger.warning("Connection error — retrying in %ss", wait)
                    time.sleep(wait)
                    continue
                logger.warning("Connection error: retries exhausted")
                return None
            except Exception as e:
                logger.warning("Request failed: %s", e)
                return None
        return None

    def _repo_url(self, owner: str, repo: str, suffix: str = "") -> str:
        return f"{self.BASE_URL}/repos/{owner}/{repo}{suffix}"

    def _iter_pages(self, url: str, params: dict, max_pages: int | None = None) -> Iterator[list]:
        """Yield successive non-empty pages of ``_PAGE_SIZE`` items.

        ``params`` must already contain a ``"page"`` key (its position in the
        query string is preserved).  Stops on an empty/failed page, after a
        short page, or after ``max_pages``.  Lazy: the next page is only
        requested when the caller asks for it.
        """
        page = 1
        while max_pages is None or page <= max_pages:
            data = self.get(url, {**params, "page": page})
            if not data:
                return
            yield data
            if len(data) < _PAGE_SIZE:
                return
            page += 1

    def _collect(
        self,
        url: str,
        params: dict,
        parse: Callable[[dict], dict],
        limit: int,
        what: str,
        keep: Callable[[dict], bool] = lambda _item: True,
    ) -> list[dict]:
        """Parse up to ``limit`` kept items across pages, skipping parse errors."""
        out: list[dict] = []
        if limit <= 0:
            return out
        for data in self._iter_pages(url, params):
            for item in data:
                if len(out) >= limit:
                    break
                if not keep(item):
                    continue
                try:
                    out.append(parse(item))
                except Exception as e:
                    logger.warning("Failed to parse %s: %s", what, e)
            if len(out) >= limit:
                break
        return out

    def get_issues(self, owner: str, repo: str, limit: int = 50) -> list[dict]:
        """Fetch issues (items carrying ``pull_request`` are skipped)."""
        return self._collect(
            self._repo_url(owner, repo, "/issues"),
            {"state": "all", "per_page": _PAGE_SIZE, "page": 1, "direction": "desc"},
            parse_issue,
            limit,
            "issue",
            keep=lambda item: "pull_request" not in item,
        )

    def get_prs(self, owner: str, repo: str, limit: int = 50) -> list[dict]:
        """Fetch pull requests."""
        return self._collect(
            self._repo_url(owner, repo, "/pulls"),
            {"state": "all", "per_page": _PAGE_SIZE, "page": 1},
            parse_pr,
            limit,
            "PR",
        )

    def get_issues_and_prs(
        self,
        owner: str,
        repo: str,
        issues_limit: int = 50,
        prs_limit: int = 50,
    ) -> tuple[list[dict], list[dict]]:
        """Fetch issues and PRs via the ``/issues`` endpoint.

        GitHub limits page-based pagination to 1000 results
        (10 pages x 100 per_page).  To retrieve more, this method
        uses **date-based windowing**: it sorts by ``updated``
        ascending and advances a ``since`` cursor each time a
        10-page window is exhausted, effectively removing the
        1000-item ceiling.

        Phase 1 — ``/issues`` (returns both issues and PRs):
            Collects parsed issues and raw PR items.

        Phase 2 — ``/pulls`` (up to 1000 most-recent PRs):
            Enriches PR items with full metadata
            (``additions``, ``deletions``).  Any PRs beyond the
            ``/pulls`` window are parsed from the ``/issues`` data
            (``merged_at`` is available; ``additions``/``deletions``
            default to 0).

        Returns:
            ``(issues, prs)`` tuple.
        """
        issues, pr_raw = self._collect_issue_windows(owner, repo, issues_limit, prs_limit)
        prs = self._enrich_prs(owner, repo, pr_raw)
        return issues, prs

    def _collect_issue_windows(
        self, owner: str, repo: str, issues_limit: int, prs_limit: int
    ) -> tuple[list[dict], dict[int, dict]]:
        """Phase 1: walk ``/issues`` in ``since``-windows; return (issues, raw PR items)."""
        issues: list[dict] = []
        pr_raw: dict[int, dict] = {}  # number -> raw /issues item
        seen_numbers: set[int] = set()  # dedup across windows
        since_cursor: str | None = None
        url = self._repo_url(owner, repo, "/issues")

        def full() -> bool:
            return len(issues) >= issues_limit and len(pr_raw) >= prs_limit

        while not full():
            params: dict = {
                "state": "all",
                "per_page": _PAGE_SIZE,
                "page": 1,
                "sort": "updated",
                "direction": "asc",
            }
            if since_cursor:
                params["since"] = since_cursor
            last_updated: str | None = None
            new_in_window = 0

            for data in self._iter_pages(url, params, max_pages=_MAX_PAGES_PER_WINDOW):
                for item in data:
                    num = item["number"]
                    if num in seen_numbers:
                        continue
                    seen_numbers.add(num)
                    new_in_window += 1
                    last_updated = item.get("updated_at")

                    if "pull_request" in item:
                        if len(pr_raw) < prs_limit:
                            pr_raw[num] = item
                    elif len(issues) < issues_limit:
                        try:
                            issues.append(parse_issue(item))
                        except Exception as e:
                            logger.warning("Failed to parse issue: %s", e)

                if len(data) < _PAGE_SIZE:
                    last_updated = None  # last page — window exhausted
                    break
                if full():
                    break

            # Decide whether to open a new window.
            if last_updated is None or new_in_window == 0:
                break  # API exhausted / partial page, or stuck on no new items
            since_cursor = last_updated
            print(
                f"    ... {len(issues)} issues, "
                f"{len(pr_raw)} PRs so far "
                f"(windowing past {since_cursor})"
            )
        return issues, pr_raw

    def _enrich_prs(self, owner: str, repo: str, pr_raw: dict[int, dict]) -> list[dict]:
        """Phase 2: parse PRs from ``/pulls``; fall back to ``/issues`` data."""
        prs: list[dict] = []
        if not pr_raw:
            return prs

        needed = set(pr_raw.keys())
        enriched: set[int] = set()
        url = self._repo_url(owner, repo, "/pulls")
        params = {"state": "all", "per_page": _PAGE_SIZE, "page": 1}
        for data in self._iter_pages(url, params, max_pages=_MAX_PAGES_PER_WINDOW):
            for item in data:
                num = item["number"]
                if num in needed and num not in enriched:
                    try:
                        prs.append(parse_pr(item))
                        enriched.add(num)
                    except Exception as e:
                        logger.warning("Failed to parse PR: %s", e)
            if len(enriched) >= len(needed):
                break

        missing = needed - enriched
        if missing:
            print(
                f"  Note: {len(missing)} PR(s) enriched "
                "from /issues data "
                "(missing additions/deletions)"
            )
            for num in missing:
                try:
                    prs.append(parse_pr_from_issue(pr_raw[num]))
                except Exception as e:
                    logger.warning("Failed to parse PR #%s: %s", num, e)
        return prs

    def get_commits(
        self,
        owner: str,
        repo: str,
        limit: int = 50,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict]:
        """Fetch commits, optionally bounded by ``since``/``until``."""
        params: dict = {"per_page": _PAGE_SIZE, "page": 1}
        if since:
            params["since"] = since
        if until:
            params["until"] = until
        return self._collect(
            self._repo_url(owner, repo, "/commits"), params, parse_commit, limit, "commit"
        )

    def get_pull_commits(self, owner: str, repo: str, pr_number: int) -> list[dict]:
        """Fetch commits for a pull request (paginated)."""
        url = self._repo_url(owner, repo, f"/pulls/{pr_number}/commits")
        commits: list[dict] = []
        for data in self._iter_pages(url, {"per_page": _PAGE_SIZE, "page": 1}):
            for item in data:
                try:
                    commits.append(parse_commit(item))
                except Exception as e:
                    logger.warning("Failed to parse PR #%s commit: %s", pr_number, e)
        return commits

    def get_pull_files(self, owner: str, repo: str, pr_number: int) -> list[dict]:
        """Fetch per-file patches for a pull request (paginated)."""
        url = self._repo_url(owner, repo, f"/pulls/{pr_number}/files")
        return [
            parse_pr_file(item)
            for data in self._iter_pages(url, {"per_page": _PAGE_SIZE, "page": 1})
            for item in data
        ]

    def ingest(
        self,
        owner: str,
        repo: str,
        issues_limit: int = 50,
        prs_limit: int = 50,
        commits_limit: int = 50,
        commit_since: str | None = None,
        commit_until: str | None = None,
    ) -> dict | None:
        """Download all data for a repository (``None`` if the repo is unreachable)."""
        repo_data = self.get(self._repo_url(owner, repo))
        if not repo_data:
            return None

        print(f"\nFetching {owner}/{repo}...")
        issues = self.get_issues(owner, repo, limit=issues_limit)
        print(f"  Issues: {len(issues)}")

        prs = self.get_prs(owner, repo, limit=prs_limit)
        print(f"  PRs: {len(prs)}")

        commits = self.get_commits(
            owner, repo, limit=commits_limit, since=commit_since, until=commit_until
        )
        print(f"  Commits: {len(commits)}")

        link_issues_to_pull_requests(issues, prs)

        return {
            "owner": owner,
            "name": repo,
            "url": repo_data["html_url"],
            "description": repo_data.get("description"),
            "stars": repo_data["stargazers_count"],
            "forks": repo_data["forks_count"],
            "language": repo_data.get("language"),
            "issues": issues,
            "prs": prs,
            "commits": commits,
            "commit_diffs": [],  # populated by the ingest CLI when --diffs is used
        }

    def save(self, repo_data: dict, output_dir: str = "data/raw") -> str:
        """Save to ``<output_dir>/<owner>_<name>.json``."""
        filename = write_repo_json(repo_data, output_dir)
        print(f"Saved to {filename}\n")
        return filename
