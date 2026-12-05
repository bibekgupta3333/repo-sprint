"""Core local scraper module — mirrors the Scraper interface for local git repos.

Combines LocalGitScraper (commits/diffs) with the existing API Scraper
(issues/PRs) for hybrid ingestion.
"""

from __future__ import annotations

import logging

from sprint_common.ingest.local_git import LocalGitScraper
from sprint_common.ingest.shared import write_repo_json

from .scraper import Scraper, link_issues_to_pull_requests

logger = logging.getLogger(__name__)


def _merge_by_number(primary: list[dict], fallback: list[dict]) -> list[dict]:
    """``primary`` first, then ``fallback`` items whose number is not in ``primary``."""
    taken = {item["number"] for item in primary}
    return primary + [item for item in fallback if item["number"] not in taken]


class LocalScraper:
    """Hybrid scraper: local git for commits/diffs, GitHub API for issues/PRs.

    Implements the same ``ingest()`` → ``save()`` interface as
    :class:`~sprint_common.ingest.core.scraper.Scraper` so the downstream
    pipeline (Analyzer, Processor, SprintPreprocessor, ChromaFormatter)
    works without changes.
    """

    def __init__(
        self,
        repo_path: str,
        git: LocalGitScraper | None = None,
        api: Scraper | None = None,
    ):
        """
        Args:
            repo_path: Absolute or relative path to the local git clone.
            git: Optional pre-built local git scraper (defaults to one for ``repo_path``).
            api: Optional GitHub API scraper used for issues/PRs only.
        """
        self.git = git or LocalGitScraper(repo_path)
        self.api = api or Scraper()

    # ------------------------------------------------------------------ #
    #  Public interface                                                   #
    # ------------------------------------------------------------------ #

    def ingest(
        self,
        owner: str,
        repo: str,
        issues_limit: int = 50,
        prs_limit: int = 50,
        commits_limit: int | None = None,
        commit_since: str | None = None,
        commit_until: str | None = None,
        fetch_diffs: bool = False,
        offline: bool = False,
        verbose: bool = True,
        skip_local_prs: bool = False,
        skip_local_issues: bool = False,
    ) -> dict | None:
        """Ingest repository data using hybrid local + API approach.

        - **Commits & diffs** come from the local git clone (no rate limit).
        - **Issues & PRs** come from the GitHub API (low call volume).

        When ``offline=True``, the API is skipped entirely and issues/PRs
        come only from commit trailers.

        Returns the same ``RepoData`` dict schema as ``Scraper.ingest()``.
        """
        if verbose:
            mode = "offline" if offline else "hybrid (local commits + API issues/PRs)"
            print(f"\nIngesting {owner}/{repo} in {mode} mode ...")
            print("\n--- Local Git: Commits & Diffs ---")

        local_data = self.git.scrape(
            owner=owner,
            repo=repo,
            fetch_diffs=fetch_diffs,
            since=commit_since,
            until=commit_until,
            limit=commits_limit,
            verbose=verbose,
            skip_local_prs=skip_local_prs,
            skip_local_issues=skip_local_issues,
        )
        if not local_data:
            logger.error("Failed to extract local git data")
            return None

        # local_data already contains PRs/issues from commit trailers
        local_issues = local_data.get("issues", [])
        local_prs = local_data.get("prs", [])

        if offline:
            issues, prs = local_issues, local_prs
            if verbose:
                print(
                    f"\n--- Offline mode: {len(local_prs)} PRs/CLs, "
                    f"{len(local_issues)} issues from commit trailers ---"
                )
        else:
            issues, prs = self._merge_api_issues_and_prs(
                owner, repo, local_issues, local_prs, issues_limit, prs_limit, verbose
            )

        result = {
            "owner": owner,
            "name": repo,
            "url": local_data.get("url", f"https://github.com/{owner}/{repo}"),
            "description": local_data.get("description", ""),
            "stars": local_data.get("stars", 0),
            "forks": local_data.get("forks", 0),
            "language": local_data.get("language", ""),
            "issues": issues,
            "prs": prs,
            "commits": local_data["commits"],
            "commit_diffs": local_data.get("commit_diffs", []),
        }

        if verbose:
            print(
                f"\n  Total: {len(result['commits'])} commits, "
                f"{len(result['issues'])} issues, {len(result['prs'])} PRs, "
                f"{len(result['commit_diffs'])} diffs"
            )
        return result

    def save(self, repo_data: dict, output_dir: str = "data/raw") -> str:
        """Save ingested data to JSON — same file layout as ``Scraper.save()``."""
        filename = write_repo_json(repo_data, output_dir)
        print(f"  Saved to {filename}")
        return filename

    # ------------------------------------------------------------------ #
    #  Helpers                                                            #
    # ------------------------------------------------------------------ #

    def _merge_api_issues_and_prs(
        self,
        owner: str,
        repo: str,
        local_issues: list[dict],
        local_prs: list[dict],
        issues_limit: int,
        prs_limit: int,
        verbose: bool,
    ) -> tuple[list[dict], list[dict]]:
        """Fetch issues/PRs from the API (API wins, local fills gaps) and link them."""
        if verbose:
            print("\n--- GitHub API: Issues & PRs (batch fetch) ---")

        issues, prs = local_issues, local_prs
        try:
            api_issues, api_prs = self.api.get_issues_and_prs(
                owner, repo, issues_limit=issues_limit, prs_limit=prs_limit
            )
            if verbose:
                print(f"  API issues fetched: {len(api_issues)}")
                print(f"  API PRs fetched: {len(api_prs)}")
            issues = _merge_by_number(api_issues, local_issues)
            prs = _merge_by_number(api_prs, local_prs)
        except Exception as e:
            logger.warning(
                "Could not fetch issues/PRs via API: %s. Using %d issues, %d PRs "
                "from commit trailers",
                e,
                len(local_issues),
                len(local_prs),
            )

        link_issues_to_pull_requests(issues, prs)

        # Ensure PR sub-fields expected by downstream
        for pr in prs:
            pr.setdefault("commits", [])
            pr.setdefault("file_diffs", [])
        return issues, prs
