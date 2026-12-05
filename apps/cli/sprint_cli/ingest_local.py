"""Hybrid ingestion: local git for commits/diffs + GitHub API for issues/PRs.

This script replaces ``python -m sprint_cli.ingest`` for local repository clones,
avoiding GitHub API rate limits for the expensive commit-diff operations
while still fetching issue and PR metadata from the API.

Usage:
    python -m sprint_cli.ingest_local repos/go --owner golang --repo go
    python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs
    python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs --days 30
    python -m sprint_cli.ingest_local repos/go --owner golang --repo go --offline --diffs
"""

from __future__ import annotations

import argparse
import re
import traceback
from pathlib import Path

from sprint_cli._shared import (
    BANNER,
    DEFAULT_OUTPUT_DIR,
    language_totals,
    print_banner,
    resolve_time_window,
    save_documents,
    save_sprints,
)
from sprint_common.ingest.core import Analyzer, Processor
from sprint_common.ingest.core.local_scraper import LocalScraper
from sprint_common.paths import PROJECT_ROOT

# 0 means "no limit" on the CLI; use a large sentinel so pagination loops
# continue until the API is exhausted.
_NO_LIMIT = 999_999

# Patterns that reference a PR number in commit messages:
# ``(#123)`` (squash-merge default) and ``Merge pull request #123 from ...``.
_PR_REF = re.compile(r"\(#(\d+)\)|Merge pull request #(\d+)")


def _load_env_files() -> None:
    """Load ``.env`` / ``.env.local`` from the project root (GITHUB_TOKEN, ...)."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    for env_name in (".env", ".env.local"):
        env_path = PROJECT_ROOT / env_name
        try:
            if env_path.exists():
                load_dotenv(env_path)
        except (PermissionError, OSError):
            pass


_load_env_files()


# --------------------------------------------------------------------------- #
#  Pure helpers                                                               #
# --------------------------------------------------------------------------- #


def _build_pr_commit_map(repo_data: dict) -> dict:
    """Map PR numbers to local commits and diffs.

    Parses PR numbers from commit messages using common GitHub patterns
    (``(#123)`` and ``Merge pull request #123 from ...``).

    Returns ``{pr_number: {'commits': [...], 'diffs': [...]}}``
    """
    diff_by_sha: dict = {}
    for d in repo_data.get("commit_diffs", []):
        short = (d.get("sha") or "")[:7]
        if short:
            diff_by_sha[short] = d

    pr_map: dict = {}
    for commit in repo_data.get("commits", []):
        msg = commit.get("message", "")
        for m in _PR_REF.finditer(msg):
            pr_num = int(m.group(1) or m.group(2))
            entry = pr_map.setdefault(pr_num, {"commits": [], "diffs": []})
            entry["commits"].append({"sha": commit.get("sha", ""), "message": msg[:200]})
            diff = diff_by_sha.get((commit.get("sha") or "")[:7])
            if diff:
                entry["diffs"].append(diff)

    return pr_map


def _apply_local_match(pr: dict, local: dict) -> None:
    """Copy matched commits/file diffs onto ``pr`` and backfill zero line counts."""
    pr["commits"] = local["commits"]
    all_files: list = []
    total_add = 0
    total_del = 0
    for d in local["diffs"]:
        all_files.extend(d.get("file_diffs", []))
        total_add += d.get("total_additions", 0)
        total_del += d.get("total_deletions", 0)
    pr["file_diffs"] = all_files
    if pr.get("additions", 0) == 0:
        pr["additions"] = total_add
    if pr.get("deletions", 0) == 0:
        pr["deletions"] = total_del


def _enrich_prs_from_api(
    owner: str,
    repo: str,
    repo_data: dict,
    api_scraper,
    pr_diff_limit: int = 20,
    verbose: bool = True,
) -> None:
    """Enrich PR entries with commits/file_diffs.

    **Fully local** strategy — zero API calls (``api_scraper`` and
    ``pr_diff_limit`` are accepted for signature compatibility but unused):
      1. Parse PR numbers from commit messages.
      2. Match PRs to local commits and diffs.
      3. Unmatched PRs get empty commits/file_diffs.
    """
    prs = repo_data.get("prs", [])
    if not prs:
        return

    pr_map = _build_pr_commit_map(repo_data)
    local_matched = 0
    unmatched = 0
    for pr in prs:
        local = pr_map.get(pr["number"])
        if local and local["commits"]:
            _apply_local_match(pr, local)
            local_matched += 1
        else:
            pr.setdefault("commits", [])
            pr.setdefault("file_diffs", [])
            unmatched += 1

    if verbose:
        print(f"\n  PR enrichment (local only): {local_matched} matched, {unmatched} unmatched")


def _print_code_summary(repo_data: dict) -> None:
    """Print code-change summary."""
    diffs = repo_data.get("commit_diffs", [])
    if not diffs:
        return

    total_add = sum(d.get("total_additions", 0) for d in diffs)
    total_del = sum(d.get("total_deletions", 0) for d in diffs)
    total_files = sum(d.get("files_changed", 0) for d in diffs)

    print(f"\n{BANNER}")
    print("Code-Change Summary")
    print(BANNER)
    print(f"  Commits with diffs: {len(diffs)}")
    print(f"  Total additions:    +{total_add:,}")
    print(f"  Total deletions:    -{total_del:,}")
    print(f"  Total files changed: {total_files:,}")

    lang_freq = language_totals(diffs)
    if lang_freq:
        sorted_langs = sorted(lang_freq.items(), key=lambda x: -x[1])[:10]
        print(f"  Top languages: {dict(sorted_langs)}")


# --------------------------------------------------------------------------- #
#  Pipeline                                                                   #
# --------------------------------------------------------------------------- #


class LocalRepoIngestor:
    """Hybrid ingestion pipeline for one local clone.

    1. Extract commits/diffs from the local git clone (no rate limit)
    2. Fetch issues/PRs from the GitHub API (unless ``offline``)
    3. Analyze raw data
    4. Process and extract features
    5. Create sprint-based output with code-change metrics
    """

    def __init__(
        self,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        fetch_diffs: bool = False,
        offline: bool = False,
        verbose: bool = True,
        issues_limit: int = 50,
        prs_limit: int = 50,
        commits_limit: int | None = None,
        commit_since: str | None = None,
        commit_until: str | None = None,
        pr_diff_limit: int = 20,
        skip_local_prs: bool = False,
        skip_local_issues: bool = False,
        scraper_factory=LocalScraper,
    ) -> None:
        self.output_dir = output_dir
        self.fetch_diffs = fetch_diffs
        self.offline = offline
        self.verbose = verbose
        self.issues_limit = issues_limit
        self.prs_limit = prs_limit
        self.commits_limit = commits_limit
        self.commit_since = commit_since
        self.commit_until = commit_until
        self.pr_diff_limit = pr_diff_limit
        self.skip_local_prs = skip_local_prs
        self.skip_local_issues = skip_local_issues
        self._scraper_factory = scraper_factory

    def run(self, repo_path: str, owner: str, repo: str) -> dict:
        """Run every step and return a dict of the files written."""
        result: dict = {}
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        scraper = self._scraper_factory(repo_path)
        repo_data = self._ingest(scraper, repo_path, owner, repo)
        if not repo_data:
            print(f"ERROR: Failed to ingest {owner}/{repo}")
            return result

        if self.fetch_diffs and not self.offline and repo_data.get("prs"):
            _enrich_prs_from_api(
                owner,
                repo,
                repo_data,
                scraper.api,
                pr_diff_limit=self.pr_diff_limit,
                verbose=self.verbose,
            )

        raw_file = scraper.save(repo_data, str(Path(self.output_dir) / "raw"))
        result["raw_file"] = raw_file

        self._step(f"STEP 2: Analyzing {owner}/{repo}", leading_newline=True)
        Analyzer(raw_file).analyze()

        self._step(f"STEP 3: Processing {owner}/{repo}")
        processed_file = Processor.save(
            Processor(raw_file).process(), str(Path(self.output_dir) / "processed")
        )
        result["processed_file"] = processed_file

        self._step("STEP 4: Creating sprint-based output")
        self._write_sprint_outputs(owner, repo, repo_data, result)
        self._print_done(owner, repo, raw_file, processed_file, result)
        return result

    def _step(self, title: str, *, leading_newline: bool = False) -> None:
        if self.verbose:
            print_banner(title, leading_newline=leading_newline)

    def _ingest(self, scraper, repo_path: str, owner: str, repo: str) -> dict | None:
        if self.verbose:
            print(f"\n{BANNER}")
            print(f"STEP 1: Ingesting {owner}/{repo}")
            mode = "OFFLINE (local only)" if self.offline else "HYBRID (local + API)"
            print(f"  Mode: {mode}")
            print(f"  Local clone: {repo_path}")
            print(BANNER)
        return scraper.ingest(
            owner=owner,
            repo=repo,
            issues_limit=self.issues_limit,
            prs_limit=self.prs_limit,
            commits_limit=self.commits_limit,
            commit_since=self.commit_since,
            commit_until=self.commit_until,
            fetch_diffs=self.fetch_diffs,
            offline=self.offline,
            verbose=self.verbose,
            skip_local_prs=self.skip_local_prs,
            skip_local_issues=self.skip_local_issues,
        )

    def _write_sprint_outputs(self, owner: str, repo: str, repo_data: dict, result: dict) -> None:
        try:
            sprints = save_sprints(repo_data, self.output_dir, owner, repo, result)
            print(f"  Saved {len(sprints)} sprints to {result['sprints_file']}")
            aligned, flat = save_documents(sprints, self.output_dir, owner, repo, result)
            print(f"  Saved {len(aligned)} sprint-aligned documents")
            print(f"  Saved {len(flat)} flat Chroma documents")
            if self.fetch_diffs and repo_data.get("commit_diffs"):
                _print_code_summary(repo_data)
        except Exception as e:
            print(f"  Warning: Could not create sprint output: {e}")
            traceback.print_exc()

    @staticmethod
    def _print_done(owner: str, repo: str, raw_file: str, processed_file: str, result: dict):
        print(f"\n✓ Ingestion complete for {owner}/{repo}")
        print(f"  Raw:       {raw_file}")
        print(f"  Processed: {processed_file}")
        if "sprints_file" in result:
            print(f"  Sprints:   {result['sprints_file']}")
        if "documents_file" in result:
            print(f"  Documents: {result['documents_file']}")
        if "chroma_documents_file" in result:
            print(f"  Chroma:    {result['chroma_documents_file']}")


def ingest_local(
    repo_path: str,
    owner: str,
    repo: str,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    fetch_diffs: bool = False,
    offline: bool = False,
    verbose: bool = True,
    issues_limit: int = 50,
    prs_limit: int = 50,
    commits_limit: int | None = None,
    commit_since: str | None = None,
    commit_until: str | None = None,
    pr_diff_limit: int = 20,
    skip_local_prs: bool = False,
    skip_local_issues: bool = False,
) -> dict:
    """Run the hybrid ingestion pipeline (wrapper around :class:`LocalRepoIngestor`).

    Returns:
        Dictionary with paths to saved files.
    """
    return LocalRepoIngestor(
        output_dir=output_dir,
        fetch_diffs=fetch_diffs,
        offline=offline,
        verbose=verbose,
        issues_limit=issues_limit,
        prs_limit=prs_limit,
        commits_limit=commits_limit,
        commit_since=commit_since,
        commit_until=commit_until,
        pr_diff_limit=pr_diff_limit,
        skip_local_prs=skip_local_prs,
        skip_local_issues=skip_local_issues,
    ).run(repo_path, owner, repo)


# --------------------------------------------------------------------------- #
#  CLI                                                                        #
# --------------------------------------------------------------------------- #

USAGE = """
Usage: python -m sprint_cli.ingest_local <repo_path> --owner <owner> --repo <repo> [options]

Description:
  Hybrid ingestion — local git for commits/diffs, GitHub API for issues/PRs.
  Avoids GitHub API rate limits for the expensive commit-diff operations.

Arguments:
  <repo_path>       Path to the local git clone (e.g., repos/go)

Required options:
  --owner OWNER     Repository owner (e.g., golang)
  --repo REPO       Repository name (e.g., go)

Options:
  --help              Show this help message and exit
  --diffs             Extract commit diffs locally (via git show)
  --offline           Skip GitHub API entirely (PRs/issues from commit trailers)
  --skip-local-prs    Skip extraction of PRs/CLs from commit trailers
  --skip-local-issues Skip extraction of issue refs from commit trailers
  --quiet             Suppress progress output
  --output DIR        Output directory (default: <project>/data); raw/ and
                      processed/ subfolders are created inside it
  --issues-limit N    Max issues to fetch from API (default: 50, 0 = no limit)
  --prs-limit N       Max PRs to fetch from API (default: 50, 0 = no limit)
  --commits-limit N   Max commits to extract locally (default: all)
  --pr-diff-limit N   Max PRs to enrich with commits/files (default: 20, 0 = no limit)
  --since ISO8601     Include commits on/after this timestamp
  --until ISO8601     Include commits on/before this timestamp
  --days N            Include commits from last N days

Examples:
  # Basic: local commits + API issues/PRs
  python -m sprint_cli.ingest_local repos/go --owner golang --repo go

  # With diffs: extract full code changes locally
  python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs

  # Last 30 days with diffs
  python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs --days 30

  # Date range with diffs
  python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs \\
    --since 2026-03-01T00:00:00Z --until 2026-03-24T23:59:59Z

  # Fully offline (no API calls at all)
  python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs --offline

  # High-volume: all commits, all diffs, many issues/PRs
  python -m sprint_cli.ingest_local repos/go --owner golang --repo go --diffs \\
    --issues-limit 500 --prs-limit 500
"""


class IngestLocalCommand:
    """``ingest_local``: hybrid local-git + GitHub API ingestion."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("repo_path", nargs="?", default=None)
        parser.add_argument("--owner", default=None)
        parser.add_argument("--repo", default=None)
        parser.add_argument("--help", action="store_true")
        parser.add_argument("--diffs", action="store_true")
        parser.add_argument("--offline", action="store_true")
        parser.add_argument("--skip-local-prs", action="store_true")
        parser.add_argument("--skip-local-issues", action="store_true")
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
        parser.add_argument("--issues-limit", type=int, default=50)
        parser.add_argument("--prs-limit", type=int, default=50)
        parser.add_argument("--commits-limit", type=int, default=None)
        parser.add_argument("--pr-diff-limit", type=int, default=20)
        parser.add_argument("--since", default=None)
        parser.add_argument("--until", default=None)
        parser.add_argument("--days", type=int, default=None)
        return parser

    def run(self, args: argparse.Namespace) -> int:
        if args.help or not args.repo_path or not args.owner or not args.repo:
            print(USAGE)
            return 0

        try:
            commit_since, commit_until = resolve_time_window(args.since, args.until, args.days)
        except ValueError as e:
            print(f"ERROR: {e}")
            return 1

        ingest_local(
            repo_path=args.repo_path,
            owner=args.owner,
            repo=args.repo,
            output_dir=args.output,
            fetch_diffs=args.diffs,
            offline=args.offline,
            verbose=not args.quiet,
            issues_limit=args.issues_limit or _NO_LIMIT,
            prs_limit=args.prs_limit or _NO_LIMIT,
            commits_limit=args.commits_limit,
            commit_since=commit_since,
            commit_until=commit_until,
            pr_diff_limit=args.pr_diff_limit or _NO_LIMIT,
            skip_local_prs=args.skip_local_prs,
            skip_local_issues=args.skip_local_issues,
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.ingest_local``."""
    command = IngestLocalCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
