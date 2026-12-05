"""Ingest repository data with complete code-change intelligence."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import requests

from sprint_cli._shared import (
    BANNER,
    DEFAULT_OUTPUT_DIR,
    language_totals,
    parse_iso8601,
    print_banner,
    resolve_time_window,
    save_documents,
    save_sprints,
)
from sprint_common.ingest.core import Analyzer, Processor, Scraper

# Backward-compatible name for the shared time-window helper.
resolve_commit_time_window = resolve_time_window

_EXT_TO_LANG = {
    ".py": "Python",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".jsx": "JSX",
    ".tsx": "TSX",
    ".go": "Go",
    ".java": "Java",
    ".cpp": "C++",
    ".c": "C",
    ".h": "C Header",
    ".rs": "Rust",
    ".rb": "Ruby",
    ".php": "PHP",
    ".cs": "C#",
    ".swift": "Swift",
    ".kt": "Kotlin",
    ".scala": "Scala",
    ".r": "R",
    ".sql": "SQL",
    ".sh": "Shell",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".xml": "XML",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".md": "Markdown",
    ".txt": "Text",
    ".vim": "Vim",
}


# --------------------------------------------------------------------------- #
#  Pure helpers                                                               #
# --------------------------------------------------------------------------- #


def _commit_in_time_window(
    commit: dict,
    since_dt: datetime | None,
    until_dt: datetime | None,
) -> bool:
    """Check whether commit.created_at is inside the configured time window."""
    if not since_dt and not until_dt:
        return True

    created = commit.get("created_at")
    if not created:
        return True

    try:
        created_dt = parse_iso8601(created)
    except Exception:
        return True

    if since_dt and created_dt < since_dt:
        return False
    return not (until_dt and created_dt > until_dt)


def extract_language_from_filename(filename: str) -> str:
    """Extract language from filename extension."""
    file_ext = "." + filename.split(".")[-1].lower() if "." in filename else ""
    return _EXT_TO_LANG.get(file_ext, "Other")


def _commit_sha_for_api(commit: dict) -> str:
    """Resolve full SHA for GET /commits/{sha} (short SHA from UI is valid)."""
    return (commit.get("sha_full") or commit.get("sha") or "").strip()


def _shape_commit_diff(commit: dict) -> dict:
    """Convert a GitHub ``GET /commits/{sha}`` payload into our diff record."""
    file_diffs = []
    language_breakdown: dict[str, int] = defaultdict(int)
    total_additions = 0
    total_deletions = 0

    for file_info in commit.get("files", []):
        lang = extract_language_from_filename(file_info["filename"])
        additions = file_info.get("additions", 0)
        deletions = file_info.get("deletions", 0)

        language_breakdown[lang] += additions + deletions
        total_additions += additions
        total_deletions += deletions

        file_diffs.append(
            {
                "filename": file_info["filename"],
                "status": file_info.get("status", "modified"),
                "additions": additions,
                "deletions": deletions,
                "changes": file_info.get("changes", additions + deletions),
                "patch": file_info.get("patch", ""),
            }
        )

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


def get_commit_diff(
    owner: str,
    repo: str,
    commit_sha: str,
    session: requests.Session,
) -> dict | None:
    """Fetch detailed diff for a single commit."""
    if not commit_sha:
        return None
    try:
        url = f"https://api.github.com/repos/{owner}/{repo}/commits/{commit_sha}"
        response = session.get(url, timeout=30)
        if response.status_code != 200:
            return None
        return _shape_commit_diff(response.json())
    except Exception as e:
        print(f"  Warning: Could not fetch diff for {commit_sha}: {e}")
        return None


def _enrich_commit_diffs(
    owner: str,
    repo: str,
    repo_data: dict,
    scraper: Scraper,
    verbose: bool = True,
    pr_diff_limit: int = 20,
    commit_since: str | None = None,
    commit_until: str | None = None,
) -> None:
    """Fetch PR commits/files, then per-commit diffs for all unique SHAs (deduped).

    Each PR needs two API calls (commits + files). ``pr_diff_limit`` caps how many
    PRs are enriched to stay within GitHub rate limits without a token; raise it or
    set GITHUB_TOKEN when you need full coverage.
    """
    prs = repo_data.get("prs") or []
    since_dt = parse_iso8601(commit_since) if commit_since else None
    until_dt = parse_iso8601(commit_until) if commit_until else None

    _enrich_pr_commits_and_files(owner, repo, prs, scraper, pr_diff_limit, verbose)

    ordered_shas: list[str] = []
    seen: set[str] = set()
    all_commits = list(repo_data.get("commits") or [])
    for pr in prs:
        all_commits.extend(pr.get("commits") or [])
    for commit in all_commits:
        if not _commit_in_time_window(commit, since_dt, until_dt):
            continue
        sha = _commit_sha_for_api(commit)
        if sha and sha[:7] not in seen:
            seen.add(sha[:7])
            ordered_shas.append(sha)

    if verbose:
        print(f"  Fetching commit diffs for {len(ordered_shas)} unique commit(s)...")

    diff_by_short: dict[str, dict] = {}
    commit_diffs_ordered: list[dict] = []
    for i, sha in enumerate(ordered_shas, 1):
        diff = get_commit_diff(owner, repo, sha, scraper.session)
        if diff and diff["sha"][:7] not in diff_by_short:
            diff_by_short[diff["sha"][:7]] = diff
            commit_diffs_ordered.append(diff)
        if verbose and (i % 10 == 0 or i == len(ordered_shas)):
            print(f"    Diffs fetched: {i}/{len(ordered_shas)}")

    repo_data["commit_diffs"] = commit_diffs_ordered

    for c in repo_data.get("commits") or []:
        c["diff"] = diff_by_short.get((c.get("sha") or "")[:7])
    for pr in prs:
        for c in pr.get("commits") or []:
            c["diff"] = diff_by_short.get((c.get("sha") or "")[:7])


def _enrich_pr_commits_and_files(
    owner: str, repo: str, prs: list, scraper: Scraper, pr_diff_limit: int, verbose: bool
) -> None:
    """Fill ``commits``/``file_diffs`` for the first ``pr_diff_limit`` PRs."""
    enriched = prs[:pr_diff_limit] if pr_diff_limit > 0 else []
    if pr_diff_limit > 0 and verbose:
        print(f"  Fetching commits and file lists for up to {pr_diff_limit} PR(s)...")
    for pr in enriched:
        num = pr["number"]
        pr["commits"] = scraper.get_pull_commits(owner, repo, num)
        pr["file_diffs"] = scraper.get_pull_files(owner, repo, num)
    for pr in prs[len(enriched) :]:
        pr.setdefault("commits", [])
        pr.setdefault("file_diffs", [])


# --------------------------------------------------------------------------- #
#  Pipeline                                                                   #
# --------------------------------------------------------------------------- #


class GitHubRepoIngestor:
    """Download -> analyze -> process -> sprint outputs for one GitHub repo.

    The ``scraper`` collaborator is injectable for tests; by default a fresh
    :class:`Scraper` (GitHub REST API) is created.
    """

    def __init__(
        self,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        fetch_diffs: bool = False,
        verbose: bool = True,
        pr_diff_limit: int = 20,
        commit_since: str | None = None,
        commit_until: str | None = None,
        scraper: Scraper | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.fetch_diffs = fetch_diffs
        self.verbose = verbose
        self.pr_diff_limit = pr_diff_limit
        self.commit_since = commit_since
        self.commit_until = commit_until
        self._scraper = scraper

    def run(self, owner: str, repo: str) -> dict:
        """Run every step and return a dict of the files written."""
        result: dict = {}
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        scraper = self._scraper or Scraper()
        repo_data = self._download(scraper, owner, repo)
        if not repo_data:
            print(f"ERROR: Failed to download {owner}/{repo}")
            return result

        self._attach_diffs(scraper, owner, repo, repo_data)
        raw_file = scraper.save(repo_data, str(Path(self.output_dir) / "raw"))
        result["raw_file"] = raw_file

        self._step(f"STEP 2: Analyzing {owner}/{repo}")
        Analyzer(raw_file).analyze()

        self._step(f"STEP 3: Processing {owner}/{repo}")
        processed_file = Processor.save(
            Processor(raw_file).process(), str(Path(self.output_dir) / "processed")
        )
        result["processed_file"] = processed_file

        self._step("STEP 4: Creating sprint-based output with code metrics")
        self._write_sprint_outputs(owner, repo, repo_data, result)
        self._print_done(owner, repo, raw_file, processed_file, result)
        return result

    # -- steps ------------------------------------------------------------ #

    def _step(self, title: str, *, leading_newline: bool = False) -> None:
        if self.verbose:
            print_banner(title, leading_newline=leading_newline)

    def _download(self, scraper: Scraper, owner: str, repo: str) -> dict | None:
        suffix = " with code diffs" if self.fetch_diffs else ""
        self._step(f"STEP 1: Downloading {owner}/{repo}{suffix}", leading_newline=True)
        return scraper.ingest(
            owner,
            repo,
            commit_since=self.commit_since,
            commit_until=self.commit_until,
        )

    def _attach_diffs(self, scraper: Scraper, owner: str, repo: str, repo_data: dict) -> None:
        """Fetch PR file lists, PR commits and per-commit diffs before the raw save."""
        if self.fetch_diffs:
            _enrich_commit_diffs(
                owner,
                repo,
                repo_data,
                scraper,
                verbose=self.verbose,
                pr_diff_limit=self.pr_diff_limit,
                commit_since=self.commit_since,
                commit_until=self.commit_until,
            )
            return
        for c in repo_data.get("commits") or []:
            c["diff"] = None
        for pr in repo_data.get("prs") or []:
            pr.setdefault("commits", [])
            pr.setdefault("file_diffs", [])

    def _write_sprint_outputs(self, owner: str, repo: str, repo_data: dict, result: dict) -> None:
        try:
            sprints = save_sprints(repo_data, self.output_dir, owner, repo, result)
            print(f"  Saved {len(sprints)} sprints to {result['sprints_file']}")
            aligned, flat = save_documents(sprints, self.output_dir, owner, repo, result)
            print(f"  Saved {len(aligned)} sprint-aligned documents to {result['documents_file']}")
            print(f"  Saved {len(flat)} flat Chroma documents to {result['chroma_documents_file']}")
            if self.fetch_diffs and repo_data.get("commit_diffs"):
                self._print_code_summary(repo_data["commit_diffs"])
        except Exception as e:
            print(f"Warning: Could not create sprint output: {e}")

    @staticmethod
    def _print_code_summary(diffs: list[dict]) -> None:
        print(f"\n{BANNER}")
        print("Code-Change Summary")
        print(BANNER)
        print(f"Commits analyzed: {len(diffs)}")
        print(f"Total additions: {sum(d.get('total_additions', 0) for d in diffs)}")
        print(f"Total deletions: {sum(d.get('total_deletions', 0) for d in diffs)}")
        print(f"Total files changed: {sum(d.get('files_changed', 0) for d in diffs)}")
        if diffs:
            print(f"Language breakdown: {language_totals(diffs)}")

    @staticmethod
    def _print_done(owner: str, repo: str, raw_file: str, processed_file: str, result: dict):
        print(f"\n✓ Ingestion complete for {owner}/{repo}")
        print(f"  Raw: {raw_file}")
        print(f"  Processed: {processed_file}")
        if "sprints_file" in result:
            print(f"  Sprints: {result['sprints_file']}")
        if "documents_file" in result:
            print(f"  Documents: {result['documents_file']}\n")
        if "chroma_documents_file" in result:
            print(f"  Chroma Documents: {result['chroma_documents_file']}\n")


def ingest_repo(
    owner: str,
    repo: str,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    fetch_diffs: bool = False,
    verbose: bool = True,
    pr_diff_limit: int = 20,
    commit_since: str | None = None,
    commit_until: str | None = None,
) -> dict:
    """Ingest a single repository with complete code-change intelligence.

    Thin wrapper around :class:`GitHubRepoIngestor`; returns the dict of paths
    written (``raw_file``, ``processed_file``, ``sprints_file``, ...).
    """
    return GitHubRepoIngestor(
        output_dir=output_dir,
        fetch_diffs=fetch_diffs,
        verbose=verbose,
        pr_diff_limit=pr_diff_limit,
        commit_since=commit_since,
        commit_until=commit_until,
    ).run(owner, repo)


# --------------------------------------------------------------------------- #
#  CLI                                                                        #
# --------------------------------------------------------------------------- #

USAGE = """
Usage: python -m sprint_cli.ingest <owner> <repo> [options]

Description:
  Ingest a GitHub repository: download, analyze, and process code changes

Arguments:
  <owner>         Repository owner (e.g., golang)
  <repo>          Repository name (e.g., go)

Options:
  --help          Show this help message and exit
  --quiet         Suppress progress output
  --diffs         Fetch detailed code diffs with per-file patches (slower)
  --pr-diff-limit N  Max PRs to enrich with commits+files (default: 1000; 0=none)
    --since ISO8601  Include commits on/after this timestamp
    --until ISO8601  Include commits on/before this timestamp
    --days N         Include commits from last N days (exclusive with --since/--until)
  --output DIR    Output directory for results (default: <project>/data)

Outputs:
  sprints.json    Sprint data with code metrics and commits (includes PR commits)
  documents.json  ChromaDB documents with code-change intelligence

Examples:
  python -m sprint_cli.ingest golang go
  python -m sprint_cli.ingest rust-lang rust --diffs
  python -m sprint_cli.ingest torvalds linux --diffs --output results --quiet
  python -m sprint_cli.ingest torvalds linux --diffs --pr-diff-limit 500
    python -m sprint_cli.ingest golang go --diffs --since 2026-03-01T00:00:00Z --until 2026-03-24T23:59:59Z
    python -m sprint_cli.ingest golang go --days 14
    """


def show_usage() -> None:
    """Show usage information."""
    print(USAGE)


class IngestCommand:
    """``ingest``: GitHub API ingestion for a single ``owner/repo``."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("owner", nargs="?", default=None)
        parser.add_argument("repo", nargs="?", default=None)
        parser.add_argument("--help", action="store_true")
        parser.add_argument("--quiet", action="store_true")
        parser.add_argument(
            "--diffs", action="store_true", help="Fetch detailed code diffs with per-file patches"
        )
        parser.add_argument(
            "--pr-diff-limit",
            type=int,
            default=1000,
            help="Max PRs to fetch commits+file patches for with --diffs (0=skip PR enrichment, default=1000)",
        )
        parser.add_argument(
            "--since", default=None, help="Include commits on/after this ISO 8601 timestamp"
        )
        parser.add_argument(
            "--until", default=None, help="Include commits on/before this ISO 8601 timestamp"
        )
        parser.add_argument(
            "--days", type=int, default=None, help="Include commits from the last N days"
        )
        parser.add_argument(
            "--output", default=DEFAULT_OUTPUT_DIR, help="Output directory for results"
        )
        return parser

    def run(self, args: argparse.Namespace) -> int:
        if args.help or not args.owner or not args.repo:
            show_usage()
            return 0

        try:
            commit_since, commit_until = resolve_time_window(args.since, args.until, args.days)
        except ValueError as e:
            print(f"ERROR: {e}")
            return 1

        ingest_repo(
            args.owner,
            args.repo,
            verbose=not args.quiet,
            fetch_diffs=args.diffs,
            output_dir=args.output,
            pr_diff_limit=args.pr_diff_limit,
            commit_since=commit_since,
            commit_until=commit_until,
        )
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.ingest``."""
    command = IngestCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
