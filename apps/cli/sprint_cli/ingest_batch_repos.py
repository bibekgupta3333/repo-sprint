#!/usr/bin/env python3
"""
Simple batch ingestion script for multiple repos.
Clones/updates repos and then indexes them in ChromaDB.
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from sprint_common.paths import PROJECT_ROOT, subprocess_env

# Defaults (relative to the project root)
REPOS_CSV = "data/repos_for_ingestion_100.csv"
REPOS_DIR = "repos"
MAX_REPOS = 100


@dataclass(frozen=True)
class RepoSpec:
    """One row of the ingestion CSV."""

    owner: str
    repo: str
    git_url: str


def read_repo_specs(csv_path: Path, max_repos: int) -> list[RepoSpec]:
    """Read up to ``max_repos`` rows (``full_name``, ``html_url``) from the CSV."""
    repos: list[RepoSpec] = []
    with open(csv_path) as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= max_repos:
                break
            owner, repo = row["full_name"].split("/")
            repos.append(RepoSpec(owner, repo, row["html_url"] + ".git"))
    return repos


class BatchRepoIngestor:
    """Clone/update each repo, run ``sprint_cli.ingest_local`` on it, then index it in ChromaDB.

    Shell commands run from ``root`` so the relative ``repos_dir`` resolves the
    same way regardless of the caller's working directory. ``runner`` is
    injectable for tests.
    """

    def __init__(
        self,
        repos_dir: str = REPOS_DIR,
        root: Path = PROJECT_ROOT,
        runner=subprocess.run,
        *,
        python_cmd: str = sys.executable,
        offline: bool = False,
        data_dir: str | None = None,
        db_path: str | None = None,
    ) -> None:
        self.repos_dir = repos_dir
        self.root = root
        self._runner = runner
        # One interpreter for both child steps (was a mix of ``python``/``python3``).
        self.python_cmd = shlex.quote(python_cmd)
        self.offline = offline
        self.data_dir = data_dir
        self.db_path = db_path

    def run_command(self, cmd: str, description: str) -> bool:
        """Run a shell command and report status."""
        print(f"\n{'=' * 60}")
        print(f"  {description}")
        print(f"{'=' * 60}")
        try:
            self._runner(cmd, shell=True, check=True, cwd=str(self.root), env=subprocess_env())
            print(f"✓ Success: {description}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"✗ Failed: {description}")
            print(f"  Error: {e}")
            return False

    def _repo_path(self, owner: str, repo: str) -> str:
        return f"{self.repos_dir}/{owner}/{repo}"

    def _exists(self, rel_path: str) -> bool:
        return os.path.exists(self.root / rel_path)

    def clone_or_update_repo(self, owner: str, repo: str, git_url: str) -> bool:
        """Clone repo if it doesn't exist, or update it if it does."""
        repo_path = self._repo_path(owner, repo)

        if self._exists(repo_path):
            print("  → Repo exists, updating...")
            update_cmd = (
                f"cd {repo_path} && git pull origin main 2>/dev/null || git pull origin master"
            )
            self.run_command(update_cmd, f"Updating {owner}/{repo}")
            return True

        print("  → Cloning repo...")
        os.makedirs(self.root / self.repos_dir / owner, exist_ok=True)
        clone_cmd = f"git clone {git_url} {repo_path}"
        return self.run_command(clone_cmd, f"Cloning {owner}/{repo}")

    def ingest_repo(self, owner: str, repo: str) -> bool:
        """Ingest a single repo and its ChromaDB data."""
        repo_path = self._repo_path(owner, repo)

        if not self._exists(repo_path):
            print(f"⊘ Skipping {owner}/{repo} - repo directory not found")
            return False

        print(f"\n[{owner}/{repo}]")

        # Step 1: Ingest local repo with diffs, issues, and PRs
        ingest_cmd = (
            f"{self.python_cmd} -m sprint_cli.ingest_local {repo_path} "
            f"--owner {owner} --repo {repo} --diffs "
            f"--issues-limit 0 --prs-limit 0 --pr-diff-limit 0"
        )
        if self.offline:
            ingest_cmd += " --offline"
        if self.data_dir:
            ingest_cmd += f" --output {shlex.quote(self.data_dir)}"
        if not self.run_command(ingest_cmd, f"Ingesting {owner}/{repo} (commits + issues + PRs)"):
            return False

        # Step 2: Index in ChromaDB for RAG
        chroma_cmd = f"{self.python_cmd} -m sprint_common.vectorstore --org {owner} --repo {repo}"
        if self.data_dir:
            chroma_cmd += f" --data-dir {shlex.quote(self.data_dir)}"
        if self.db_path:
            chroma_cmd += f" --db-path {shlex.quote(self.db_path)}"
        return self.run_command(chroma_cmd, f"Indexing {owner}/{repo} in ChromaDB")

    def run(self, repos: list[RepoSpec], max_repos: int) -> None:
        """Process repos one by one and print a summary."""
        print(f"Found {len(repos)} repos to ingest")
        print(f"Max repos to process: {max_repos}")

        successful = 0
        skipped = 0
        for i, spec in enumerate(repos, 1):
            print(f"\n[{i}/{len(repos)}] Processing {spec.owner}/{spec.repo}...")
            if not self.clone_or_update_repo(spec.owner, spec.repo, spec.git_url):
                skipped += 1
                continue
            if self.ingest_repo(spec.owner, spec.repo):
                successful += 1
            else:
                skipped += 1

        print(f"\n{'=' * 60}")
        print("  BATCH INGESTION COMPLETE")
        print(f"{'=' * 60}")
        print(f"✓ Successful: {successful}")
        print(f"⊘ Skipped: {skipped}")
        print(f"\nTotal repos processed: {successful + skipped}/{len(repos)}")


class IngestBatchReposCommand:
    """``ingest_batch_repos``: batch clone + ingest + index repos listed in a CSV."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--csv",
            default=REPOS_CSV,
            help=f"CSV with full_name and html_url columns, relative to the project root (default: {REPOS_CSV})",
        )
        parser.add_argument(
            "--repos-dir",
            default=REPOS_DIR,
            help=f"Clone directory relative to the project root (default: {REPOS_DIR})",
        )
        parser.add_argument(
            "--max-repos",
            type=int,
            default=MAX_REPOS,
            help=f"Maximum number of CSV rows to process (default: {MAX_REPOS})",
        )
        parser.add_argument(
            "--offline", action="store_true", help="Pass --offline to ingest_local (no GitHub API)"
        )
        parser.add_argument(
            "--data-dir", default=None, help="Output/input data directory (default: <project>/data)"
        )
        parser.add_argument(
            "--db-path", default=None, help="ChromaDB directory (default: <project>/chroma_db)"
        )
        parser.add_argument(
            "--python",
            default=sys.executable,
            help="Python executable for child commands (default: current interpreter)",
        )
        return parser

    def run(self, args: argparse.Namespace) -> int:
        repos = read_repo_specs(PROJECT_ROOT / args.csv, args.max_repos)
        BatchRepoIngestor(
            repos_dir=args.repos_dir,
            python_cmd=args.python,
            offline=args.offline,
            data_dir=args.data_dir,
            db_path=args.db_path,
        ).run(repos, args.max_repos)
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.ingest_batch_repos``."""
    command = IngestBatchReposCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
