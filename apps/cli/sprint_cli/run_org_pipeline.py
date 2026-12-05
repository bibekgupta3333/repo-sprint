"""End-to-end org ingestion pipeline.

Workflow:
1. Parse GitHub organization URL/name
2. Clone or update 3 repositories under repos/<org>/
3. Run local hybrid ingestion for each repo
4. Run synthetic step (calibrate or generate)
5. Run Chroma ingestion for each repo

Example:
    python -m sprint_cli.run_org_pipeline https://github.com/Mintplex-Labs --repos anything-llm vector-admin docs

    # Preview the commands, writing everything to a scratch dir and skipping the GitHub API:
    python -m sprint_cli.run_org_pipeline Mintplex-Labs anything-llm --offline \
        --data-dir /tmp/rs/data --db-path /tmp/rs/chroma_db --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

from sprint_common.paths import PROJECT_ROOT, subprocess_env


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for ``run_org_pipeline``."""
    parser = argparse.ArgumentParser(
        description=(
            "Clone/update 3 org repositories, ingest local sprint data, "
            "run synthetic step, and ingest into ChromaDB."
        )
    )
    parser.add_argument(
        "org_link",
        help="GitHub org URL or org name (e.g. https://github.com/Mintplex-Labs)",
    )
    parser.add_argument(
        "repos_positional",
        nargs="*",
        help=(
            "Optional repo names after org_link. Useful with npm run where "
            "flags like --repos may be swallowed."
        ),
    )
    parser.add_argument(
        "--repos",
        nargs="+",
        default=None,
        help=(
            "Repository names to prioritize. If fewer than --repo-count are provided, "
            "remaining repos are auto-selected from most recently updated org repos."
        ),
    )
    parser.add_argument(
        "--repo-count",
        type=int,
        default=1,
        help="Target number of unique repos to process (default: 1).",
    )
    parser.add_argument(
        "--include-forks",
        action="store_true",
        help="Include fork repositories when auto-selecting repos.",
    )
    parser.add_argument(
        "--synthetic-step",
        choices=["calibrate", "generate", "skip"],
        default="calibrate",
        help="Synthetic stage to run after local ingest (default: calibrate).",
    )
    parser.add_argument(
        "--synthetic-count",
        type=int,
        default=100,
        help="Number of synthetic sprints when --synthetic-step generate (default: 100).",
    )
    parser.add_argument(
        "--synthetic-personas",
        choices=["auto", "startup", "large_oss", "all"],
        default="auto",
        help="Persona set for synthetic generation (default: auto).",
    )
    parser.add_argument(
        "--no-query-test",
        action="store_true",
        help="Disable --query-test during Chroma ingestion.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for child commands (default: current interpreter).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Pass --offline to ingest_local (no GitHub API; PRs/issues from commit trailers).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Directory for ingest/synthetic outputs and Chroma input (default: <project>/data).",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="ChromaDB persistence directory (default: <project>/chroma_db).",
    )
    parser.add_argument(
        "--repos-dir",
        default=None,
        help="Where repositories are cloned, as <repos-dir>/<org>/<repo> (default: <project>/repos).",
    )
    return parser


def parse_org_name(org_link: str) -> str:
    value = org_link.strip()
    parsed = urlparse(value)

    if parsed.scheme and parsed.netloc:
        host = parsed.netloc.lower()
        if host not in {"github.com", "www.github.com"}:
            raise ValueError(f"Unsupported host '{parsed.netloc}'. Please use github.com.")

        parts = [p for p in parsed.path.split("/") if p]
        if not parts:
            raise ValueError("Organization URL path is empty.")

        if parts[0] == "orgs":
            if len(parts) < 2:
                raise ValueError("Expected organization after '/orgs/'.")
            org = parts[1]
        else:
            org = parts[0]
    else:
        org = value.strip("/")

    if org.endswith(".git"):
        org = org[:-4]

    if not org:
        raise ValueError("Could not parse organization name.")

    return org


def _github_api_get(url: str, token: str | None) -> Any:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "repo-sprint-org-pipeline",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(url, headers=headers)
    with urlopen(request, timeout=30) as response:
        payload = response.read().decode("utf-8")
    return json.loads(payload)


def fetch_top_repos(
    org: str,
    repo_count: int,
    include_forks: bool,
    token: str | None,
) -> list[str]:
    repos: list[str] = []
    seen: set[str] = set()
    page = 1

    while len(repos) < repo_count:
        url = (
            f"https://api.github.com/orgs/{quote(org)}/repos"
            f"?type=all&sort=updated&per_page=100&page={page}"
        )
        data = _github_api_get(url, token)

        if isinstance(data, dict) and data.get("message"):
            raise ValueError(f"GitHub API error: {data.get('message')}")
        if not isinstance(data, list):
            raise ValueError("Unexpected GitHub API response while listing repositories.")
        if not data:
            break

        for item in data:
            name = item.get("name")
            if not name:
                continue
            if not include_forks and item.get("fork"):
                continue
            normalized = name.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            repos.append(name)
            if len(repos) >= repo_count:
                break

        page += 1

    if len(repos) < repo_count:
        raise ValueError(
            f"Found only {len(repos)} repos for org '{org}', but {repo_count} were requested."
        )

    return repos[:repo_count]


def dedupe_repo_names(repo_names: list[str]) -> tuple[list[str], list[str]]:
    """Return ordered unique repo names and duplicates (case-insensitive)."""
    unique_names: list[str] = []
    duplicates: list[str] = []
    seen: set[str] = set()

    for raw_name in repo_names:
        name = raw_name.strip()
        if not name:
            continue
        normalized = name.lower()
        if normalized in seen:
            duplicates.append(raw_name)
            continue
        seen.add(normalized)
        unique_names.append(name)

    return unique_names, duplicates


def resolve_repos(
    org: str,
    manual_repos: list[str],
    repo_count: int,
    include_forks: bool,
    fetch=fetch_top_repos,
) -> list[str]:
    """Validate manual repo names and top up from the org's most recently updated repos."""
    selected_repos, duplicates = dedupe_repo_names(manual_repos)
    if duplicates:
        joined = ", ".join(duplicates)
        raise ValueError(f"Duplicate repos detected in input: {joined}")

    if len(selected_repos) > repo_count:
        raise ValueError(
            f"Received {len(selected_repos)} repos but --repo-count is {repo_count}. "
            "Increase --repo-count or pass fewer repos."
        )

    if len(selected_repos) < repo_count:
        auto_repos = fetch(
            org=org,
            repo_count=repo_count,
            include_forks=include_forks,
            token=os.getenv("GITHUB_TOKEN"),
        )
        seen = {name.lower() for name in selected_repos}
        for repo_name in auto_repos:
            normalized = repo_name.lower()
            if normalized in seen:
                continue
            selected_repos.append(repo_name)
            seen.add(normalized)
            if len(selected_repos) >= repo_count:
                break

    if len(selected_repos) < repo_count:
        raise ValueError(
            f"Could not resolve {repo_count} unique repos for org '{org}'. "
            f"Resolved only {len(selected_repos)}."
        )
    return selected_repos


class OrgPipeline:
    """Runs the four pipeline stages as child ``python -m`` processes.

    ``runner`` (``subprocess.run`` by default) is injectable for tests; with
    ``dry_run`` the commands are only printed and nothing is written.

    ``data_dir`` / ``db_path`` / ``repos_dir`` redirect every output; when left
    unset the child commands use their own defaults (``<project>/data``,
    ``<project>/chroma_db``, ``<root>/repos``).
    """

    def __init__(
        self,
        root_dir: Path,
        python_cmd: str,
        *,
        dry_run: bool,
        runner=subprocess.run,
        offline: bool = False,
        data_dir: str | None = None,
        db_path: str | None = None,
        repos_dir: str | None = None,
    ) -> None:
        self.root_dir = root_dir
        self.python_cmd = python_cmd
        self.dry_run = dry_run
        self._runner = runner
        self.offline = offline
        self.data_dir = data_dir
        self.db_path = db_path
        self.repos_dir = Path(repos_dir) if repos_dir else root_dir / "repos"

    def run_command(self, cmd: list[str], env: dict[str, str] | None = None) -> None:
        printable = " ".join(shlex.quote(part) for part in cmd)
        print(f"\n$ {printable}")

        if self.dry_run:
            return

        completed = self._runner(
            cmd, cwd=str(self.root_dir), env=env or subprocess_env(), check=False
        )
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, cmd)

    def clone_or_update_repo(self, org: str, repo: str) -> Path:
        target = self.repos_dir / org / repo
        if not self.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
        clone_url = f"https://github.com/{org}/{repo}.git"

        if (target / ".git").exists():
            self.run_command(["git", "-C", str(target), "pull", "--ff-only"])
        elif target.exists():
            raise ValueError(f"Target path exists but is not a git repo: {target}")
        else:
            self.run_command(["git", "clone", clone_url, str(target)])

        return target

    def run_local_hybrid_ingest(self, org: str, repo: str, repo_path: Path) -> None:
        extra = ["--offline"] if self.offline else []
        if self.data_dir:
            extra += ["--output", self.data_dir]
        self.run_command(
            [
                self.python_cmd,
                "-m",
                "sprint_cli.ingest_local",
                str(repo_path),
                "--owner",
                org,
                "--repo",
                repo,
                "--diffs",
                "--issues-limit",
                "0",
                "--prs-limit",
                "0",
                "--pr-diff-limit",
                "0",
                *extra,
            ]
        )

    def run_synthetic_step(self, step: str, count: int, personas: str) -> None:
        if step == "skip":
            print("\nSkipping synthetic stage (--synthetic-step skip)")
            return

        module = [self.python_cmd, "-m", "sprint_common.data.synthetic_generator"]
        data_args = ["--data-dir", self.data_dir] if self.data_dir else []
        if step == "calibrate":
            self.run_command([*module, "--calibrate", "all", *data_args])
            return

        if self.data_dir:
            data_args += ["--output", str(Path(self.data_dir) / "synthetic_sprints.json")]
        self.run_command([*module, "--count", str(count), "--personas", personas, *data_args])

    def run_chroma_ingest(self, org: str, repo: str, *, query_test: bool) -> None:
        cmd = [self.python_cmd, "-m", "sprint_common.vectorstore", "--org", org, "--repo", repo]
        if query_test:
            cmd.append("--query-test")
        if self.data_dir:
            cmd += ["--data-dir", self.data_dir]
        if self.db_path:
            cmd += ["--db-path", self.db_path]
        self.run_command(cmd)

    def run(self, org: str, repos: list[str], args: argparse.Namespace) -> None:
        """Run all four stages for ``repos`` using the options in ``args``."""
        print("\n[1/4] Clone or update repositories")
        repo_paths = {repo: self.clone_or_update_repo(org, repo) for repo in repos}

        print("\n[2/4] Run local hybrid ingest")
        for repo in repos:
            self.run_local_hybrid_ingest(org, repo, repo_paths[repo])

        print("\n[3/4] Run synthetic step")
        self.run_synthetic_step(args.synthetic_step, args.synthetic_count, args.synthetic_personas)

        print("\n[4/4] Ingest documents into ChromaDB")
        for repo in repos:
            self.run_chroma_ingest(org, repo, query_test=not args.no_query_test)


class OrgPipelineCommand:
    """``run_org_pipeline``: clone, ingest, synthesize and index an org's repos."""

    build_parser = staticmethod(build_parser)

    def run(self, args: argparse.Namespace) -> int:
        org = parse_org_name(args.org_link)
        manual = [*(args.repos or []), *(args.repos_positional or [])]
        selected_repos = resolve_repos(org, manual, args.repo_count, args.include_forks)

        print("=" * 72)
        print("ORG PIPELINE START")
        print("=" * 72)
        print(f"Organization: {org}")
        print(f"Repositories ({len(selected_repos)}): {', '.join(selected_repos)}")
        print(f"Synthetic step: {args.synthetic_step}")
        print(f"Query test: {not args.no_query_test}")
        print(f"Dry run: {args.dry_run}")

        OrgPipeline(
            PROJECT_ROOT,
            args.python,
            dry_run=args.dry_run,
            offline=args.offline,
            data_dir=args.data_dir,
            db_path=args.db_path,
            repos_dir=args.repos_dir,
        ).run(org, selected_repos, args)

        print("\n" + "=" * 72)
        print("ORG PIPELINE COMPLETE")
        print("=" * 72)
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.run_org_pipeline``.

    Returns 130 on Ctrl-C and 1 (after printing ``ERROR: ...``) on any failure.
    """
    command = OrgPipelineCommand()
    args = command.build_parser().parse_args(argv)
    try:
        return command.run(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    except Exception as exc:
        print(f"\nERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
