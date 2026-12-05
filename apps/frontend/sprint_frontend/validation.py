"""Request validation helpers (pure) for the web app."""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

ORG_PIPELINE_MODULE = "sprint_cli.run_org_pipeline"
SYNTHETIC_STEPS = {"calibrate", "generate", "skip"}
SYNTHETIC_PERSONAS = {"auto", "startup", "large_oss", "all"}
_REPO_NAME_RE = re.compile(r"[A-Za-z0-9._-]+")


def _normalise_repo_name(value: str) -> str:
    """Reduce ``repo``, ``owner/repo`` or a GitHub URL to the bare repo name."""
    cleaned = value.strip().rstrip("/")
    cleaned = cleaned.split("?", 1)[0].split("#", 1)[0]

    if "github.com/" in cleaned:
        cleaned = cleaned.split("github.com/", 1)[1].strip("/")

    parts = [part for part in cleaned.split("/") if part]
    if len(parts) >= 2:
        cleaned = parts[1]
    elif len(parts) == 1:
        cleaned = parts[0]
    else:
        cleaned = ""

    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]

    return cleaned.strip()


def parse_repo_names(raw_repos: Any) -> list[str]:
    """Parse a list or comma/newline separated string into unique repo names."""
    if raw_repos is None:
        return []

    if isinstance(raw_repos, str):
        values = re.split(r"[\n,]", raw_repos)
    elif isinstance(raw_repos, list):
        values = [str(value) for value in raw_repos]
    else:
        raise ValueError("repos must be a list of repo names or a comma-separated string")

    repos: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value.strip():
            continue

        repo = _normalise_repo_name(value)
        if not repo:
            raise ValueError("Invalid repository value provided in repos.")

        if not _REPO_NAME_RE.fullmatch(repo):
            raise ValueError(
                f"Invalid repository '{repo}'. Allowed characters: letters, numbers, '.', '_' and '-'."
            )
        key = repo.lower()
        if key in seen:
            continue
        seen.add(key)
        repos.append(repo)
    return repos


def _parse_repo_count(raw: Any, repos: list[str]) -> int:
    if raw in (None, ""):
        repo_count = max(1, len(repos))
    else:
        try:
            repo_count = int(raw)
        except Exception as exc:
            raise ValueError("repo_count must be an integer.") from exc
        if repo_count < 1:
            raise ValueError("repo_count must be >= 1.")

    if repos:
        repo_count = max(repo_count, len(repos))
    return repo_count


def _parse_synthetic_count(raw: Any) -> int:
    try:
        synthetic_count = int(raw)
    except Exception as exc:
        raise ValueError("synthetic_count must be an integer.") from exc
    if synthetic_count < 1:
        raise ValueError("synthetic_count must be >= 1.")
    return synthetic_count


def build_org_pipeline_command(body: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Validate an org-pipeline request body and build its subprocess argv.

    Returns ``(cmd, context)``; raises ``ValueError`` with a user-facing message.
    """
    org_link = str(body.get("org_link", "")).strip()
    if not org_link:
        raise ValueError("org_link is required (GitHub org URL or org name).")

    repos = parse_repo_names(body.get("repos", []))
    repo_count = _parse_repo_count(body.get("repo_count"), repos)

    include_forks = bool(body.get("include_forks", False))
    no_query_test = bool(body.get("no_query_test", False))
    dry_run = bool(body.get("dry_run", False))

    synthetic_step = str(body.get("synthetic_step", "calibrate")).strip().lower()
    if synthetic_step not in SYNTHETIC_STEPS:
        raise ValueError("synthetic_step must be one of: calibrate, generate, skip.")

    synthetic_personas = str(body.get("synthetic_personas", "auto")).strip().lower()
    if synthetic_personas not in SYNTHETIC_PERSONAS:
        raise ValueError("synthetic_personas must be one of: auto, startup, large_oss, all.")

    synthetic_count = _parse_synthetic_count(body.get("synthetic_count", 100))

    cmd: list[str] = [
        sys.executable,
        "-m",
        ORG_PIPELINE_MODULE,
        org_link,
        "--repo-count",
        str(repo_count),
    ]
    if repos:
        cmd.extend(["--repos", *repos])
    if include_forks:
        cmd.append("--include-forks")
    cmd.extend(["--synthetic-step", synthetic_step])
    if synthetic_step == "generate":
        cmd.extend(
            [
                "--synthetic-count",
                str(synthetic_count),
                "--synthetic-personas",
                synthetic_personas,
            ]
        )
    if no_query_test:
        cmd.append("--no-query-test")
    if dry_run:
        cmd.append("--dry-run")

    return cmd, {
        "org_link": org_link,
        "repos": repos,
        "repo_count": repo_count,
    }


def error_response(status_code: int, message: str) -> JSONResponse:
    """``{"error": message}`` JSON response."""
    return JSONResponse(status_code=status_code, content={"error": message})


async def parse_request_json_object(
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """Read the body as a JSON object, or return a 400 response explaining why not."""
    try:
        body = await request.json()
    except json.JSONDecodeError:
        return None, error_response(400, "Request body must be valid JSON.")
    except Exception:
        return None, error_response(400, "Unable to parse request body as JSON.")

    if not isinstance(body, dict):
        return None, error_response(400, "Request body must be a JSON object.")

    return body, None
