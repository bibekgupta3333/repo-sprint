"""Analysis endpoints: /api/analyze and /api/analyze/{mock,sprint,query}."""

from __future__ import annotations

import logging
import traceback
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..payloads import extract_org_from_repo
from ..services import AppServices
from ..services.analysis import (
    MOCK_REPOSITORY,
    build_mock_state,
    build_query_state,
    build_sprint_state,
)
from ..services.data_files import InvalidSprintFileError
from ..validation import error_response, parse_request_json_object

logger = logging.getLogger(__name__)

ORCHESTRATOR_UNAVAILABLE = "Orchestrator not initialised. Check Ollama connection."


def _failure_response(label: str, exc: Exception) -> JSONResponse:
    """500 with message + traceback; call from inside an ``except`` block."""
    tb = traceback.format_exc()
    logger.error("%s: %s\n%s", label, exc, tb)
    return JSONResponse(status_code=500, content={"error": str(exc), "traceback": tb})


def _text(body: dict[str, Any], key: str) -> str:
    """Stripped string field; ``None``/missing/non-string values become ``""``."""
    value = body.get(key)
    return value.strip() if isinstance(value, str) else ""


def _optional_text(body: dict[str, Any], key: str) -> str | None:
    return _text(body, key) or None


def _eval_mode(body: dict[str, Any]) -> str:
    return _text(body, "eval_mode") or "resilient"


def build_router(services: AppServices) -> APIRouter:
    """Routes that run the orchestrator on user input."""
    router = APIRouter()
    orchestrator = services.orchestrator
    analysis = services.analysis

    @router.post("/api/analyze")
    async def analyze_repositories(request: Request):
        """Analyze a repository by name using its local ``data/<owner>_<repo>_sprints.json``.

        The newest sprint in that file is analysed; no GitHub access is needed.
        """
        if not orchestrator.ready:
            return error_response(503, ORCHESTRATOR_UNAVAILABLE)

        body, failure = await parse_request_json_object(request)
        if failure:
            return failure
        raw_repos = body.get("repositories")
        repositories = (
            [r.strip() for r in raw_repos if isinstance(r, str) and r.strip()]
            if isinstance(raw_repos, list)
            else []
        )
        eval_mode = _eval_mode(body)
        model_name = _optional_text(body, "model")

        if not repositories:
            return error_response(400, "repositories list is required")
        repository = repositories[0]
        if "/" not in repository.strip("/"):
            return error_response(400, "repository must be given as 'owner/repo'")

        try:
            local = services.data_files.load_latest_sprint(repository)
        except InvalidSprintFileError as exc:
            return error_response(422, str(exc))
        if local is None:
            return error_response(
                404,
                f"No local sprint data for '{repository}'. Expected "
                f"data/<owner>_<repo>_sprints.json; run ingestion first or paste sprint JSON.",
            )
        sprint_path, sprint = local

        try:
            with orchestrator.model_override(model_name) as original_model:
                payload = await analysis.run(
                    build_sprint_state(repository, sprint, eval_mode),
                    organization=extract_org_from_repo(repository),
                    repositories=[repository],
                    eval_mode=eval_mode,
                    source="analyze",
                )
                payload["model_used"] = model_name or original_model
                payload["data_source"] = f"data/{sprint_path.name}"
            return JSONResponse(content=payload)
        except Exception as exc:
            return _failure_response("Repository analysis failed", exc)

    @router.post("/api/analyze/mock")
    async def analyze_mock(request: Request):
        if not orchestrator.ready:
            return error_response(503, ORCHESTRATOR_UNAVAILABLE)

        body, failure = await parse_request_json_object(request)
        if failure:
            return failure
        eval_mode = _eval_mode(body)

        try:
            payload = await analysis.run(
                build_mock_state(eval_mode),
                organization=extract_org_from_repo(MOCK_REPOSITORY),
                repositories=[MOCK_REPOSITORY],
                eval_mode=eval_mode,
                source="analyze_mock",
            )
            return JSONResponse(content=payload)
        except Exception as exc:
            return _failure_response("Mock analysis failed", exc)

    @router.post("/api/analyze/sprint")
    async def analyze_sprint(request: Request):
        """Analyze a sprint from user-provided JSON data with owner/repo."""
        if not orchestrator.ready:
            return error_response(503, ORCHESTRATOR_UNAVAILABLE)

        body, failure = await parse_request_json_object(request)
        if failure:
            return failure
        owner = _text(body, "owner")
        repo = _text(body, "repo")
        sprint_data = body.get("sprint_data")
        eval_mode = _eval_mode(body)
        model_name = _optional_text(body, "model")

        if not owner or not repo:
            return error_response(400, "owner and repo fields are required")
        if not sprint_data:
            return error_response(400, "sprint_data JSON is required")
        if not isinstance(sprint_data, (dict, list)):
            return error_response(400, "sprint_data must be a JSON object or a list of sprints")

        try:
            with orchestrator.model_override(model_name) as original_model:
                repository = f"{owner}/{repo}"
                payload = await analysis.run(
                    build_sprint_state(repository, sprint_data, eval_mode),
                    organization=owner,
                    repositories=[repository],
                    eval_mode=eval_mode,
                    source="analyze_sprint",
                )
                payload["model_used"] = model_name or original_model
            return JSONResponse(content=payload)
        except Exception as exc:
            return _failure_response("Sprint analysis failed", exc)

    @router.post("/api/analyze/query")
    async def analyze_query(request: Request):
        """Analyze sprint health from freeform query text with owner/repo context."""
        if not orchestrator.ready:
            return error_response(503, ORCHESTRATOR_UNAVAILABLE)

        body, failure = await parse_request_json_object(request)
        if failure:
            return failure
        owner = _text(body, "owner")
        repo = _text(body, "repo")
        query_text = _text(body, "query_text")
        eval_mode = _eval_mode(body)
        model_name = _optional_text(body, "model")

        if not owner or not repo:
            return error_response(400, "owner and repo fields are required")
        if not query_text:
            return error_response(400, "query_text is required")

        try:
            with orchestrator.model_override(model_name) as original_model:
                repository = f"{owner}/{repo}"
                payload = await analysis.run(
                    build_query_state(repository, query_text, eval_mode),
                    organization=owner,
                    repositories=[repository],
                    eval_mode=eval_mode,
                    source="analyze_query",
                )
                payload["model_used"] = model_name or original_model
            return JSONResponse(content=payload)
        except Exception as exc:
            return _failure_response("Query analysis failed", exc)

    return router
