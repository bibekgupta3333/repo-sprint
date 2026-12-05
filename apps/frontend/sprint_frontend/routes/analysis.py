"""Analysis endpoints: /api/analyze/{mock,sprint,query}."""

from __future__ import annotations

import logging
import traceback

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
from ..validation import error_response

logger = logging.getLogger(__name__)

ORCHESTRATOR_UNAVAILABLE = "Orchestrator not initialised. Check Ollama connection."


def _failure_response(label: str, exc: Exception) -> JSONResponse:
    """500 with message + traceback; call from inside an ``except`` block."""
    tb = traceback.format_exc()
    logger.error("%s: %s\n%s", label, exc, tb)
    return JSONResponse(status_code=500, content={"error": str(exc), "traceback": tb})


def build_router(services: AppServices) -> APIRouter:
    """Routes that run the orchestrator on user input."""
    router = APIRouter()
    orchestrator = services.orchestrator
    analysis = services.analysis

    @router.post("/api/analyze/mock")
    async def analyze_mock(request: Request):
        if not orchestrator.ready:
            return error_response(503, ORCHESTRATOR_UNAVAILABLE)

        body = await request.json()
        eval_mode = body.get("eval_mode", "resilient")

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

        body = await request.json()
        owner = body.get("owner", "").strip()
        repo = body.get("repo", "").strip()
        sprint_data = body.get("sprint_data")
        eval_mode = body.get("eval_mode", "resilient")
        model_name = body.get("model", None)

        if not owner or not repo:
            return error_response(400, "owner and repo fields are required")
        if not sprint_data:
            return error_response(400, "sprint_data JSON is required")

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

        body = await request.json()
        owner = body.get("owner", "").strip()
        repo = body.get("repo", "").strip()
        query_text = body.get("query_text", "").strip()
        eval_mode = body.get("eval_mode", "resilient")
        model_name = body.get("model", None)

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
