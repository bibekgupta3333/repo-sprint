"""Result endpoints: last result and per-organisation inference history."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from sprint_agents.tools import sanitize_result_payload

from ..payloads import run_metadata
from ..services import AppServices
from ..validation import error_response

MAX_HISTORY_LIMIT = 100


def select_run(runs: list[Any], run_id: str | None) -> dict[str, Any] | None:
    """Pick the run with ``run_id`` (newest match) or the latest run."""
    if run_id:
        for entry in reversed(runs):
            if isinstance(entry, dict) and entry.get("run_id") == run_id:
                return entry
        return None
    latest_entry = runs[-1]
    return latest_entry if isinstance(latest_entry, dict) else None


def build_router(services: AppServices) -> APIRouter:
    """Routes that read stored analysis results."""
    router = APIRouter()
    history_store = services.history
    orchestrator = services.orchestrator

    @router.get("/api/last-result")
    async def get_last_result():
        if orchestrator.last_result is None:
            return error_response(404, "No analysis has been run yet.")
        return JSONResponse(content=sanitize_result_payload(orchestrator.last_result))

    @router.get("/api/results/orgs")
    async def list_recorded_organizations():
        """List organizations that have persisted inference results."""
        return JSONResponse(content={"organizations": history_store.collect_index()})

    @router.get("/api/results/org/{organization}")
    async def get_org_result(organization: str, run_id: str | None = None):
        """Get latest or specific recorded inference result for an organization."""
        history = history_store.load(organization)
        if history is None:
            return error_response(404, f"No recorded results for organization '{organization}'.")

        runs = history.get("runs", [])
        if not isinstance(runs, list) or not runs:
            return error_response(404, f"No recorded runs for organization '{organization}'.")

        selected = select_run(runs, run_id)
        if selected is None and run_id:
            return error_response(
                404, f"Run '{run_id}' not found for organization '{organization}'."
            )
        if selected is None:
            return error_response(404, f"No valid runs found for organization '{organization}'.")

        return JSONResponse(
            content={
                "organization": history.get("organization", organization),
                "entry": run_metadata(selected),
                "result": sanitize_result_payload(selected.get("result", {})),
            }
        )

    @router.get("/api/results/org/{organization}/history")
    async def get_org_result_history(organization: str, limit: int = 12):
        """Get recent run metadata for an organization (without full result payloads)."""
        history = history_store.load(organization)
        if history is None:
            return error_response(404, f"No recorded results for organization '{organization}'.")

        runs = history.get("runs", [])
        if not isinstance(runs, list):
            runs = []

        bounded_limit = max(1, min(limit, MAX_HISTORY_LIMIT))
        sliced = runs[-bounded_limit:]
        sliced.reverse()

        return JSONResponse(
            content={
                "organization": history.get("organization", organization),
                "run_count": len(runs),
                "runs": [run_metadata(entry) for entry in sliced if isinstance(entry, dict)],
            }
        )

    return router
