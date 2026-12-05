"""Org ingestion pipeline endpoints (synchronous run and background jobs)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from ..services import AppServices
from ..validation import build_org_pipeline_command, error_response, parse_request_json_object


def build_router(services: AppServices) -> APIRouter:
    """Routes that launch ``sprint_cli.run_org_pipeline``."""
    router = APIRouter()
    runner = services.pipeline
    jobs = services.jobs

    @router.post("/api/ingestion/org-pipeline")
    async def run_org_pipeline_ingestion(request: Request):
        """Run org ingestion pipeline synchronously and return logs on completion."""
        body, failure = await parse_request_json_object(request)
        if failure is not None:
            return failure

        try:
            cmd, context = build_org_pipeline_command(body)
        except ValueError as exc:
            return error_response(400, str(exc))

        status_code, payload = await runner.run(cmd, context)
        return JSONResponse(status_code=status_code, content=payload)

    @router.post("/api/ingestion/org-pipeline/start")
    async def start_org_pipeline_ingestion(request: Request):
        """Start org ingestion pipeline in background and return a job id."""
        body, failure = await parse_request_json_object(request)
        if failure is not None:
            return failure

        try:
            cmd, context = build_org_pipeline_command(body)
        except ValueError as exc:
            return error_response(400, str(exc))

        return JSONResponse(status_code=202, content=jobs.start(cmd, context))

    @router.get("/api/ingestion/org-pipeline/{job_id}")
    async def get_org_pipeline_ingestion_status(job_id: str):
        """Get status and logs for a background org ingestion pipeline job."""
        payload = jobs.status(job_id)
        if payload is None:
            return error_response(404, f"Ingestion job not found: {job_id}")
        return JSONResponse(content=payload)

    return router
