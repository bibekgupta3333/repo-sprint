#!/usr/bin/env python3
"""
FastAPI interface for Sprint Intelligence Multi-Agent System.
Research project: Intelligent Sprint Analysis Using Agentic System for Startup Projects
Florida Polytechnic University – Department of Computer Science

Run with ``uvicorn sprint_frontend.app:app``. Build isolated instances (e.g. in
tests) with :func:`create_app`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from sprint_agents.orchestrator import MasterOrchestrator
from sprint_frontend.routes import analysis, data, ingestion, results, system
from sprint_frontend.services import (
    AnalysisService,
    AppServices,
    InferenceHistoryStore,
    OrchestratorService,
    OrgPipelineJobRegistry,
    OrgPipelineRunner,
    SprintDataFiles,
)
from sprint_frontend.settings import FrontendSettings

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_services(
    settings: FrontendSettings,
    orchestrator_factory: Callable[[], Any] = MasterOrchestrator,
) -> AppServices:
    """Wire the stateful services for one app instance."""
    orchestrator = OrchestratorService(orchestrator_factory)
    history = InferenceHistoryStore(settings.inference_history_dir, settings.max_org_runs)
    runner = OrgPipelineRunner(
        project_root=settings.project_root,
        timeout_seconds=settings.pipeline_timeout_seconds,
        output_limit=settings.pipeline_output_limit,
    )
    return AppServices(
        orchestrator=orchestrator,
        history=history,
        analysis=AnalysisService(orchestrator, history),
        pipeline=runner,
        jobs=OrgPipelineJobRegistry(runner, settings.max_org_pipeline_jobs),
        data_files=SprintDataFiles(settings.data_dir),
    )


def create_app(
    settings: FrontendSettings | None = None,
    orchestrator_factory: Callable[[], Any] = MasterOrchestrator,
) -> FastAPI:
    """Build the FastAPI app; the orchestrator is created on startup (lifespan)."""
    settings = settings or FrontendSettings()
    services = build_services(settings, orchestrator_factory)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        services.orchestrator.initialize()
        yield
        logger.info("Shutting down …")

    app = FastAPI(
        title="Sprint Intelligence Agent",
        description=("Multi-agent LLM system for real-time, explainable sprint health assessments"),
        lifespan=lifespan,
    )
    app.state.services = services
    app.state.settings = settings

    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    app.include_router(system.build_router(services, settings.static_dir))
    app.include_router(analysis.build_router(services))
    app.include_router(results.build_router(services))
    app.include_router(data.build_router(services))
    app.include_router(ingestion.build_router(services))
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("sprint_frontend.app:app", host="0.0.0.0", port=8000, reload=True)
