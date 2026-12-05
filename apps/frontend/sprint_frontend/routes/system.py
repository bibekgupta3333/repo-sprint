"""UI pages, health check and Ollama model listing."""

from __future__ import annotations

import logging
import traceback
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from ..legacy_page import HTML_PAGE
from ..payloads import shape_model_list
from ..services import AppServices

logger = logging.getLogger(__name__)

OLLAMA_TAGS_TIMEOUT_SECONDS = 10


def build_router(services: AppServices, static_dir: Path) -> APIRouter:
    """Routes for the HTML pages and model/health endpoints."""
    router = APIRouter()
    orchestrator = services.orchestrator

    @router.get("/", response_class=HTMLResponse)
    async def index():
        return FileResponse(str(static_dir / "index.html"))

    @router.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "orchestrator_ready": orchestrator.ready,
            "timestamp": datetime.now().isoformat(),
        }

    @router.get("/api/models")
    async def get_available_models():
        """Fetch list of available Ollama models."""
        if not orchestrator.ready:
            return JSONResponse(
                status_code=503,
                content={"error": "Orchestrator not initialised", "models": []},
            )

        try:
            import httpx

            ollama_base_url = orchestrator.ollama_base_url
            logger.debug(f"Fetching models from: {ollama_base_url}/api/tags")
            with httpx.Client(timeout=OLLAMA_TAGS_TIMEOUT_SECONDS) as client:
                response = client.get(f"{ollama_base_url}/api/tags")
                response.raise_for_status()
                models = response.json().get("models", [])
                logger.debug(f"Found {len(models)} models from Ollama")

                return JSONResponse(
                    status_code=200,
                    content={
                        "status": "ok",
                        "models": shape_model_list(models),
                        "current_model": orchestrator.current_model,
                    },
                )
        except Exception as e:
            logger.warning(f"Failed to fetch available models: {e}")
            logger.debug(traceback.format_exc())
            return JSONResponse(
                status_code=500,
                content={"error": f"Failed to fetch models: {str(e)}", "models": []},
            )

    @router.get("/legacy", response_class=HTMLResponse)
    async def legacy_index():
        return HTMLResponse(content=HTML_PAGE, status_code=200)

    return router
