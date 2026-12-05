"""Data loading endpoints: list and load sprint JSON files."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from ..services import AppServices
from ..services.data_files import InvalidSprintFileError
from ..validation import error_response


def build_router(services: AppServices) -> APIRouter:
    """Routes that expose ``data/*_sprints*.json`` files."""
    router = APIRouter()
    data_files = services.data_files

    @router.get("/api/data/sprints")
    async def list_sprint_files():
        """List available sprint JSON files in data/ directory."""
        return JSONResponse(content={"files": data_files.list_files()})

    @router.get("/api/data/sprint/{filename:path}")
    async def load_sprint_file(filename: str):
        """Load a specific sprint data file."""
        # Sanitize: only allow files within data/ directory
        safe_name, file_path = data_files.resolve(filename)

        if not file_path.exists() or not file_path.is_file():
            return error_response(404, f"File not found: {safe_name}")

        if not safe_name.endswith(".json"):
            return error_response(400, "Only JSON files are supported")

        try:
            return JSONResponse(content=data_files.load(file_path))
        except InvalidSprintFileError as exc:
            return error_response(422, str(exc))

    return router
