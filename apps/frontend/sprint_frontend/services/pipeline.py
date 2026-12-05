"""Org ingestion pipeline: subprocess runner and background job registry."""

from __future__ import annotations

import asyncio
import logging
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from sprint_common.paths import PROJECT_ROOT, subprocess_env

from ..payloads import truncate_output
from ..settings import MAX_ORG_PIPELINE_JOBS, PIPELINE_OUTPUT_LIMIT, PIPELINE_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


def _decode(data: bytes | None) -> str:
    return data.decode("utf-8", errors="replace") if data else ""


class OrgPipelineRunner:
    """Runs ``python -m sprint_cli.run_org_pipeline`` and shapes its result payload."""

    def __init__(
        self,
        project_root: Path = PROJECT_ROOT,
        timeout_seconds: int = PIPELINE_TIMEOUT_SECONDS,
        output_limit: int = PIPELINE_OUTPUT_LIMIT,
    ) -> None:
        self.project_root = project_root
        self.timeout_seconds = timeout_seconds
        self.output_limit = output_limit

    def _output_fields(self, stdout_bytes: bytes | None, stderr_bytes: bytes | None) -> dict:
        stdout, stdout_truncated = truncate_output(_decode(stdout_bytes), self.output_limit)
        stderr, stderr_truncated = truncate_output(_decode(stderr_bytes), self.output_limit)
        return {
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
        }

    @staticmethod
    def _context_fields(context: dict[str, Any]) -> dict[str, Any]:
        return {
            "org_link": context.get("org_link"),
            "repos": context.get("repos", []),
            "repo_count": context.get("repo_count"),
        }

    async def run(
        self,
        cmd: list[str],
        context: dict[str, Any],
        *,
        started_at: datetime | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Run ``cmd`` to completion; return ``(http_status, payload)``."""
        if started_at is None:
            started_at = datetime.now()

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(self.project_root),
                env=subprocess_env(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            return 500, {"error": "Python interpreter was not found on this system path."}

        def elapsed() -> float:
            return round((datetime.now() - started_at).total_seconds(), 3)

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(),
                timeout=self.timeout_seconds,
            )
        except TimeoutError:  # asyncio.TimeoutError is an alias on py>=3.11
            process.kill()
            stdout_bytes, stderr_bytes = await process.communicate()
            return 504, {
                "status": "timeout",
                "error": f"Org pipeline exceeded timeout ({self.timeout_seconds}s).",
                "command": shlex.join(cmd),
                "duration_seconds": elapsed(),
                **self._context_fields(context),
                **self._output_fields(stdout_bytes, stderr_bytes),
            }

        payload = {
            "status": "success" if process.returncode == 0 else "error",
            "command": shlex.join(cmd),
            "returncode": process.returncode,
            "duration_seconds": elapsed(),
            **self._context_fields(context),
            **self._output_fields(stdout_bytes, stderr_bytes),
        }

        if process.returncode != 0:
            logger.warning("Org pipeline failed (code=%s): %s", process.returncode, shlex.join(cmd))

        return 200, payload


class OrgPipelineJobRegistry:
    """In-memory registry of background org-pipeline jobs (bounded size)."""

    def __init__(self, runner: OrgPipelineRunner, max_jobs: int = MAX_ORG_PIPELINE_JOBS) -> None:
        self.runner = runner
        self.max_jobs = max_jobs
        self.jobs: dict[str, dict[str, Any]] = {}
        # Strong references so running jobs are not garbage-collected mid-flight.
        self._tasks: set[asyncio.Task[None]] = set()

    def start(self, cmd: list[str], context: dict[str, Any]) -> dict[str, Any]:
        """Register a queued job, schedule it on the running loop and return its payload."""
        job_id = uuid4().hex
        job_payload = {
            "job_id": job_id,
            "status": "queued",
            "created_at": datetime.now().isoformat(),
            "started_at": None,
            "finished_at": None,
            "http_status": None,
            "command": shlex.join(cmd),
            "org_link": context.get("org_link"),
            "repos": context.get("repos", []),
            "repo_count": context.get("repo_count"),
            "stdout": "",
            "stderr": "",
            "stdout_truncated": False,
            "stderr_truncated": False,
        }

        self.jobs[job_id] = job_payload
        self._prune()
        task = asyncio.create_task(self._run_job(job_id, cmd, context))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job_payload

    def status(self, job_id: str) -> dict[str, Any] | None:
        """Copy of the job payload, with a live ``duration_seconds`` while active."""
        job = self.jobs.get(job_id)
        if job is None:
            return None

        payload = dict(job)
        if payload.get("status") in {"queued", "running"}:
            started_at = payload.get("started_at")
            if isinstance(started_at, str) and started_at:
                try:
                    elapsed = (datetime.now() - datetime.fromisoformat(started_at)).total_seconds()
                    payload["duration_seconds"] = round(elapsed, 3)
                except Exception:
                    pass
        return payload

    def _prune(self) -> None:
        if len(self.jobs) <= self.max_jobs:
            return

        ordered_job_ids = sorted(
            self.jobs.keys(),
            key=lambda job_id: self.jobs[job_id].get("created_at", ""),
        )
        for job_id in ordered_job_ids[: len(self.jobs) - self.max_jobs]:
            self.jobs.pop(job_id, None)

    async def _run_job(self, job_id: str, cmd: list[str], context: dict[str, Any]) -> None:
        job = self.jobs.get(job_id)
        if job is None:
            return

        started_at = datetime.now()
        job["status"] = "running"
        job["started_at"] = started_at.isoformat()
        job["command"] = shlex.join(cmd)

        status_code, payload = await self.runner.run(cmd, context, started_at=started_at)

        job.update(payload)
        job["http_status"] = status_code
        job["finished_at"] = datetime.now().isoformat()
