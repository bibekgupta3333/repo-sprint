"""Holder for the shared MasterOrchestrator and the last analysis result."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from sprint_agents.state import OrchestratorState

logger = logging.getLogger(__name__)


class OrchestratorService:
    """Owns the (optional) orchestrator instance, model switching and ``last_result``."""

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self.orchestrator: Any | None = None
        self.last_result: dict[str, Any] | None = None

    @property
    def ready(self) -> bool:
        return self.orchestrator is not None

    def initialize(self) -> None:
        """Build the orchestrator; on failure log and leave it unset."""
        logger.info("Initializing MasterOrchestrator …")
        try:
            self.orchestrator = self._factory()
            logger.info("MasterOrchestrator ready ✓")
        except Exception as exc:
            logger.error("Orchestrator init failed: %s", exc)
            self.orchestrator = None

    @property
    def current_model(self) -> str:
        return self.orchestrator.ollama_client.config.model_name

    @property
    def ollama_base_url(self) -> str:
        return self.orchestrator.ollama_client.base_url

    @contextmanager
    def model_override(self, model_name: str | None) -> Iterator[str]:
        """Temporarily switch the Ollama model; yields the original model name."""
        config = self.orchestrator.ollama_client.config
        original_model = config.model_name
        switched = bool(model_name) and model_name != original_model
        if switched:
            config.model_name = model_name
            logger.info(f"Switched model from {original_model} to {model_name}")
        try:
            yield original_model
        finally:
            if switched:
                config.model_name = original_model
                logger.info(f"Restored model to {original_model}")

    async def invoke(self, input_state: OrchestratorState) -> OrchestratorState:
        """Run the (blocking) orchestrator in the default executor."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.orchestrator.invoke, input_state)
