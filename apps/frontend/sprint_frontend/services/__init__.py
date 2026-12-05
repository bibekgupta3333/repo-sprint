"""Stateful services backing the web app's routes."""

from __future__ import annotations

from dataclasses import dataclass

from .analysis import AnalysisService
from .data_files import SprintDataFiles
from .history import InferenceHistoryStore
from .orchestrator import OrchestratorService
from .pipeline import OrgPipelineJobRegistry, OrgPipelineRunner


@dataclass
class AppServices:
    """Bundle of the services one app instance shares across its routers."""

    orchestrator: OrchestratorService
    history: InferenceHistoryStore
    analysis: AnalysisService
    pipeline: OrgPipelineRunner
    jobs: OrgPipelineJobRegistry
    data_files: SprintDataFiles


__all__ = [
    "AnalysisService",
    "AppServices",
    "InferenceHistoryStore",
    "OrchestratorService",
    "OrgPipelineJobRegistry",
    "OrgPipelineRunner",
    "SprintDataFiles",
]
