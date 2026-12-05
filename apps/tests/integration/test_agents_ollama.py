"""Real-Ollama check: one analysis of a small sprint must get parsed output from the LLM.

Needs a running Ollama with ``$OLLAMA_MODEL`` (default ``qwen3:0.6b``) installed and the
project's ``chroma_db`` (opened for retrieval only). Run with
``pytest -m integration apps/tests/integration/test_agents_ollama.py``.
Skips (rather than fails) when Ollama or the model or chroma_db is missing.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from sprint_agents.llm_config import get_ollama_config
from sprint_agents.orchestrator import MasterOrchestrator
from sprint_agents.runtime_paths import chroma_dir
from sprint_agents.state import GitHubIssue, OrchestratorState

pytestmark = pytest.mark.integration

REPO = "mintplex-labs/anything-llm"


def _require_ollama_model() -> None:
    config = get_ollama_config()
    try:
        tags = httpx.get(f"{config.base_url.rstrip('/')}/api/tags", timeout=5).json()
    except Exception as e:
        pytest.skip(f"Ollama not reachable at {config.base_url}: {e}")
    installed = [m.get("name") for m in tags.get("models", [])]
    if config.model_name not in installed:
        pytest.skip(f"model {config.model_name} not installed (ollama pull {config.model_name})")


def _small_sprint() -> OrchestratorState:
    """Three issues, two PRs, two commits, shaped like data/*_sprints.json records."""
    return OrchestratorState(
        repositories=[REPO],
        sprint_id="integration_small_sprint",
        eval_mode="resilient",
        github_issues=[
            GitHubIssue(
                number=101,
                title="[BUG]: Workspace chat fails with Ollama provider",
                state="closed",
                labels=["possible bug"],
                created_at="2024-10-08T15:03:51Z",
                updated_at="2024-10-09T10:00:00Z",
            ),
            GitHubIssue(
                number=102,
                title="[FEAT]: Support custom embedding endpoint",
                state="open",
                labels=["enhancement"],
                created_at="2024-10-10T09:00:00Z",
            ),
            GitHubIssue(
                number=103,
                title="Docs: document Docker volume layout",
                state="open",
                created_at="2024-10-12T09:00:00Z",
            ),
        ],
        github_prs=[
            {
                "number": 201,
                "title": "Fix Ollama provider streaming",
                "state": "closed",
                "created_at": "2024-10-08T16:00:00Z",
                "merged_at": "2024-10-09T09:00:00Z",
                "additions": 40,
                "deletions": 12,
                "author": {"login": "dev1"},
            },
            {
                "number": 202,
                "title": "WIP custom embedder",
                "state": "open",
                "created_at": "2024-10-11T16:00:00Z",
                "additions": 300,
                "deletions": 5,
                "author": {"login": "dev2"},
            },
        ],
        commits=[
            {"sha": "aaa111", "message": "Fix streaming (#201)", "author": {"login": "dev1"}},
            {"sha": "bbb222", "message": "Bump version", "author": {"login": "dev1"}},
        ],
        milestone_data={"created_at": "2024-10-08T15:03:51Z", "due_on": "2024-10-21T15:03:51Z"},
    )


def test_one_llm_stage_produces_parsed_output(tmp_path: Path) -> None:
    _require_ollama_model()
    if not (chroma_dir() / "chroma.sqlite3").is_file():
        pytest.skip(f"no ChromaDB store at {chroma_dir()} (needed for retrieval evidence)")

    result = MasterOrchestrator(artifacts_dir=tmp_path).invoke(_small_sprint())

    sources = {
        "analysis": result.analysis_source,
        "risk": result.risk_source,
        "recommendation": result.recommendation_source,
    }
    assert result.workflow_complete is True
    assert "llm" in sources.values(), f"no LLM stage parsed: {sources}; errors={result.errors}"
    if result.analysis_source == "llm":
        assert 0 <= result.sprint_analysis["completion_probability"] <= 100
    assert Path(result.run_metrics_artifact).parent == (tmp_path / "runs").resolve()
