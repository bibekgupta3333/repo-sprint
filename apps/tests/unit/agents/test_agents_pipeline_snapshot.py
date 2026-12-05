"""Characterization tests: run MasterOrchestrator end to end against in-memory fakes.

Goldens live in ``golden/``. Regenerate (only when behaviour is meant to change) with
``UPDATE_AGENT_GOLDENS=1 pytest apps/tests/unit/agents``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sprint_agents.orchestrator import MasterOrchestrator
from sprint_agents.state import GitHubIssue, OrchestratorState

GOLDEN_DIR = Path(__file__).parent / "golden"
UPDATE = os.environ.get("UPDATE_AGENT_GOLDENS") == "1"

# Fields that carry wall-clock values or file paths that differ per run.
VOLATILE_TOP_LEVEL = {"execution_timestamp", "run_metrics_artifact"}
VOLATILE_RUN_METRICS = {"timestamp", "latency_seconds"}


def _input_state(eval_mode: str = "resilient") -> OrchestratorState:
    return OrchestratorState(
        repositories=["acme/widgets"],
        sprint_id="sprint_042",
        eval_mode=eval_mode,
        github_issues=[
            GitHubIssue(number=1, title="Fix login", body="see acme/gadgets#9", state="closed"),
            GitHubIssue(number=2, title="Dark mode", body=None, state="open", labels=["ui"]),
            GitHubIssue(number=3, title="Slow query", body="perf", state="open"),
        ],
        github_prs=[{"number": 10, "state": "open"}],
        commits=[{"sha": "abc", "message": "wip"}],
        milestone_data={"created_at": "2026-01-01T00:00:00", "due_on": "2026-01-15T00:00:00"},
    )


def _snapshot(result: OrchestratorState, client, scrub) -> dict:
    data = result.dict()
    for key in VOLATILE_TOP_LEVEL:
        data.pop(key, None)
    for key in VOLATILE_RUN_METRICS:
        data.get("run_metrics", {}).pop(key, None)
    return scrub(json.loads(json.dumps({"state": data, "llm_calls": client.calls}, default=str)))


SCENARIOS = {
    # name: (ollama mode, eval_mode, similar sprints available)
    "llm_good_resilient": ("good", "resilient", True),
    "llm_good_strict": ("good", "strict", True),
    "llm_down_resilient": ("down", "resilient", True),
    "llm_garbage_resilient": ("garbage", "resilient", True),
    "llm_garbage_strict": ("garbage", "strict", True),
    "abstain_no_evidence": ("good", "resilient", False),
}


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_orchestrator_end_to_end_matches_golden(
    scenario, isolated_pipeline, fake_ollama_factory, fake_chroma_cls, scrubber, monkeypatch
):
    mode, eval_mode, has_evidence = SCENARIOS[scenario]
    if not has_evidence:
        monkeypatch.setattr(fake_chroma_cls, "similar", [])

    client = fake_ollama_factory(mode)
    orchestrator = MasterOrchestrator(ollama_client=client)
    result = orchestrator.invoke(_input_state(eval_mode))

    # run metrics go to $REPO_SPRINT_ARTIFACTS_DIR/runs (tmp_path/artifacts here), not the cwd
    artifact = Path(result.run_metrics_artifact)
    assert artifact.parent == (isolated_pipeline / "artifacts" / "runs").resolve()
    assert artifact.name.startswith("run_metrics_") and artifact.is_file()

    snapshot = _snapshot(result, client, scrubber)
    golden_path = GOLDEN_DIR / f"{scenario}.json"
    if UPDATE or not golden_path.exists():
        GOLDEN_DIR.mkdir(exist_ok=True)
        golden_path.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
        if not UPDATE:
            pytest.fail(f"golden {golden_path.name} was missing and has been written; rerun")
    expected = json.loads(golden_path.read_text())
    assert snapshot == expected


def test_stream_yields_every_node_in_order(isolated_pipeline, fake_ollama_factory):
    orchestrator = MasterOrchestrator(ollama_client=fake_ollama_factory("good"))
    nodes = [next(iter(chunk)) for chunk in orchestrator.stream(_input_state())]
    assert nodes == [
        "router",
        "data_collector",
        "dependency_graph",
        "feature_engineer",
        "synthetic_data_generator",
        "embedding_agent",
        "llm_reasoner",
        "sprint_analyzer",
        "lora_training_orchestrator",
        "risk_assessor",
        "recommender",
        "explainer",
    ]


def test_router_rejects_empty_repositories(isolated_pipeline, fake_ollama_factory):
    orchestrator = MasterOrchestrator(ollama_client=fake_ollama_factory("good"))
    with pytest.raises(ValueError, match="No repositories provided"):
        orchestrator.invoke(OrchestratorState(repositories=[]))


def test_default_orchestrator_runs_with_ollama_unreachable(isolated_pipeline, monkeypatch):
    """No client injected: the real OllamaClient is built, every HTTP call is refused."""
    import httpx

    from sprint_agents import llm_config

    real_client = httpx.Client

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(
        llm_config.httpx,
        "Client",
        lambda *a, **kw: real_client(*a, **{**kw, "transport": httpx.MockTransport(refuse)}),
    )
    orchestrator = MasterOrchestrator()
    assert orchestrator.ollama_client._ollama_available is False

    result = orchestrator.invoke(_input_state())
    assert result.workflow_complete is True
    # Resilient mode: the reasoner reports the outage, risk/recommendation degrade to fallbacks.
    assert result.analysis_source == "error"
    assert result.risk_source == "fallback"
    assert result.recommendation_source == "fallback"
    assert result.identified_risks and result.recommendations
    assert any("Ollama API error" in e for e in result.errors)
    assert result.narrative_explanation.startswith("# Sprint Intelligence Report")
