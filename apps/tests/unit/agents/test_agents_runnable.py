"""Regression tests for the fixes that make the pipeline run against a real qwen3/Ollama."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sprint_agents import runtime_paths
from sprint_agents.agents import DataCollectorAgent, EmbeddingAgent
from sprint_agents.llm_prompts import (
    parse_completion_response,
    parse_recommendation_response,
    parse_risk_response,
)
from sprint_agents.metrics_logger import persist_run_metrics
from sprint_agents.state import GitHubIssue, OrchestratorState
from sprint_cli import agent_cli

# ----------------------------------------------------------------- parsers


def test_completion_parser_ignores_think_block_braces():
    reply = '<think>maybe {"completion_probability": 5}?</think>\n{"completion_probability": 80}'
    assert parse_completion_response(reply)["completion_probability"] == 80.0


@pytest.mark.parametrize(
    "reply",
    [
        '{"risks": [{"risk_type": "a", "severity": "High"}]}',
        '{"identified_risks": [{"risk_type": "a", "severity": "high"}]}',
        '{"risk_type": "a", "severity": "HIGH", "affected_issues": [4]}',
        '<think>[{"risk_type": "x"}]</think>[{"risk_type": "a", "severity": 0.8}]',
    ],
)
def test_risk_parser_accepts_json_mode_shapes(reply):
    risks = parse_risk_response(reply)["risks"]
    assert [(r["risk_type"], r["severity"]) for r in risks] == [("a", 0.8)]


@pytest.mark.parametrize(
    "reply",
    [
        '{"recommendations": [{"title": "t"}]}',
        '{"interventions": [{"title": "t"}]}',
        '{"title": "t", "priority": "high"}',
    ],
)
def test_recommendation_parser_accepts_json_mode_shapes(reply):
    result = parse_recommendation_response(reply)
    assert result["error"] is None
    assert [r["title"] for r in result["recommendations"]] == ["t"]


# ----------------------------------------------------------- runtime paths


def test_run_metrics_default_to_project_artifacts_or_env(monkeypatch, tmp_path):
    monkeypatch.delenv("REPO_SPRINT_ARTIFACTS_DIR", raising=False)
    assert runtime_paths.runs_dir() == runtime_paths.ARTIFACTS_DIR / "runs"
    assert runtime_paths.github_cache_dir() == runtime_paths.PROJECT_ROOT / ".cache" / "github"

    monkeypatch.setenv("REPO_SPRINT_ARTIFACTS_DIR", str(tmp_path / "art"))
    monkeypatch.chdir(tmp_path)
    path = Path(persist_run_metrics({"x": 1}))
    assert path.parent == (tmp_path / "art" / "runs").resolve()
    assert json.loads(path.read_text()) == {"x": 1}
    assert runtime_paths.github_cache_dir() == (tmp_path / "art" / ".cache" / "github").resolve()
    assert runtime_paths.runs_dir(tmp_path / "other") == (tmp_path / "other" / "runs").resolve()


# ------------------------------------------------------------------ agents


class _ExplodingGitHubTool:
    def __getattr__(self, name):
        raise AssertionError(f"GitHub tool must not be called ({name})")


class _Registry:
    github_tool = _ExplodingGitHubTool()
    vector_tool = None


def test_data_collector_uses_supplied_sprint_data_without_fetching():
    state = OrchestratorState(
        repositories=["a/b"],
        github_issues=[GitHubIssue(number=1, title="t", state="open")],
    )
    state = DataCollectorAgent(_Registry()).execute(state)
    assert state.execution_logs == [
        "[data_collector] Using supplied sprint data: 1 issues, 0 PRs, 0 commits"
    ]
    assert state.errors == []


def test_embedding_agent_retries_lower_case_slug():
    seen: list[str] = []

    class Chroma:
        def query_similar_sprints(self, owner, repo, sprint_id=None, features=None, k=8):
            seen.append(f"{owner}/{repo}")
            if owner != owner.lower():
                return {"similar_sprints": []}
            return {
                "similar_sprints": [{"sprint_id": "s1", "similarity": 0.9}],
                "evidence_citations": [],
                "context_text": "ctx",
            }

    agent = EmbeddingAgent(_Registry())
    agent._chroma = Chroma()
    state = agent.execute(OrchestratorState(repositories=["Mintplex-Labs/anything-llm"]))
    assert seen == ["Mintplex-Labs/anything-llm", "mintplex-labs/anything-llm"]
    assert state.similar_sprint_ids == ["s1"]


# --------------------------------------------------------------------- CLI


SPRINTS = [
    {"sprint_id": "sprint_001", "repo": "o/r", "issues": [], "prs": [], "commits": []},
    {
        "sprint_id": "sprint_002",
        "repo": "o/r",
        "start_date": "2026-01-01",
        "end_date": "2026-01-14",
        "issues": [{"number": 5, "title": "x", "state": "closed", "labels": [{"name": "bug"}]}],
        "prs": [{"number": 6}],
        "commits": [{"sha": "abc"}],
    },
]


def test_load_sprint_and_build_state(tmp_path):
    path = tmp_path / "sprints.json"
    path.write_text(json.dumps(SPRINTS))
    assert agent_cli.load_sprint(path)["sprint_id"] == "sprint_001"
    sprint = agent_cli.load_sprint(path, "sprint_002")
    with pytest.raises(ValueError, match="not found"):
        agent_cli.load_sprint(path, "sprint_999")

    state = agent_cli.build_sprint_state(sprint, eval_mode="strict")
    assert state.repositories == ["o/r"] and state.sprint_id == "sprint_002"
    assert state.eval_mode == "strict"
    assert state.github_issues[0].labels == ["bug"]
    assert (len(state.github_prs), len(state.commits)) == (1, 1)
    assert state.milestone_data == {"created_at": "2026-01-01", "due_on": "2026-01-14"}
    assert agent_cli.build_sprint_state(sprint, ["x/y"]).repositories == ["x/y"]


def test_analyze_with_sprint_file_passes_state_and_artifacts_dir(tmp_path, monkeypatch, capsys):
    path = tmp_path / "sprints.json"
    path.write_text(json.dumps(SPRINTS))
    captured: dict = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {
            "status": "success",
            "analysis": {"completion_probability": None, "health_status": None},
            "sources": {"analysis": "llm"},
            "run_metrics_artifact": "/x/run.json",
        }

    monkeypatch.setattr(agent_cli, "run_sprint_analysis", fake_run)
    argv = ["analyze", "-f", str(path), "-s", "sprint_002", "--artifacts-dir", str(tmp_path)]
    assert agent_cli.main(argv) == 0
    assert captured["input_state"].sprint_id == "sprint_002"
    assert captured["artifacts_dir"] == str(tmp_path)
    out = capsys.readouterr().out
    assert "Completion: N/A" in out and "Sources: analysis=llm" in out
    assert agent_cli.main(["analyze"]) == 2


def test_run_sprint_analysis_tolerates_missing_completion(monkeypatch, tmp_path):
    """A None completion_probability used to crash the summary log and report 'error'."""

    class FakeOrchestrator:
        def invoke(self, state):
            state.sprint_analysis = {"completion_probability": None}
            state.run_metrics_artifact = "x.json"
            return state

    monkeypatch.setattr(agent_cli, "create_orchestrator", lambda **kw: FakeOrchestrator())
    result = agent_cli.run_sprint_analysis(["o/r"], output_file=str(tmp_path / "out.json"))
    assert result["status"] == "success"
    assert (tmp_path / "out.json").is_file()
    assert agent_cli._fmt_percent(None) == "N/A"
    assert agent_cli._fmt_percent(42) == "42.0%"
