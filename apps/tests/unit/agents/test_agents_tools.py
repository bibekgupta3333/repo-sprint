"""Characterization tests for sprint_agents.tools (parsers, data tools, registry)."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import pytest

from sprint_agents import tools
from sprint_agents.llm_config import SYSTEM_PROMPTS
from sprint_agents.state import OrchestratorState, Recommendation, RiskItem
from sprint_agents.tools import (
    FeatureExtractionTool,
    GitHubDataTool,
    LLMInferenceTool,
    ToolRegistry,
    VectorStoreTool,
    guardrail_state_results,
    normalize_recommendation_item,
    normalize_risk_item,
    normalize_run_metrics,
    normalize_sprint_analysis,
    sanitize_result_payload,
)

GOLDEN = Path(__file__).parent / "golden" / "tools_parsers.json"
UPDATE = os.environ.get("UPDATE_AGENT_GOLDENS") == "1"

RISK_INPUTS = [
    '[{"risk_type": "x", "severity": 2, "affected_issues": ["#4", 5, "n/a", 1.5]}]',
    '```json\n{"risks": [{"risk_type": "y", "severity": "high"}, "skip"]}\n```',
    "no json here",
    "[not valid json]",
    "{}",
]
RECOMMENDATION_INPUTS = [
    '[{"title": "a"}, 3]',
    '{"recommendations": [{"title": "b"}]}',
    '{"recommendations": "nope"}',
    "plain text",
    "[broken",
]
COMPLETION_INPUTS = [
    '{"completion_probability": 0.5, "health_status": "AT RISK", "confidence_score": 1.5}',
    '{"health_score": 40}',
    "garbage without braces",
    "[1, 2]",
]


def _parser_outputs() -> dict:
    tool = LLMInferenceTool(None)
    return {
        "risks": [tool._parse_risk_response(r) for r in RISK_INPUTS],
        "recommendations": [tool._parse_recommendation_response(r) for r in RECOMMENDATION_INPUTS],
        "completion": [tool._parse_completion_response(r) for r in COMPLETION_INPUTS],
        "prompts": {
            "completion_empty": tool._build_completion_prompt({"a": 1.0}, None),
            "risk": tool._build_risk_analysis_prompt({"a": 1.0}, None),
            "recommendation_empty": tool._build_recommendation_prompt([], None),
        },
        "system_prompts": SYSTEM_PROMPTS,
        "normalizers": {
            "sprint_analysis_none": normalize_sprint_analysis(None),
            "sprint_analysis_list": normalize_sprint_analysis([1]),
            "risk_garbage": normalize_risk_item(42),
            "recommendation_none": normalize_recommendation_item(None),
            "run_metrics": normalize_run_metrics(
                {"latency_seconds": -3, "timestamp": 5, "citation_quality": {}, "counts": {}}
            ),
            "sanitize_analysis": sanitize_result_payload(
                {
                    "analysis": {
                        "completion_probability": 0.4,
                        "health_score": 30,
                        "risk_count": "7",
                    },
                    "risks": [{"risk_type": "A B"}],
                    "narrative": 5,
                    "narrative_explanation": None,
                }
            ),
            "sanitize_non_dict": sanitize_result_payload(["x"]),
        },
    }


def test_parsers_prompts_and_normalizers_match_golden():
    outputs = json.loads(json.dumps(_parser_outputs()))
    if UPDATE or not GOLDEN.exists():
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n")
    assert outputs == json.loads(GOLDEN.read_text())


def test_guardrail_state_results_rebuilds_models_and_dedupes():
    state = OrchestratorState(
        repositories=["a/b"],
        sprint_analysis={"completion_probability": 0.3},
        identified_risks=[RiskItem(risk_type="Stalled Work", severity=0.9, description="d")],
        recommendations=[
            Recommendation(
                title="t", description="d", priority="URGENT", expected_impact="i", action="a"
            )
        ],
        evidence_citations=["u", "u", ""],
        errors=["e", "e"],
        run_metrics={"latency_seconds": 1.23456},
    )
    out = guardrail_state_results(state)
    assert out.sprint_analysis["completion_probability"] == 30.0
    assert out.identified_risks[0].risk_type == "stalled_work"
    assert out.recommendations[0].priority == "high"
    assert out.evidence_citations == ["u"]
    assert out.errors == ["e"]
    assert out.run_metrics["latency_seconds"] == 1.2346
    assert out.run_metrics["counts"] == {
        "risks": 0,
        "recommendations": 0,
        "errors": 0,
        "execution_logs": 0,
    }


def test_llm_tool_routes_prompts_to_client():
    class Client:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, system_prompt=None):
            self.calls.append((prompt, system_prompt))
            return "[]"

    client = Client()
    tool = LLMInferenceTool(client)
    tool.predict_completion_probability({"x": 1.0}, None, system_prompt="sys")
    tool.analyze_risks({"x": 1.0})
    tool.generate_recommendations([{"risk_type": "r"}])
    assert [c[1] for c in client.calls] == ["sys", None, None]
    assert client.calls[0][0].startswith("Analyze this sprint")
    assert client.calls[1][0].startswith("Identify risks")
    assert client.calls[2][0].startswith("Generate interventions")


@pytest.fixture
def scraper_module(monkeypatch):
    def install(behaviour):
        class Scraper:
            def __init__(self, repo):
                if isinstance(behaviour, Exception):
                    raise behaviour

            def scrape_issues(self, state="all"):
                return [{"n": 1}]

            def scrape_pull_requests(self, state="all"):
                return [{"n": 2}, {"n": 3}]

            def scrape_commits(self, since=None):
                return [{"since": since}]

        module = types.ModuleType("sprint_common.ingest.core.local_scraper")
        module.LocalScraper = Scraper
        monkeypatch.setitem(sys.modules, module.__name__, module)

    return install


def test_github_tool_success_and_error_shapes(tmp_path, scraper_module):
    tool = GitHubDataTool(cache_dir=str(tmp_path / "cache"))
    assert (tmp_path / "cache").is_dir()

    scraper_module(None)
    issues = tool.fetch_issues("a/b")
    assert issues["issues"] == [{"n": 1}] and issues["total_count"] == 1
    assert issues["cache_hit"] is False and "last_updated" in issues
    assert tool.fetch_pull_requests("a/b") == {
        "status": "success",
        "pull_requests": [{"n": 2}, {"n": 3}],
        "total_count": 2,
    }
    assert tool.fetch_commits("a/b", since="x")["commits"] == [{"since": "x"}]
    assert tool.fetch_commits("a/b")["commits"] == [{"since": None}]

    scraper_module(Exception("Not a git repository: a/b"))
    assert tool.fetch_issues("a/b")["issues"] == []
    assert tool.fetch_pull_requests("a/b")["total_count"] == 0
    assert tool.fetch_commits("a/b")["status"] == "success"

    scraper_module(Exception("boom"))
    assert tool.fetch_issues("a/b") == {"status": "error", "issues": [], "error": "boom"}
    assert tool.fetch_pull_requests("a/b") == {
        "status": "error",
        "pull_requests": [],
        "error": "boom",
    }
    assert tool.fetch_commits("a/b") == {"status": "error", "commits": [], "error": "boom"}
    assert tool._get_cache_key("a/b", "issues") == tool._get_cache_key("a/b", "issues")

    # A missing scraper only degrades gracefully for issues; PRs/commits report an error.
    scraper_module(ImportError("no scraper"))
    assert tool.fetch_issues("a/b")["status"] == "success"
    assert tool.fetch_pull_requests("a/b")["error"] == "no scraper"
    assert tool.fetch_commits("a/b")["status"] == "error"


def test_feature_tool_falls_back_when_extractor_fails(monkeypatch):
    module = types.ModuleType("sprint_common.data.features")

    class Broken:
        def __init__(self, **kwargs):
            raise RuntimeError("bad")

    module.FeatureExtractor = Broken
    monkeypatch.setitem(sys.modules, module.__name__, module)
    features = FeatureExtractionTool().extract_all_features({"issues": []})
    assert set(features) == {"temporal", "code", "sentiment"}
    assert features["temporal"]["completion_percentage"] == 0.0


def test_vector_tool_without_chromadb(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    tool = VectorStoreTool(db_path=str(tmp_path / "db"))
    assert tool.client is None and tool.collection is None
    assert tool.upsert_sprint("s", [0.1], {}, "t") == {
        "status": "error",
        "error": "ChromaDB not initialized",
    }
    empty = {"status": "success", "similar_sprints": [], "scores": []}
    assert tool.find_similar_sprints([0.1]) == empty
    assert tool.find_similar_sprints_by_text("q") == empty
    assert tool.retrieve_intervention_history("r") == []


def test_vector_tool_with_fake_collection(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    tool = VectorStoreTool(db_path=str(tmp_path / "db"))

    class Collection:
        def query(self, **kwargs):
            return {
                "ids": [["s1", "s2"]],
                "distances": [[0.25, 0]],
                "metadatas": [[{"repo": "a/b"}, {"repo": "c/d"}]],
            }

        def get(self, where, limit):
            return {"ids": ["x"], "metadatas": [{"sprint_id": "s1", "risk_type": "r"}, None]}

        def upsert(self, **kwargs):
            raise RuntimeError("disk full")

    tool.collection = Collection()
    expected = {
        "status": "success",
        "similar_sprints": [
            {"sprint_id": "s1", "similarity_score": 0.75, "repo": "a/b"},
            {"sprint_id": "s2", "similarity_score": 0, "repo": "c/d"},
        ],
        "scores": [0.75, 0],
    }
    assert tool.find_similar_sprints([0.1], k=2) == expected
    assert tool.find_similar_sprints_by_text("q", k=2) == expected
    assert tool.retrieve_intervention_history("r") == [
        {
            "sprint_id": "s1",
            "risk_type": "r",
            "intervention": None,
            "outcome": None,
            "impact": None,
        }
    ]
    assert tool.upsert_sprint("s", [0.1], {}, "t") == {"status": "error", "error": "disk full"}


def test_tool_registry_lookup(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "chromadb", None)
    registry = ToolRegistry(ollama_client="client")
    assert registry.get_tool("github") is registry.github_tool
    assert registry.get_tool("features") is registry.feature_tool
    assert registry.get_tool("vectors") is registry.vector_tool
    assert registry.get_tool("llm") is registry.llm_tool
    assert registry.llm_tool.ollama_client == "client"
    assert registry.get_tool("nope") is None
    assert (tmp_path / ".cache" / "github").is_dir()


def test_public_names_remain_importable():
    for name in [
        "ToolRegistry",
        "sanitize_result_payload",
        "LLMInferenceTool",
        "GitHubDataTool",
        "FeatureExtractionTool",
        "VectorStoreTool",
        "guardrail_state_results",
        "normalize_run_metrics",
        "normalize_sprint_analysis",
        "normalize_risk_item",
        "normalize_recommendation_item",
    ]:
        assert hasattr(tools, name), name
