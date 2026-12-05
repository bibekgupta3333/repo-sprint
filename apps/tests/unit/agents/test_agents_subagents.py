"""Characterization tests for the stand-alone agents (dependency graph, synthetic, LoRA, fallbacks)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

from sprint_agents.agents import (
    ExplainerAgent,
    FeatureEngineerAgent,
    RecommenderAgent,
    RiskAssessorAgent,
    evidence_is_sufficient,
)
from sprint_agents.dependency_graph_agent import DependencyGraphAgent
from sprint_agents.lora_training_orchestrator_agent import LoRATrainingOrchestratorAgent
from sprint_agents.state import GitHubIssue, OrchestratorState, RAGContext
from sprint_agents.synthetic_data_generator_agent import SyntheticDataGeneratorAgent

GOLDEN = Path(__file__).parent / "golden" / "subagents.json"
UPDATE = os.environ.get("UPDATE_AGENT_GOLDENS") == "1"
_REGISTRY = SimpleNamespace(llm_tool=None, feature_tool=None, github_tool=None, vector_tool=None)


def _dependency_graph() -> dict:
    state = OrchestratorState(
        repositories=["org/core", "org/web-app", "org/api"],
        github_issues=[
            GitHubIssue(
                number=5, title="t", body="blocked by org/api#12", state="open", labels=["blocked"]
            ),
            GitHubIssue(number=6, title="t", body="see web-app#3", state="open"),
        ],
    )
    two_repo = OrchestratorState(repositories=["org/a", "org/b"])
    return {
        "three": DependencyGraphAgent(_REGISTRY).execute(state).dependency_graph,
        "two": DependencyGraphAgent(_REGISTRY).execute(two_repo).dependency_graph,
    }


def _synthetic(isolated) -> dict:
    state = OrchestratorState(
        repositories=["a/b"],
        processed_data=[{"metrics": {"issue_resolution_rate": 0.2, "pr_merge_rate": 0.5}}] * 3,
    )
    out = SyntheticDataGeneratorAgent(_REGISTRY).execute(state)
    return {"validation": out.synthetic_validation, "count": len(out.synthetic_sprints)}


def _lora() -> dict:
    state = OrchestratorState(
        repositories=["org/repo"],
        sprint_analysis={"confidence_score": 0.4},
        lora_performance_tracker={
            "org/repo": {"project_id": "org/repo", "baseline_f1": 0.8, "num_observations": 4}
        },
        synthetic_sprints=[{"sprint_id": f"s{i}", "metrics": {"x": i}} for i in range(6)],
    )
    out = LoRATrainingOrchestratorAgent(_REGISTRY).execute(state)
    no_drift = LoRATrainingOrchestratorAgent(_REGISTRY).execute(
        OrchestratorState(repositories=[], feature_vector=[0.1, 0.2])
    )
    return {
        "tracker": out.lora_performance_tracker,
        "metrics": out.lora_metrics,
        "triggered": out.lora_training_triggered,
        "no_drift_tracker": no_drift.lora_performance_tracker,
    }


def _fallbacks() -> dict:
    risk_state = OrchestratorState(
        repositories=["a/b"],
        features={"temporal": {"velocity_gap": 0.3, "pr_merge_rate": 0.2}},
        sprint_analysis={"completion_probability": 30},
    )
    recommender = RecommenderAgent(SimpleNamespace(llm_tool=None), None)
    risks = [
        {"risk_type": t, "severity": s}
        for t, s in [
            ("review_bottleneck", 0.9),
            ("completion_risk", 0.5),
            ("dependency_risk", 0.2),
            ("team_burnout", 0.75),
            ("other", 0.1),
        ]
    ]
    return {
        "risks": RiskAssessorAgent(SimpleNamespace(llm_tool=None), None)._build_fallback_risks(
            risk_state
        ),
        "risks_empty": RiskAssessorAgent(
            SimpleNamespace(llm_tool=None), None
        )._build_fallback_risks(
            OrchestratorState(
                features={"temporal": {"pr_merge_rate": 0.9}},
                sprint_analysis={"completion_probability": 90},
            )
        ),
        "recommendations": recommender._build_fallback_recommendations(
            risks, evidence_pool=["u1", "u2"], limit=4
        ),
        "recommendations_zero_limit": recommender._build_fallback_recommendations(risks, limit=0),
        "normalized": recommender._normalize_recommendation({"priority": "Weird"}, []),
        "flatten": FeatureEngineerAgent(SimpleNamespace(feature_tool=None))._flatten_features(
            {"b": {"x": 3, "y": 1}, "a": {"z": 2.5, "s": True}, "c": 7}
        ),
    }


def _narrative() -> str:
    state = OrchestratorState(
        repositories=["a/b"],
        sprint_analysis={
            "completion_probability": 61,
            "health_status": "at_risk",
            "confidence_score": 0.7,
            "health_score": 52.3,
            "dependency_risk_score": 10,
            "key_signals": ["one", "two"],
        },
        llm_reasoning_explanation="because",
        rag_context=RAGContext(similar_sprints=[{"sprint_id": "s1", "similarity": 0.5}]),
        identified_risks=[
            {"risk_type": "x", "severity": 0.5, "description": "d", "affected_issues": [1]}
        ],
        recommendations=[
            {
                "title": "Low",
                "description": "d",
                "priority": "low",
                "expected_impact": "i",
                "action": "a",
            },
            {
                "title": "High",
                "description": "d",
                "priority": "high",
                "expected_impact": "i",
                "action": "b",
                "evidence_source": "e",
            },
        ],
        evidence_citations=["https://x"],
    )
    return ExplainerAgent()._build_narrative(state)


def test_subagents_match_golden(isolated_pipeline, scrubber):
    outputs = scrubber(
        json.loads(
            json.dumps(
                {
                    "dependency_graph": _dependency_graph(),
                    "synthetic": _synthetic(isolated_pipeline),
                    "lora": _lora(),
                    "fallbacks": _fallbacks(),
                    "narrative": _narrative(),
                },
                default=str,
            )
        )
    )
    # adapter ids embed a %Y%m%d_%H%M%S stamp
    outputs = json.loads(re.sub(r"_\d{8}_\d{6}", "_<STAMP>", json.dumps(outputs)))
    if UPDATE or not GOLDEN.exists():
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(outputs, indent=2, sort_keys=True) + "\n")
    assert outputs == json.loads(GOLDEN.read_text())


def test_evidence_is_sufficient_thresholds():
    assert evidence_is_sufficient(OrchestratorState()) == (False, 0.0)
    assert evidence_is_sufficient(OrchestratorState(rag_context=RAGContext())) == (False, 0.0)
    state = OrchestratorState(
        rag_context=RAGContext(similar_sprints=[{"similarity": 0.2}, {"similarity": None}])
    )
    assert evidence_is_sufficient(state) == (False, 0.2)
    assert evidence_is_sufficient(state, min_similarity=0.1) == (True, 0.2)
