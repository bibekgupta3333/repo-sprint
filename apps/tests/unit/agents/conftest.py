"""Shared fixtures for sprint_agents unit tests.

Every external collaborator (Ollama, ChromaDB, local git scraping, the
synthetic generator and the feature extractor from sprint_common) is replaced
with a small deterministic fake, so the pipeline runs fully in memory.
"""

from __future__ import annotations

import json
import re
import sys
import types
from typing import Any

import pytest

GOOD_COMPLETION = json.dumps(
    {
        "completion_probability": 0.72,
        "health_status": "On Track",
        "confidence_score": 80,
        "reasoning": "Issue #1 closed quickly; PR merge rate is healthy.",
    }
)
GOOD_RISKS = json.dumps(
    [
        {
            "risk_type": "Review Bottleneck",
            "severity": 0.7,
            "description": "Two PRs waiting on review",
            "affected_issues": ["#2", 3],
        },
        {"risk_type": "velocity_gap", "severity": "bad", "description": "Slow"},
    ]
)
GOOD_RECOMMENDATIONS = (
    "```json\n"
    + json.dumps(
        {
            "recommendations": [
                {
                    "title": "Rotate reviewers",
                    "description": "short",
                    "priority": "urgent",
                    "expected_impact": "Faster merges",
                    "action": "Assign a reviewer each day",
                },
                {
                    "title": "rotate reviewers",
                    "description": "duplicate title",
                    "priority": "low",
                },
            ]
        }
    )
    + "\n```"
)


class FakeOllamaClient:
    """Records every prompt and replies with canned text chosen by prompt prefix."""

    def __init__(self, mode: str = "good") -> None:
        self.mode = mode
        self.calls: list[dict[str, Any]] = []
        self.base_url = "http://fake-ollama"
        self.config = types.SimpleNamespace(model_name="fake-model")

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> str:
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if self.mode == "down":
            raise RuntimeError("Ollama API error: connection refused")
        if self.mode == "garbage":
            return "I am not JSON at all"
        if prompt.startswith("Analyze this sprint"):
            return GOOD_COMPLETION
        if prompt.startswith("Identify risks"):
            return GOOD_RISKS
        if prompt.startswith("Generate interventions"):
            return GOOD_RECOMMENDATIONS
        return ""


SIMILAR_SPRINTS = [
    {
        "sprint_id": "sprint_007",
        "repo": "acme/widgets",
        "similarity": 0.82,
        "risk_score": 0.61,
        "is_at_risk": True,
        "content": "Sprint 7 summary: 4 open issues, 2 stalled PRs.",
    },
    {
        "sprint_id": "sprint_003",
        "repo": "acme/gadgets",
        "similarity": 0.55,
        "risk_score": 0.2,
        "is_at_risk": False,
        "content": "Sprint 3 summary: smooth delivery.",
    },
]


class FakeSprintChromaDB:
    """In-memory stand-in for sprint_common.vectorstore.SprintChromaDB."""

    similar: list[dict[str, Any]] = SIMILAR_SPRINTS

    def query_similar_sprints(self, owner, repo, sprint_id=None, features=None, k=8):
        return {
            "similar_sprints": [dict(s) for s in self.similar][:k],
            "evidence_citations": (
                ["https://github.com/acme/widgets/issues/7"] if self.similar else []
            ),
            "context_text": "Historical context block." if self.similar else "",
        }

    def get_sprint_evidence(self, owner, repo, sprint_id):
        return {
            "issues": [{"url": f"https://github.com/{owner}/{repo}/issues/1"}, {"url": "nope"}],
            "prs": [{"url": f"https://github.com/{owner}/{repo}/pull/2"}],
            "commits": [{"url": f"https://github.com/{owner}/{repo}/commit/abc"}],
        }


class FakeLocalScraper:
    def __init__(self, repo_path: str) -> None:
        raise Exception(f"Not a git repository: {repo_path}")


class FakeFeatureExtractor:
    def __init__(self, repo_data: dict, sprint: dict) -> None:
        self.sprint = sprint

    def extract_metrics(self) -> dict[str, Any]:
        issues = self.sprint["issues"]
        closed = sum(1 for i in issues if i.get("state") == "closed")
        return {
            "days_span": 14,
            "total_issues": len(issues),
            "closed_issues": closed,
            "issue_resolution_rate": closed / max(1, len(issues)),
            "pr_merge_rate": 0.4,
            "commit_frequency": 1.5,
            "code_concentration": 0.75,
            "author_participation": 0.2,
            "language_breakdown": {"Python": 3},
        }


class FakeSyntheticSprintGenerator:
    def __init__(self, personas: str = "auto", seed: int = 0) -> None:
        self.personas = personas
        self.seed = seed

    def generate(self, count: int, repo_name: str) -> list[dict[str, Any]]:
        return [
            {
                "sprint_id": f"syn_{i}",
                "metrics": {"issue_resolution_rate": 0.1 * i, "pr_merge_rate": 0.5},
                "risk_label": {"is_at_risk": i % 2 == 0},
            }
            for i in range(3)
        ]


def _fake_module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def isolated_pipeline(monkeypatch, tmp_path):
    """Run inside tmp_path with every sprint_common / chromadb dependency faked.

    Artifacts (run metrics) go to ``tmp_path/artifacts`` via REPO_SPRINT_ARTIFACTS_DIR.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REPO_SPRINT_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setitem(sys.modules, "chromadb", None)  # forces ImportError
    fakes = {
        "sprint_common.vectorstore": _fake_module(
            "sprint_common.vectorstore", SprintChromaDB=FakeSprintChromaDB
        ),
        "sprint_common.ingest.core.local_scraper": _fake_module(
            "sprint_common.ingest.core.local_scraper", LocalScraper=FakeLocalScraper
        ),
        "sprint_common.data.features": _fake_module(
            "sprint_common.data.features", FeatureExtractor=FakeFeatureExtractor
        ),
        "sprint_common.data.synthetic_generator": _fake_module(
            "sprint_common.data.synthetic_generator",
            SyntheticSprintGenerator=FakeSyntheticSprintGenerator,
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(FakeSprintChromaDB, "similar", SIMILAR_SPRINTS)
    return tmp_path


_TS_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?")


def scrub(value: Any) -> Any:
    """Replace timestamps so snapshots are stable."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, str):
        return _TS_PATTERN.sub("<TS>", value)
    return value


@pytest.fixture
def fake_ollama_factory():
    return FakeOllamaClient


@pytest.fixture
def scrubber():
    return scrub


@pytest.fixture
def fake_chroma_cls():
    return FakeSprintChromaDB
