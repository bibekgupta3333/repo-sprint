"""Characterization tests for the research harness (no Ollama calls)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from sprint_eval import harness
from sprint_eval.harness import ObjectiveResult


def test_run_research_harness_signature_is_stable() -> None:
    sig = inspect.signature(harness.run_research_harness)
    # runs_dir added deliberately (keeps run metrics out of the shared artifacts/runs);
    # the CLI's positional (output, claim_output) call still works.
    assert list(sig.parameters) == ["output_path", "claim_output_path", "runs_dir"]
    assert sig.parameters["runs_dir"].default is None
    assert sig.parameters["output_path"].default == "artifacts/research/research_harness.json"
    assert (
        sig.parameters["claim_output_path"].default
        == "artifacts/research/research_claim_report.json"
    )


def test_wilson_ci() -> None:
    assert harness._compute_wilson_ci(0, 0) is None
    ci = harness._compute_wilson_ci(4, 5)
    assert ci["point_estimate"] == pytest.approx(0.8)
    assert ci["lower"] == pytest.approx(0.37553, abs=1e-4)
    assert ci["upper"] == pytest.approx(0.96378, abs=1e-4)
    full = harness._compute_wilson_ci(5, 5)
    assert full["upper"] == 1.0


def test_binomial_test() -> None:
    assert harness._binomial_test_against_threshold(0, 0) is None
    assert harness._binomial_test_against_threshold(4, 5, 0.8) == pytest.approx(0.67232)


def test_score_citations() -> None:
    scores = harness._score_citations(["issue#1", "pr#5", "", "  ", 3], "see issue 1")
    assert scores == {
        "total": 2,
        "valid_count": 2,
        "relevant_count": 1,
        "validity_score": 1.0,
        "relevance_score": 0.5,
        "composite_score": 0.75,
    }
    assert harness._score_citations([], None)["composite_score"] == 0.0


def _results(local: bool = True, validation: int = 1, size: int = 1) -> list[ObjectiveResult]:
    names = [
        "objective_1_cross_repo_detection",
        "objective_2_blocker_detection",
        "objective_3_cold_start_synthetic",
        "objective_4_lora_drift_adaptation",
        "objective_5_explainability_quality",
    ]
    out = []
    for i, name in enumerate(names):
        details = {"dataset_size": size}
        if i == 0:
            details["uses_local_repos"] = local
        if i == 2:
            details["validation_count"] = validation
        out.append(ObjectiveResult(name, passed=True, claim_eligible=i in (0, 2), details=details))
    return out


def test_acceptance_gates_and_claim_report() -> None:
    results = _results()
    gates = harness._evaluate_acceptance_gates(results, {"fallback_rate": 0.0}, True)
    assert [g["name"] for g in gates] == [
        "strict_pipeline_fallback_rate_under_10_percent",
        "non_empty_objective_datasets_all_5",
        "cross_repo_benchmark_uses_local_repos",
        "synthetic_validation_has_non_zero_metrics",
        "statistical_summary_present",
    ]
    assert all(g["passed"] for g in gates)
    report = harness._build_claim_report(results, gates, {"s": 1})
    assert report["claim_ready"] is True
    assert [r["objective"] for r in report["eligible_objectives"]] == [
        "objective_1_cross_repo_detection",
        "objective_3_cold_start_synthetic",
    ]
    assert len(report["excluded_objectives"]) == 3

    bad = harness._evaluate_acceptance_gates(_results(local=False, size=0), {}, False)
    assert [g["passed"] for g in bad] == [False, False, False, True, False]
    assert bad[0]["value"] is None
    assert harness._build_claim_report(_results(), bad, {})["claim_ready"] is False


class _CannedHarness(harness.ResearchHarness):
    """ResearchHarness with canned objective/benchmark results (no agents, no Ollama)."""

    def __init__(self, results):
        super().__init__(tool_registry=object(), client_factory=lambda: object())
        self._results = results

    def run_objectives(self):
        return self._results

    def run_strict_pipeline_benchmark(self):
        return {"fallback_rate": 0.0, "errors": []}


def test_run_research_harness_writes_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(harness, "ResearchHarness", lambda **kw: _CannedHarness(_results()))
    out = tmp_path / "a" / "h.json"
    claim = tmp_path / "b" / "c.json"
    payload = harness.run_research_harness(str(out), str(claim))
    assert payload["status"] == "pass"
    assert payload["passed_objectives"] == 5
    assert payload["claim_ready"] is True
    assert payload["artifact_path"] == str(out)
    assert payload["claim_artifact_path"] == str(claim)
    on_disk = json.loads(out.read_text())
    assert list(on_disk) == [
        "timestamp",
        "mode",
        "status",
        "passed_objectives",
        "total_objectives",
        "results",
        "strict_pipeline_benchmark",
        "statistics",
        "acceptance_gates",
        "claim_ready",
    ]
    assert on_disk["statistics"]["objective_pass_rate"] == 1.0
    assert json.loads(claim.read_text())["mode"] == "strict"


def test_partial_status_when_an_objective_fails(tmp_path: Path) -> None:
    results = _results()
    results[1].passed = False
    payload = _CannedHarness(results).run(str(tmp_path / "h.json"), str(tmp_path / "c.json"))
    assert payload["status"] == "partial"
    assert payload["passed_objectives"] == 4


def test_fallback_rate() -> None:
    assert harness._fallback_rate({"a": None}) == 1.0
    assert harness._fallback_rate({"a": "llm", "b": "fallback", "c": None}) == 0.5


def test_strict_pipeline_benchmark_with_fake_orchestrator() -> None:
    class _Result:
        eval_mode = "strict"
        analysis_source = "llm"
        risk_source = "fallback"
        recommendation_source = None
        errors = None
        run_metrics_artifact = "x.json"

    class _Orch:
        def invoke(self, state):
            assert state.eval_mode == "strict"
            assert state.repositories == ["Mintplex-Labs/anything-llm"]
            return _Result()

    h = harness.ResearchHarness(
        tool_registry=object(), client_factory=lambda: object(), orchestrator_factory=_Orch
    )
    assert h.run_strict_pipeline_benchmark() == {
        "eval_mode": "strict",
        "source_breakdown": {"analysis": "llm", "risk": "fallback", "recommendation": None},
        "fallback_rate": 0.5,
        "errors": [],
        "run_metrics_artifact": "x.json",
    }


def test_discover_local_repo_candidates(tmp_path: Path) -> None:
    for name in ("a", "b", "c"):
        (tmp_path / "repos" / "org" / name / ".git").mkdir(parents=True)
    found = harness._discover_local_repo_candidates(limit=2, base=tmp_path)
    assert len(found) == 2
    assert all(f.startswith("repos/org/") for f in found)
    assert harness._discover_local_repo_candidates(base=tmp_path / "missing") == []


def test_run_writes_strict_run_metrics_next_to_output(tmp_path: Path) -> None:
    import sprint_agents.orchestrator as orchestrator_module

    class _Result:
        eval_mode = "strict"
        analysis_source = "llm"
        risk_source = "llm"
        recommendation_source = "llm"
        errors: list = []
        run_metrics_artifact = None

    class _Orch:
        def invoke(self, state):
            result = _Result()
            result.run_metrics_artifact = orchestrator_module.persist_run_metrics({"x": 1})
            return result

    class _Harness(harness.ResearchHarness):
        def run_objectives(self):
            return _results()

    h = _Harness(tool_registry=object(), client_factory=object, orchestrator_factory=_Orch)
    payload = h.run(str(tmp_path / "out" / "h.json"), str(tmp_path / "out" / "c.json"))
    artifact = Path(payload["strict_pipeline_benchmark"]["run_metrics_artifact"])
    assert artifact.parent == tmp_path / "out" / "runs"
    assert artifact.exists()


def test_main_writes_into_out_dir(tmp_path: Path, monkeypatch) -> None:
    calls = []

    def fake_run(output, claim, runs_dir=None):
        calls.append((output, claim))
        return {
            "status": "pass",
            "passed_objectives": 5,
            "total_objectives": 5,
            "strict_pipeline_benchmark": {},
            "claim_ready": True,
            "artifact_path": output,
            "claim_artifact_path": claim,
        }

    monkeypatch.setattr(harness, "run_research_harness", fake_run)
    assert harness.main(["--out", str(tmp_path)]) == 0
    assert calls == [
        (str(tmp_path / "research_harness.json"), str(tmp_path / "research_claim_report.json"))
    ]


def test_blocker_objective_passes_the_no_evidence_gate() -> None:
    """The stubbed blocker objective must reach the stub LLM tool, not abstain."""

    class _Registry:
        github_tool = feature_tool = vector_tool = llm_tool = None

    h = harness.ResearchHarness(tool_registry=_Registry(), client_factory=lambda: None)
    result = h.objective_blocker_detection()
    assert result.details["risk_source"] == "llm"
    assert result.passed
