"""Tests for the final-experiment runner using tiny in-memory fixtures.

Never touches ``artifacts/final_experiment`` or Ollama.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from sprint_eval import final_experiment as fe  # noqa: E402


def test_metric_columns_keep_label_inputs_but_model_uses_leakage_free_only() -> None:
    assert fe.METRIC_COLUMNS[: len(fe.NUMERIC_FEATURES)] == fe.NUMERIC_FEATURES
    for col in ("stalled_issues", "pr_merge_rate", "long_open_issues", "merged_prs"):
        assert col in fe.METRIC_COLUMNS
        assert col not in fe.NUMERIC_FEATURES
    assert len(set(fe.METRIC_COLUMNS)) == len(fe.METRIC_COLUMNS)


def test_sprint_row() -> None:
    row = fe.sprint_row(
        {
            "sprint_id": "s1",
            "metrics": {"stalled_issues": 4, "unique_authors": None, "language_breakdown": {}},
            "risk_label": {"is_at_risk": True},
        },
        "real",
    )
    assert row["stalled_issues"] == 4.0
    assert row["unique_authors"] == 0.0
    assert row["days_span"] == 0.0
    assert (row["label"], row["sprint_id"], row["source"]) == (1, "s1", "real")
    assert "language_breakdown" not in row


def test_rule_predict() -> None:
    frame = pd.DataFrame(
        {
            "stalled_issues": [3, 0, 0, 3],
            "pr_merge_rate": [0.4, 0.9, 0.4, 0.9],
            "issue_resolution_rate": [0.9, 0.9, 0.3, 0.9],
            "long_open_issues": [0, 0, 2, 0],
            "commit_frequency": [5, 5, 5, 5],
        }
    )
    # scores: 0.50, 0.00, 0.50, 0.30
    assert fe.rule_predict(frame).tolist() == [1, 0, 1, 0]


def test_metrics_helper() -> None:
    out = fe.metrics(np.array([1, 0, 1, 0]), np.array([1, 0, 0, 0]), np.array([0.9, 0.1, 0.4, 0.2]))
    assert out["Precision"] == 1.0
    assert out["Recall"] == 0.5
    assert out["Accuracy"] == 0.75
    assert out["AUC-ROC"] == 1.0
    assert "AUC-ROC" not in fe.metrics(np.array([1, 1]), np.array([1, 0]), np.array([0.2, 0.3]))


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("AT-RISK", 1),
        (" at risk.", 1),
        ("AT_RISK", 1),
        ("healthy", 0),
        ("dunno", -1),
        ("", -1),
        ("<think>Is it AT-RISK or HEALTHY? Merge rate is fine.</think>\nHEALTHY", 0),
        ("<THINK>\nhealthy vs at-risk...\n</THINK> AT-RISK", 1),
        ("<think>unterminated, mentions AT-RISK", -1),
    ],
)
def test_parse_llm_label(text: str, label: int) -> None:
    assert fe.parse_llm_label(text) == label


def test_build_llm_prompt_has_every_field() -> None:
    row = pd.Series({c: 1.0 for c in fe.METRIC_COLUMNS})
    prompt = fe.build_llm_prompt(row)
    assert "- Stalled issues: 1.0" in prompt
    assert "merge rate: 100.0%" in prompt


def test_agentic_frame_normalises_percent_f1() -> None:
    run = {
        "f1_score": 80,
        "latency_seconds": 2.0,
        "parse_success_rate": 1.0,
        "fallback_rate": 0.0,
        "citation_quality": {"score": 0.5},
        "counts": {"risks": 3},
    }
    frame = fe.agentic_frame([run, dict(run, f1_score=0.5)])
    assert frame["delivery_f1"].tolist() == [0.8, 0.5]
    assert list(frame.columns) == [
        "delivery_f1",
        "latency",
        "parse",
        "fallback",
        "citation",
        "risks",
    ]


def test_agentic_frame_empty_and_missing_fields() -> None:
    empty = fe.agentic_frame([])
    assert empty.empty and list(empty.columns) == fe.AGENTIC_COLUMNS
    frame = fe.agentic_frame([{"f1_score": None, "latency_seconds": 3}])
    assert np.isnan(frame["delivery_f1"][0]) and frame["latency"][0] == 3.0


@pytest.mark.parametrize(
    ("analysis", "label"),
    [
        ({"health_score": 40.0}, 1),
        ({"health_score": 80}, 0),
        ({"health_status": "critical"}, 1),
        ({"health_status": "on_track"}, 0),
        ({}, -1),
        (None, -1),
    ],
)
def test_health_to_label(analysis, label) -> None:
    assert fe.health_to_label(analysis, 55.0) == label


def test_llm_subset_is_balanced_deterministic_and_keeps_order() -> None:
    test = pd.DataFrame({"label": [1, 1, 1, 1, 0, 0]}, index=[10, 11, 12, 13, 14, 15])
    sub = fe.llm_subset(test, 2, seed=0)
    assert sorted(sub["label"]) == [0, 1]
    assert list(sub.index) == sorted(sub.index)
    assert sub.index.equals(fe.llm_subset(test, 2, seed=0).index)
    assert fe.llm_subset(test, None, 0) is test
    assert len(fe.llm_subset(test, 99, 0)) == 6


def test_sprint_state_kwargs_drops_diffs_and_label() -> None:
    raw = {
        "sprint_id": "s1",
        "repo": "o/r",
        "start_date": "2026-01-01",
        "end_date": "2026-01-14",
        "issues": [{"number": 3, "title": "t", "state": "closed", "labels": [{"name": "bug"}]}],
        "prs": [{"number": 4, "file_diffs": ["x"]}],
        "commits": [{"sha": "a", "diff": "x"}],
        "risk_label": {"is_at_risk": True},
    }
    kw = fe.sprint_state_kwargs(raw)
    assert kw["repositories"] == ["o/r"]
    assert kw["github_issues"][0]["labels"] == ["bug"]
    assert kw["github_prs"] == [{"number": 4}]
    assert kw["commits"] == [{"sha": "a"}]
    assert kw["milestone_data"] == {"created_at": "2026-01-01", "due_on": "2026-01-14"}
    assert "risk_label" not in json.dumps(kw)


def test_zero_shot_client_payload_is_deterministic(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    client = fe.OllamaZeroShotClient(seed=7)
    payload = client.payload("p")
    assert payload["model"] == "qwen3:0.6b"
    assert payload["options"] == {"temperature": 0.0, "seed": 7}
    assert payload["think"] is False
    monkeypatch.setenv("OLLAMA_MODEL", "gemma3:1b")
    assert fe.OllamaZeroShotClient().model == "gemma3:1b"


def test_model_installed_is_exact() -> None:
    assert fe.model_installed("qwen3:0.6b", ["qwen3:0.6b"])
    assert fe.model_installed("llama3", ["llama3:latest"])
    assert not fe.model_installed("llama3", ["llama3.2:1b"])


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload
        self.status_code = 200

    def json(self):
        return self._payload


class _FakeHttp:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.posts: list[dict] = []

    def get(self, url, timeout):
        return _FakeResponse({"models": [{"name": "qwen3:0.6b"}]})

    def post(self, url, json, timeout):
        self.posts.append(json)
        return _FakeResponse({"response": self.response_text})


def test_zero_shot_client_against_fake_http() -> None:
    http = _FakeHttp("<think>AT-RISK? no</think>HEALTHY")
    client = fe.OllamaZeroShotClient(model="qwen3:0.6b", http=http)
    assert client.available()
    assert client.classify("prompt") == 0
    assert http.posts[0]["options"]["temperature"] == 0.0
    assert not fe.OllamaZeroShotClient(model="llama3", http=http).available()


# ------------------------------------------------------------ end to end


def _sprint(i: int, rng: random.Random, prefix: str) -> dict:
    at_risk = i % 2 == 0
    metrics = {c: rng.random() * 10 for c in fe.METRIC_COLUMNS}
    metrics["unique_authors"] = (1 if at_risk else 8) + rng.random()
    metrics["stalled_issues"] = 4 if at_risk else 0
    issue_state = "open" if at_risk else "closed"
    return {
        "sprint_id": f"{prefix}{i}",
        "repo": "o/r",
        "metrics": metrics,
        "risk_label": {"is_at_risk": at_risk},
        "issues": [{"number": i, "title": "t", "state": issue_state}],
    }


@pytest.fixture
def tiny_root(tmp_path: Path) -> Path:
    rng = random.Random(0)
    data = tmp_path / "data"
    data.mkdir()
    (data / "real_sprints.json").write_text(json.dumps([_sprint(i, rng, "r") for i in range(40)]))
    (data / "syn.json").write_text(json.dumps([_sprint(i, rng, "s") for i in range(20)]))
    runs = tmp_path / "logged_runs"
    runs.mkdir(parents=True)
    for i in range(3):
        (runs / f"run_metrics_{i}.json").write_text(
            json.dumps(
                {
                    "f1_score": 0.5 + i / 10,
                    "latency_seconds": 10.0 + i,
                    "parse_success_rate": 1.0,
                    "fallback_rate": 0.0,
                    "citation_quality": {"score": 1.0},
                    "counts": {"risks": i},
                }
            )
        )
    return tmp_path


class _ExplodingLLM:
    def available(self):
        raise AssertionError("Ollama must not be contacted with skip_llm")

    def classify(self, prompt):
        raise AssertionError("Ollama must not be contacted with skip_llm")


class _FakeOrchestratorResult:
    def __init__(self, health_score: float, artifact: str):
        self.sprint_analysis = {"health_score": health_score, "health_status": "x"}
        self.analysis_source = "llm"
        self.risk_source = "llm"
        self.recommendation_source = "llm"
        self.errors: list[str] = []
        self.run_metrics_artifact = artifact


class _FakeOrchestrator:
    """Healthy (score 80) unless the sprint has open issues; writes a run-metrics file."""

    def __init__(self):
        self.states = []

    def invoke(self, state):
        import sprint_agents.orchestrator as orchestrator_module

        self.states.append(state)
        open_issues = sum(1 for i in state.github_issues if i.state == "open")
        if state.sprint_id.endswith("3"):
            raise RuntimeError("boom")
        path = orchestrator_module.persist_run_metrics(
            {
                "f1_score": 0.5,
                "latency_seconds": 1.0,
                "parse_success_rate": 1.0,
                "fallback_rate": 0.0,
                "citation_quality": {"score": 1.0},
                "counts": {"risks": open_issues},
            }
        )
        return _FakeOrchestratorResult(30.0 if open_issues else 80.0, path)


class _FakeLLM:
    def __init__(self):
        self.prompts: list[str] = []

    def available(self):
        return True

    def classify(self, prompt):
        self.prompts.append(prompt)
        return 1 if "Stalled issues: 4.0" in prompt else 0


def _config(root: Path, out: Path, skip_llm: bool, **kw) -> fe.ExperimentConfig:
    return fe.ExperimentConfig(
        out_dir=out,
        skip_llm=skip_llm,
        root=root,
        real_files=("data/real_sprints.json",),
        synthetic_file="data/syn.json",
        param_grid={"max_depth": [2], "learning_rate": [0.1], "n_estimators": [10]},
        cv_splits=2,
        model="fake-model",
        **kw,
    )


class _ExplodingAgentic:
    def evaluate(self, *args):
        raise AssertionError("the agentic pipeline must not run with skip_llm")


def test_runner_end_to_end_skip_llm(tiny_root: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    runner = fe.ExperimentRunner(
        _config(tiny_root, out, True, runs_dir=tiny_root / "logged_runs"),
        llm_client=_ExplodingLLM(),
        agentic_evaluator=_ExplodingAgentic(),
    )
    benchmark = runner.run()

    assert sorted(p.name for p in out.iterdir()) == [
        "confusion_matrices.png",
        "feature_importance.csv",
        "feature_importance.png",
        "final_benchmark.json",
        "results_barplot.png",
        "results_table.csv",
    ]
    assert json.loads((out / "final_benchmark.json").read_text()) == benchmark
    assert (benchmark["n_real_train"], benchmark["n_real_val"], benchmark["n_real_test"]) == (
        24,
        8,
        8,
    )
    assert benchmark["n_h3_train"] == 44
    assert list(benchmark["results"]) == [fe.B1, fe.B2, fe.H3, fe.AG]
    assert benchmark["results"][fe.B1]["F1 (at-risk)"] == pytest.approx(6 / 7)
    # No agentic predictions -> AG has no classification metrics; logged runs
    # only feed the operational medians.
    assert all(v is None for v in benchmark["results"][fe.AG].values())
    assert benchmark["agentic_n_runs"] == 3
    assert benchmark["agentic_medians_all"]["delivery_f1"] == pytest.approx(0.6)
    rc = benchmark["run_config"]
    assert (rc["model"], rc["temperature"], rc["seed"], rc["limit"]) == (
        "fake-model",
        0.0,
        42,
        None,
    )
    assert "git_sha" in rc
    assert benchmark["llm_stages"] == {fe.B4: None, fe.AG: None}

    # Feature importance is keyed by real feature names (was all zeros when
    # XGBoost was fit on numpy arrays and named its features f0..fN).
    gains = benchmark["feature_importance_gain"]
    assert set(gains) == set(fe.NUMERIC_FEATURES)
    assert max(gains.values()) > 0
    assert next(iter(gains)) == "unique_authors"  # the only informative column in the fixture

    table = pd.read_csv(out / "results_table.csv", index_col=0)
    assert list(table.columns) == [
        "F1 (at-risk)",
        "F1 (macro)",
        "Accuracy",
        "Precision",
        "Recall",
        "AUC-ROC",
    ]
    stdout = capsys.readouterr().out
    assert "Real sprints      : 40  (positive=20)" in stdout
    assert "train_h3 (real+synthetic):  44   pos rate = 0.50" in stdout
    assert "Skipping B4 — --skip-llm was given." in stdout


def test_runner_empty_runs_dir_does_not_crash(tiny_root: Path, tmp_path: Path) -> None:
    runner = fe.ExperimentRunner(
        _config(tiny_root, tmp_path / "o", True), llm_client=_ExplodingLLM()
    )
    benchmark = runner.run()
    assert benchmark["agentic_n_runs"] == 0
    assert benchmark["agentic_medians_all"]["latency"] is None


def _fake_agentic() -> tuple[fe.AgenticEvaluator, _FakeOrchestrator]:
    orch = _FakeOrchestrator()
    return fe.AgenticEvaluator(model="fake-model", orchestrator_factory=lambda: orch), orch


def test_runner_llm_stages_with_fakes(tiny_root: Path, tmp_path: Path) -> None:
    llm = _FakeLLM()
    evaluator, orch = _fake_agentic()
    out = tmp_path / "o"
    # A stale run from an earlier invocation must not be aggregated.
    (out / "runs").mkdir(parents=True)
    (out / "runs" / "run_metrics_old.json").write_text(json.dumps({"latency_seconds": 999}))
    runner = fe.ExperimentRunner(
        _config(tiny_root, out, False), llm_client=llm, agentic_evaluator=evaluator
    )
    benchmark = runner.run()
    assert len(llm.prompts) == 8
    assert benchmark["results"][fe.B4]["F1 (at-risk)"] == 1.0

    assert len(orch.states) == 8
    assert all(s.github_issues for s in orch.states)  # raw sprint data reached the pipeline
    preds = pd.read_csv(out / "agentic_predictions.csv")
    assert len(preds) == 8
    failed = preds[preds["y_pred"] < 0]
    assert len(failed) == 1 and "boom" in failed["error"].iloc[0]
    assert benchmark["llm_stages"][fe.AG] == {
        "n_sent": 8,
        "n_valid": 7,
        "elapsed_s": benchmark["llm_stages"][fe.AG]["elapsed_s"],
    }
    assert benchmark["results"][fe.AG]["F1 (at-risk)"] == 1.0
    assert benchmark["agentic_n_runs"] == 7  # this invocation only, not run_metrics_old.json
    assert len(list((out / "runs").glob("run_metrics_*.json"))) == 8


def test_runner_limit_caps_llm_stages(tiny_root: Path, tmp_path: Path) -> None:
    llm = _FakeLLM()
    evaluator, orch = _fake_agentic()
    runner = fe.ExperimentRunner(
        _config(tiny_root, tmp_path / "o", False, limit=3, seed=1),
        llm_client=llm,
        agentic_evaluator=evaluator,
    )
    benchmark = runner.run()
    assert len(llm.prompts) == 3
    assert len(orch.states) == 3
    assert benchmark["run_config"]["limit"] == 3
    assert benchmark["run_config"]["seed"] == 1
    assert benchmark["llm_stages"][fe.B4]["n_sent"] == 3
    assert benchmark["n_real_test"] == 8  # B1/B2/H3 still use the full test set


def test_unavailable_ollama_skips_both_llm_stages(tiny_root: Path, tmp_path: Path) -> None:
    class _Down(_FakeLLM):
        def available(self):
            return False

    runner = fe.ExperimentRunner(
        _config(tiny_root, tmp_path / "o", False),
        llm_client=_Down(),
        agentic_evaluator=_ExplodingAgentic(),
    )
    benchmark = runner.run()
    assert fe.B4 not in benchmark["results"]
    assert benchmark["run_config"]["llm_stages_ran"] == {"B4": False, "AG": False}


def test_cli_parser_defaults() -> None:
    args = fe.build_parser().parse_args([])
    assert args.out == fe.DEFAULT_OUT
    assert args.out.parts[-2:] == ("artifacts", "final_experiment")
    assert args.skip_llm is False
    assert (args.model, args.limit, args.seed, args.runs_dir) == (None, None, 42, None)
    args = fe.build_parser().parse_args(["--model", "gemma3:1b", "--limit", "5", "--seed", "3"])
    config = fe.config_from_args(args)
    assert (config.model, config.limit, config.seed) == ("gemma3:1b", 5, 3)
    assert config.resolved_runs_dir == fe.DEFAULT_OUT / "runs"
    with pytest.raises(SystemExit):
        fe.build_parser().parse_args(["--limit", "0"])
    with pytest.raises(SystemExit) as exc:
        fe.main(["--help"])
    assert exc.value.code == 0
