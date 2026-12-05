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
    [("AT-RISK", 1), (" at risk.", 1), ("AT_RISK", 1), ("healthy", 0), ("dunno", -1)],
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
    assert frame["f1"].tolist() == [0.8, 0.5]
    assert list(frame.columns) == ["f1", "latency", "parse", "fallback", "citation", "risks"]


# ------------------------------------------------------------ end to end


def _sprint(i: int, rng: random.Random, prefix: str) -> dict:
    at_risk = i % 2 == 0
    metrics = {c: rng.random() * 10 for c in fe.METRIC_COLUMNS}
    metrics["unique_authors"] = (1 if at_risk else 8) + rng.random()
    metrics["stalled_issues"] = 4 if at_risk else 0
    return {"sprint_id": f"{prefix}{i}", "metrics": metrics, "risk_label": {"is_at_risk": at_risk}}


@pytest.fixture
def tiny_root(tmp_path: Path) -> Path:
    rng = random.Random(0)
    data = tmp_path / "data"
    data.mkdir()
    (data / "real_sprints.json").write_text(json.dumps([_sprint(i, rng, "r") for i in range(40)]))
    (data / "syn.json").write_text(json.dumps([_sprint(i, rng, "s") for i in range(20)]))
    runs = tmp_path / "artifacts" / "runs"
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


class _FakeLLM:
    def __init__(self):
        self.prompts: list[str] = []

    def available(self):
        return True

    def classify(self, prompt):
        self.prompts.append(prompt)
        return 1 if "Stalled issues: 4.0" in prompt else 0


def _config(root: Path, out: Path, skip_llm: bool) -> fe.ExperimentConfig:
    return fe.ExperimentConfig(
        out_dir=out,
        skip_llm=skip_llm,
        root=root,
        real_files=("data/real_sprints.json",),
        synthetic_file="data/syn.json",
        param_grid={"max_depth": [2], "learning_rate": [0.1], "n_estimators": [10]},
        cv_splits=2,
    )


def test_runner_end_to_end_skip_llm(tiny_root: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    runner = fe.ExperimentRunner(_config(tiny_root, out, True), llm_client=_ExplodingLLM())
    benchmark = runner.run()

    assert sorted(p.name for p in out.iterdir()) == [
        "confusion_matrices.png",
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
    assert benchmark["results"][fe.AG]["F1 (macro)"] is None
    assert benchmark["agentic_medians_all"]["f1"] == pytest.approx(0.6)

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


def test_runner_llm_stage_with_fake_client(tiny_root: Path, tmp_path: Path) -> None:
    llm = _FakeLLM()
    runner = fe.ExperimentRunner(_config(tiny_root, tmp_path / "o", False), llm_client=llm)
    benchmark = runner.run()
    assert len(llm.prompts) == 8
    assert benchmark["results"][fe.B4]["F1 (at-risk)"] == 1.0


def test_cli_parser_defaults() -> None:
    args = fe.build_parser().parse_args([])
    assert args.out == fe.DEFAULT_OUT
    assert args.out.parts[-2:] == ("artifacts", "final_experiment")
    assert args.skip_llm is False
    with pytest.raises(SystemExit) as exc:
        fe.main(["--help"])
    assert exc.value.code == 0
