"""Final ML Project — Experiment Runner.

Reproduces the results table used in ``docs/PRESENTATION_SLIDES.md``.

* **Task:** binary classification of ``is_at_risk`` per 14-day sprint.
* **Data:** real sprints from 3 ingested repos + 200 persona-calibrated synthetic sprints.
* **Models:** rule-based oracle · XGBoost (real-only) · XGBoost (real+synth, "H3") ·
  zero-shot LLM (B4) · agentic LangGraph orchestrator + RAG (AG).

B4 and AG call a local Ollama and run on the same (optionally ``--limit``-ed)
subset of the real-only test set, at temperature 0 with a fixed seed. AG's
per-run metrics are written to ``<out>/runs/`` and only the runs of this
invocation are aggregated.

Outputs go to ``artifacts/final_experiment/`` by default (``--out`` to override)::

    python -m sprint_eval.final_experiment [--out DIR] [--skip-llm] [--model M]
        [--limit N] [--seed S]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from sprint_common.data.features import LEAKAGE_FREE_FEATURES
from sprint_common.paths import ARTIFACTS_DIR
from sprint_common.paths import PROJECT_ROOT as ROOT
from sprint_eval.run_metrics import glob_run_metrics, read_run_metrics, redirect_run_metrics

# Leakage-free feature set. The previous NUMERIC_FEATURES list included every
# input that RiskLabeler reads when assigning is_at_risk, so the classifier
# trivially recovered the labeler formula and reported F1=1.0 (target leakage,
# see ControlKeel finding ml.target_leakage). LEAKAGE_FREE_FEATURES drops the
# label-deriving inputs and their algebraic neighbors so the reported metric
# reflects real predictive signal rather than the labeler tautology.
NUMERIC_FEATURES = list(LEAKAGE_FREE_FEATURES)

# Every scalar sprint metric is kept as a DataFrame column: the rule baseline
# (B1) and the LLM prompt (B4) read label-input columns such as
# ``stalled_issues``. Only NUMERIC_FEATURES is ever used as model input X.
_LABEL_INPUT_COLUMNS = (
    "total_issues",
    "total_prs",
    "total_commits",
    "issue_resolution_rate",
    "pr_merge_rate",
    "commit_frequency",
    "stalled_issues",
    "long_open_issues",
    "closed_issues",
    "merged_prs",
    "code_changes",
)
METRIC_COLUMNS = NUMERIC_FEATURES + [c for c in _LABEL_INPUT_COLUMNS if c not in NUMERIC_FEATURES]

DEFAULT_OUT = ARTIFACTS_DIR / "final_experiment"
REAL_FILES = (
    "data/mintplex-labs_anything-llm_sprints.json",
    "data/MemPalace_mempalace_sprints.json",
    "data/bibekgupta3333_repo-sprint_sprints.json",
)
SYNTHETIC_FILE = "data/synthetic_sprints.json"
RUNS_SUBDIR = "runs"

PARAM_GRID = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.1, 0.2],
    "n_estimators": [100, 200],
    "subsample": [0.8, 1.0],
}

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
FALLBACK_MODEL = "qwen3:0.6b"
EVAL_TEMPERATURE = 0.0
DEFAULT_SEED = 42
# AG binary decision: sprint_analyzer's health_score (0-100) below this => at-risk.
DEFAULT_HEALTH_CUTOFF = 55.0

PROMPT = """You are a sprint health analyst. Given these sprint metrics, classify as AT-RISK or HEALTHY.

Sprint Metrics:
- Total commits: {total_commits}
- Total PRs: {total_prs} (merged: {merged_prs}, merge rate: {pr_merge_rate:.1%})
- Total issues: {total_issues} (resolved: {closed_issues}, resolution rate: {issue_resolution_rate:.1%})
- Stalled issues: {stalled_issues}
- Unreviewed PRs: {unreviewed_prs}
- Unique authors: {unique_authors}
- Commit frequency: {commit_frequency:.1f}/day

AT-RISK if it has many stalled issues, low merge/resolution rates, or stagnant activity.
Respond with ONLY one word: AT-RISK or HEALTHY"""

TARGET_NAMES = ["healthy", "at-risk"]
B1, B2, H3, B4 = (
    "B1 · Rule-based (oracle)",
    "B2 · XGB-Baseline",
    "H3 · XGB + synthetic",
    "B4 · Single-LLM zero-shot",
)
AG = "AG · Agentic + RAG (LangGraph)"


# --------------------------------------------------------------------------- #
#  Pure helpers                                                               #
# --------------------------------------------------------------------------- #


def sprint_row(sp: dict, source: str) -> dict:
    """Flatten one sprint into a DataFrame row (all METRIC_COLUMNS + label/id/source)."""
    m = sp.get("metrics", {})
    row = {k: float(m.get(k, 0) or 0) for k in METRIC_COLUMNS}
    row["label"] = int(bool(sp["risk_label"]["is_at_risk"]))
    row["sprint_id"] = sp.get("sprint_id", "")
    row["repo"] = sp.get("repo", "")
    row["source"] = source
    return row


def default_model() -> str:
    """``$OLLAMA_MODEL`` when set, else the app default ``qwen3:0.6b``."""
    return os.environ.get("OLLAMA_MODEL") or FALLBACK_MODEL


def model_installed(model: str, installed: list[str]) -> bool:
    """Exact Ollama tag match; an untagged ``model`` also matches ``model:latest``."""
    return model in installed or (":" not in model and f"{model}:latest" in installed)


def rule_predict(frame: pd.DataFrame) -> np.ndarray:
    """B1 rule baseline.

    Reads the labeler-input features directly from the dataframe. It is a
    transparent heuristic, not a learned model, so leakage from those
    features is acceptable and expected.
    """
    stalled = frame["stalled_issues"].to_numpy(dtype=float)
    pmr = frame["pr_merge_rate"].to_numpy(dtype=float)
    irr = frame["issue_resolution_rate"].to_numpy(dtype=float)
    longop = frame["long_open_issues"].to_numpy(dtype=float)
    cf = frame["commit_frequency"].to_numpy(dtype=float)
    score = (
        0.30 * (stalled >= 3).astype(float)
        + 0.20 * (pmr < 0.5).astype(float)
        + 0.15 * (irr < 0.4).astype(float)
        + 0.15 * (longop >= 2).astype(float)
        + 0.20 * (cf < 1.0).astype(float)
    )
    return (score >= 0.40).astype(int)


def metrics(y_true, y_pred, y_proba=None) -> dict:
    """F1 (at-risk / macro), accuracy, precision, recall and optional AUC-ROC."""
    out = {
        "F1 (at-risk)": f1_score(y_true, y_pred, zero_division=0),
        "F1 (macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        out["AUC-ROC"] = roc_auc_score(y_true, y_proba)
    return out


def build_llm_prompt(row: pd.Series) -> str:
    """Fill PROMPT from a DataFrame row."""
    return PROMPT.format(**{k: row[k] for k in METRIC_COLUMNS if k in row.index})


_THINK_BLOCK = re.compile(r"<think>.*?(</think>|$)", re.IGNORECASE | re.DOTALL)


def parse_llm_label(text: str) -> int:
    """Map an LLM reply to 1 (AT-RISK), 0 (HEALTHY) or -1 (unparseable).

    Reasoning models (qwen3, deepseek-r1) may prefix the answer with a
    ``<think>...</think>`` block that mentions both labels; it is dropped
    first (an unterminated block is dropped to the end of the text).
    """
    t = _THINK_BLOCK.sub(" ", text or "").strip().upper()
    if re.search(r"AT[_\s-]?RISK", t):
        return 1
    if "HEALTHY" in t:
        return 0
    return -1


AGENTIC_COLUMNS = ["delivery_f1", "latency", "parse", "fallback", "citation", "risks"]


def _num(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def agentic_frame(runs: list[dict]) -> pd.DataFrame:
    """Per-run operational metrics from ``run_metrics_*.json`` payloads.

    ``delivery_f1`` is the orchestrator's per-sprint delivery score (harmonic
    mean of PR-merge and issue-resolution rates), *not* a classification F1.
    Missing fields become NaN; an empty ``runs`` list gives an empty frame
    with the same columns.
    """
    rows = []
    for r in runs:
        f1 = _num(r.get("f1_score"))
        rows.append(
            {
                "delivery_f1": f1 / 100 if f1 > 1 else f1,
                "latency": _num(r.get("latency_seconds")),
                "parse": _num(r.get("parse_success_rate")),
                "fallback": _num(r.get("fallback_rate")),
                "citation": _num((r.get("citation_quality") or {}).get("score")),
                "risks": _num((r.get("counts") or {}).get("risks")),
            }
        )
    return pd.DataFrame(rows, columns=AGENTIC_COLUMNS)


def health_to_label(analysis: dict | None, cutoff: float = DEFAULT_HEALTH_CUTOFF) -> int:
    """AG decision: 1 (at-risk) if ``health_score < cutoff``, 0 if not, -1 if missing."""
    if not analysis:
        return -1
    hs = analysis.get("health_score")
    if isinstance(hs, (int, float)) and not math.isnan(hs):
        return int(hs < cutoff)
    status = str(analysis.get("health_status") or "").lower()
    if status in ("at_risk", "critical"):
        return 1
    if status in ("on_track", "healthy"):
        return 0
    return -1


def llm_subset(test: pd.DataFrame, limit: int | None, seed: int) -> pd.DataFrame:
    """Up to ``limit`` test rows for the LLM stages, label-balanced where possible.

    Rows are shuffled with ``seed``, taken round-robin across labels, then
    returned in their original test order. ``None`` (or a limit >= len) keeps all.
    """
    if limit is None or limit >= len(test):
        return test
    if limit <= 0:
        return test.iloc[0:0]
    rng = np.random.default_rng(seed)
    queues = [
        list(rng.permutation(group.index.to_numpy()))
        for _, group in sorted(test.groupby("label"), key=lambda kv: kv[0])
    ]
    picked: list = []
    while len(picked) < limit and any(queues):
        for q in queues:
            if q and len(picked) < limit:
                picked.append(q.pop(0))
    keep = set(picked)
    return test[[i in keep for i in test.index]]


def _github_issue_fields(raw: dict) -> dict:
    labels = [
        lbl if isinstance(lbl, str) else str((lbl or {}).get("name", ""))
        for lbl in raw.get("labels") or []
    ]
    return {
        "number": int(raw.get("number") or 0),
        "title": str(raw.get("title") or ""),
        "body": (raw.get("body") or "")[:500],
        "state": str(raw.get("state") or "open"),
        "labels": labels,
        "created_at": raw.get("created_at"),
        "updated_at": raw.get("updated_at"),
    }


def sprint_state_kwargs(sprint: dict) -> dict:
    """Pure: ``OrchestratorState`` kwargs for one raw sprint (label withheld).

    Passes the sprint's own issues, PRs and commits (diff payloads dropped) so
    the feature engineer computes real features. Seeding ``features`` alone
    does not work: ``FeatureEngineerAgent`` overwrites them from raw data.
    """
    return {
        "repositories": [sprint.get("repo") or "unknown/unknown"],
        "sprint_id": sprint.get("sprint_id"),
        "eval_mode": "resilient",
        "github_issues": [_github_issue_fields(i) for i in sprint.get("issues") or []],
        "github_prs": [
            {k: v for k, v in p.items() if k != "file_diffs"} for p in sprint.get("prs") or []
        ],
        "commits": [
            {k: v for k, v in c.items() if k != "diff"} for c in sprint.get("commits") or []
        ],
        "milestone_data": {
            "created_at": sprint.get("start_date", ""),
            "due_on": sprint.get("end_date", ""),
        },
    }


def git_sha(root: Path) -> str | None:
    """``git rev-parse HEAD`` (with a ``-dirty`` suffix for a modified tree), or None."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except (OSError, subprocess.CalledProcessError):
        return None


def _stratify(frame: pd.DataFrame):
    return frame["label"] if frame["label"].nunique() > 1 else None


def _xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    # X stays a DataFrame so XGBoost records the real feature names (otherwise
    # the booster names them f0..fN and name-based importance lookups are all 0).
    return frame[NUMERIC_FEATURES], frame["label"].values


def _report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, target_names=TARGET_NAMES, zero_division=0)


# --------------------------------------------------------------------------- #
#  Collaborators                                                              #
# --------------------------------------------------------------------------- #


class OllamaZeroShotClient:
    """Minimal Ollama ``/api/generate`` client for the B4 zero-shot baseline.

    Deterministic by default: temperature 0 and a fixed seed in ``options``;
    ``think: False`` stops reasoning models spending tokens on hidden thoughts.
    """

    def __init__(
        self,
        url: str = OLLAMA_URL,
        model: str | None = None,
        http=requests,
        temperature: float = EVAL_TEMPERATURE,
        seed: int = DEFAULT_SEED,
        timeout: float = 120,
    ) -> None:
        self.url = url
        self.model = model or default_model()
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout
        self._http = http

    def available(self) -> bool:
        try:
            r = self._http.get(OLLAMA_TAGS_URL, timeout=2)
            if r.status_code == 200:
                names = [m["name"] for m in r.json().get("models", [])]
                return model_installed(self.model, names)
        except Exception:
            return False
        return False

    def payload(self, prompt: str) -> dict:
        return {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"temperature": self.temperature, "seed": self.seed},
        }

    def classify(self, prompt: str) -> int:
        try:
            r = self._http.post(self.url, json=self.payload(prompt), timeout=self.timeout)
            return parse_llm_label(r.json().get("response", ""))
        except Exception:
            return -1


class AgenticEvaluator:
    """Runs the LangGraph ``MasterOrchestrator`` on raw sprints (the AG stage).

    ``orchestrator_factory`` (no args) is injectable for tests; by default it
    builds a ``MasterOrchestrator`` whose Ollama client uses ``model`` at
    ``temperature``. Run-metrics artifacts go to ``runs_dir``.
    """

    def __init__(
        self,
        model: str | None = None,
        temperature: float = EVAL_TEMPERATURE,
        health_cutoff: float = DEFAULT_HEALTH_CUTOFF,
        orchestrator_factory=None,
    ) -> None:
        self.model = model or default_model()
        self.temperature = temperature
        self.health_cutoff = health_cutoff
        self._orchestrator_factory = orchestrator_factory or self._default_orchestrator

    def _default_orchestrator(self):
        from sprint_agents.llm_config import OllamaClient, get_ollama_config
        from sprint_agents.orchestrator import MasterOrchestrator

        config = get_ollama_config().model_copy(
            update={"model_name": self.model, "temperature": self.temperature}
        )
        return MasterOrchestrator(ollama_client=OllamaClient(config))

    def evaluate(
        self, rows: pd.DataFrame, raw_sprints: dict[tuple[str, str], dict], runs_dir: Path
    ) -> tuple[pd.DataFrame, list[str]]:
        """Per-sprint predictions and the run-metrics files written by these runs."""
        from sprint_agents.state import OrchestratorState

        records: list[dict] = []
        artifacts: list[str] = []
        with redirect_run_metrics(runs_dir):
            orchestrator = self._orchestrator_factory()
            for i, (_, row) in enumerate(rows.iterrows()):
                key = (row.get("repo", ""), row["sprint_id"])
                record = {"repo": key[0], "sprint_id": key[1], "y_true": int(row["label"])}
                t0 = time.time()
                try:
                    result = orchestrator.invoke(
                        OrchestratorState(**sprint_state_kwargs(raw_sprints.get(key, {})))
                    )
                    analysis = result.sprint_analysis or {}
                    record.update(
                        y_pred=health_to_label(analysis, self.health_cutoff),
                        health_score=analysis.get("health_score"),
                        health_status=analysis.get("health_status"),
                        analysis_source=result.analysis_source,
                        risk_source=result.risk_source,
                        recommendation_source=result.recommendation_source,
                        n_errors=len(result.errors or []),
                        error="",
                    )
                    if result.run_metrics_artifact:
                        artifacts.append(result.run_metrics_artifact)
                except Exception as exc:  # one bad sprint must not sink the experiment
                    record.update(y_pred=-1, error=f"{type(exc).__name__}: {exc}"[:300])
                record["latency_s"] = round(time.time() - t0, 2)
                records.append(record)
                print(
                    f"  [{i + 1}/{len(rows)}] {key[0]} {key[1]}  true={record['y_true']} "
                    f"pred={record['y_pred']}  hs={record.get('health_score')}  "
                    f"src={record.get('analysis_source')}  {record['latency_s']:.1f}s"
                    + (f"  ERROR {record['error']}" if record["error"] else "")
                )
        return pd.DataFrame(records), artifacts


@dataclass(frozen=True)
class ExperimentConfig:
    """Where to read inputs, where to write outputs, and which stages to run.

    ``limit`` caps the test sprints sent to the LLM stages (B4, AG); ``None``
    sends all of them. ``runs_dir`` defaults to ``<out_dir>/runs``.
    """

    out_dir: Path = DEFAULT_OUT
    skip_llm: bool = False
    root: Path = ROOT
    real_files: tuple[str, ...] = REAL_FILES
    synthetic_file: str = SYNTHETIC_FILE
    runs_dir: Path | None = None
    param_grid: dict[str, list] = field(default_factory=lambda: dict(PARAM_GRID))
    cv_splits: int = 5
    model: str = field(default_factory=default_model)
    temperature: float = EVAL_TEMPERATURE
    seed: int = DEFAULT_SEED
    limit: int | None = None
    health_cutoff: float = DEFAULT_HEALTH_CUTOFF

    @property
    def resolved_runs_dir(self) -> Path:
        return Path(self.runs_dir) if self.runs_dir else Path(self.out_dir) / RUNS_SUBDIR


@dataclass
class Splits:
    """Real-only val/test plus the two training sets."""

    train_bl: pd.DataFrame
    train_h3: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


@dataclass
class LlmStageResult:
    """Per-sprint predictions of an LLM stage (B4 or AG) on the LLM subset."""

    predictions: pd.DataFrame  # columns include y_true, y_pred (-1 = no answer)
    elapsed_s: float = 0.0

    @property
    def valid(self) -> pd.DataFrame:
        return self.predictions[self.predictions["y_pred"] >= 0]


@dataclass(frozen=True)
class XgbResult:
    """A tuned XGBoost model with its cross-validation summary."""

    model: Any
    cv_mean: float
    cv_std: float


# --------------------------------------------------------------------------- #
#  Runner                                                                     #
# --------------------------------------------------------------------------- #
class ExperimentRunner:
    """Runs every stage of the final experiment and writes the artifacts.

    Stages: :meth:`load` -> :meth:`split` -> :meth:`run_rule_baseline` (B1) ->
    :meth:`run_xgb_baselines` (B2, H3) -> :meth:`run_llm_baseline` (B4) ->
    :meth:`run_agentic` (AG) -> :meth:`load_agentic` -> :meth:`report`.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        llm_client: OllamaZeroShotClient | None = None,
        agentic_evaluator: AgenticEvaluator | None = None,
    ) -> None:
        self.config = config
        self.out = config.out_dir
        self.llm_client = llm_client or OllamaZeroShotClient(
            model=config.model, temperature=config.temperature, seed=config.seed
        )
        self.agentic_evaluator = agentic_evaluator or AgenticEvaluator(
            model=config.model,
            temperature=config.temperature,
            health_cutoff=config.health_cutoff,
        )
        self.raw_sprints: dict[tuple[str, str], dict] = {}
        self.agentic_artifacts: list[str] | None = None
        self._ollama_on: bool | None = None

    # -- 0. setup ------------------------------------------------------------ #

    def setup(self) -> None:
        warnings.filterwarnings("ignore")
        sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
        np.random.seed(self.config.seed)
        self.out.mkdir(parents=True, exist_ok=True)
        print("Project root:", self.config.root)
        print("Artifacts   :", self.out)
        print(
            f"LLM config  : model={self.config.model} temperature={self.config.temperature} "
            f"seed={self.config.seed} limit={self.config.limit}"
        )

    # -- 1. load ------------------------------------------------------------- #

    def _read_json(self, rel: str) -> Any:
        with open(self.config.root / rel) as f:
            return json.load(f)

    def load(self) -> pd.DataFrame:
        """Load real + synthetic sprints into a unified DataFrame."""
        real_sprints = [s for f in self.config.real_files for s in self._read_json(f)]
        self.raw_sprints = {(s.get("repo", ""), s.get("sprint_id", "")): s for s in real_sprints}
        real_rows = [sprint_row(s, "real") for s in real_sprints]
        syn_rows = [sprint_row(s, "synthetic") for s in self._read_json(self.config.synthetic_file)]
        df = pd.DataFrame(real_rows + syn_rows)
        print(
            f"Real sprints      : {len(real_rows)}  (positive={sum(r['label'] for r in real_rows)})"
        )
        print(
            f"Synthetic sprints : {len(syn_rows)}  (positive={sum(r['label'] for r in syn_rows)})"
        )
        print(f"Total             : {len(df)}")
        return df

    # -- 2. split ------------------------------------------------------------ #

    def split(self, df: pd.DataFrame) -> Splits:
        """Real-only val & test (stratified); B2 trains on real, H3 on real + synthetic."""
        seed = self.config.seed
        real_df = df[df.source == "real"].reset_index(drop=True)
        syn_df = df[df.source == "synthetic"].reset_index(drop=True)

        real_train, real_holdout = train_test_split(
            real_df, test_size=0.40, random_state=seed, stratify=_stratify(real_df)
        )
        real_val, real_test = train_test_split(
            real_holdout, test_size=0.50, random_state=seed, stratify=_stratify(real_holdout)
        )
        splits = Splits(
            train_bl=real_train.copy(),
            train_h3=pd.concat([real_train, syn_df], ignore_index=True),
            val=real_val,
            test=real_test,
        )
        for name, frame in [
            ("train_bl (real-only)     ", splits.train_bl),
            ("train_h3 (real+synthetic)", splits.train_h3),
            ("val  (real-only)         ", splits.val),
            ("test (real-only, FROZEN) ", splits.test),
        ]:
            print(f"{name}: {len(frame):>3d}   pos rate = {frame.label.mean():.2f}")
        return splits

    # -- 3. B1 --------------------------------------------------------------- #

    def run_rule_baseline(self, splits: Splits) -> np.ndarray:
        y_pred = rule_predict(splits.test)
        print("B1 · Rule-based")
        print(_report(splits.test["label"].values, y_pred))
        return y_pred

    # -- 4. B2 & H3 ---------------------------------------------------------- #

    def tune_and_fit(self, X_tr, y_tr, X_val, y_val, name: str = "") -> XgbResult:
        """Grid-search XGBoost on F1, then refit with early stopping on the val set."""
        seed = self.config.seed
        cv = StratifiedKFold(n_splits=self.config.cv_splits, shuffle=True, random_state=seed)
        base = XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=-1, verbosity=0)
        grid = GridSearchCV(base, self.config.param_grid, cv=cv, scoring="f1", n_jobs=-1)
        grid.fit(X_tr, y_tr)
        best = {k: v for k, v in grid.best_params_.items() if k != "n_estimators"}
        final = XGBClassifier(
            **best,
            n_estimators=500,
            early_stopping_rounds=20,
            eval_metric="logloss",
            random_state=seed,
            verbosity=0,
        )
        final.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        cv_std = float(grid.cv_results_["std_test_score"][grid.best_index_])
        print(
            f"{name}: CV F1 = {grid.best_score_:.3f} ± {cv_std:.3f}"
            f"   best params = {grid.best_params_}   early-stop = {final.best_iteration}"
        )
        return XgbResult(final, float(grid.best_score_), cv_std)

    def run_xgb_baselines(self, splits: Splits) -> tuple[XgbResult, XgbResult]:
        X_val, y_val = _xy(splits.val)
        X_test, y_test = _xy(splits.test)
        bl = self.tune_and_fit(*_xy(splits.train_bl), X_val, y_val, "B2 · XGB-Baseline")
        h3 = self.tune_and_fit(*_xy(splits.train_h3), X_val, y_val, "H3 · XGB+synthetic")

        print("B2 · XGB-Baseline (real-only train) on real-only TEST:")
        print(_report(y_test, bl.model.predict(X_test)))
        print("\nH3 · XGB (real + synthetic) on real-only TEST:")
        print(_report(y_test, h3.model.predict(X_test)))
        return bl, h3

    # -- 5. B4 --------------------------------------------------------------- #

    def llm_enabled(self) -> bool:
        """False with ``--skip-llm`` (Ollama never contacted) or when the model is missing."""
        if self.config.skip_llm:
            return False
        if self._ollama_on is None:
            self._ollama_on = bool(self.llm_client.available())
        return self._ollama_on

    def llm_rows(self, splits: Splits) -> pd.DataFrame:
        return llm_subset(splits.test, self.config.limit, self.config.seed)

    def run_llm_baseline(self, splits: Splits) -> LlmStageResult | None:
        """Single-LLM zero-shot; skipped with ``--skip-llm`` or when Ollama is unavailable."""
        if self.config.skip_llm:
            print("Ollama available: skipped (--skip-llm)")
            print("Skipping B4 — --skip-llm was given.")
            return None

        llm_on = self.llm_enabled()
        print(f"Ollama available ({self.config.model}):", llm_on)
        if not llm_on:
            print(
                f"Skipping B4 — Ollama model {self.config.model!r} not available. "
                f"Start with `ollama serve && ollama pull {self.config.model}`."
            )
            return None

        rows = self.llm_rows(splits)
        print(f"B4 · sending {len(rows)}/{len(splits.test)} test sprints to {self.config.model}")
        t0 = time.time()
        records = []
        for i, (_, row) in enumerate(rows.iterrows()):
            records.append(
                {
                    "repo": row.get("repo", ""),
                    "sprint_id": row["sprint_id"],
                    "y_true": int(row["label"]),
                    "y_pred": self.llm_client.classify(build_llm_prompt(row)),
                }
            )
            if (i + 1) % 5 == 0:
                print(f"  ... {i + 1}/{len(rows)}")
        elapsed = time.time() - t0
        result = LlmStageResult(
            pd.DataFrame(records, columns=["repo", "sprint_id", "y_true", "y_pred"]), elapsed
        )
        result.predictions.to_csv(self.out / "b4_predictions.csv", index=False)
        valid = result.valid
        print(
            f"B4 · Single-LLM zero-shot — {elapsed:.1f}s "
            f"({elapsed / max(1, len(rows)):.1f}s/sprint)  valid={len(valid)}/{len(rows)}"
        )
        if len(valid):
            print(_report(valid["y_true"].values, valid["y_pred"].values))
        return result

    # -- 6. AG --------------------------------------------------------------- #

    def run_agentic(self, splits: Splits) -> LlmStageResult | None:
        """Agentic LangGraph orchestrator on the same subset as B4."""
        if not self.llm_enabled():
            print("Skipping AG — LLM stages disabled (--skip-llm or Ollama unavailable).")
            return None
        rows = self.llm_rows(splits)
        runs_dir = self.config.resolved_runs_dir
        print(
            f"AG · running the agentic pipeline on {len(rows)} sprints "
            f"(health cutoff={self.config.health_cutoff}, runs -> {runs_dir})"
        )
        t0 = time.time()
        predictions, artifacts = self.agentic_evaluator.evaluate(rows, self.raw_sprints, runs_dir)
        self.agentic_artifacts = artifacts
        result = LlmStageResult(predictions, time.time() - t0)
        predictions.to_csv(self.out / "agentic_predictions.csv", index=False)
        valid = result.valid
        print(f"AG · total wall time {result.elapsed_s:.1f}s  valid={len(valid)}/{len(rows)}")
        if len(valid):
            print(_report(valid["y_true"].values, valid["y_pred"].values))
        return result

    def load_agentic(self) -> pd.DataFrame:
        """Operational metrics of the agentic runs.

        After :meth:`run_agentic`, only the run-metrics files written by this
        invocation are read; otherwise every ``run_metrics_*.json`` in
        ``runs_dir`` (``<out>/runs`` unless configured). Empty is fine.
        """
        if self.agentic_artifacts is not None:
            paths: list[str] = list(self.agentic_artifacts)
        else:
            paths = glob_run_metrics(self.config.resolved_runs_dir)
        agentic = agentic_frame(read_run_metrics(paths))

        print(f"n runs: {len(agentic)}")
        if len(agentic):
            summary = pd.DataFrame(
                {
                    f"all (n={len(agentic)})": agentic.median(),
                    "last 10": agentic.tail(10).median(),
                }
            )
            print("\nMedian operational metrics:")
            print(summary.round(3).to_string())
        return agentic

    # -- 7-10. report -------------------------------------------------------- #

    def results_table(
        self,
        splits: Splits,
        y_pred_rule: np.ndarray,
        bl: XgbResult,
        h3: XgbResult,
        llm: LlmStageResult | None,
        ag: LlmStageResult | None,
    ) -> tuple[dict, pd.DataFrame]:
        """Consolidated metrics. B1/B2/H3 use the full real-only test set;
        B4 and AG use the valid answers on the (possibly ``--limit``-ed) LLM subset."""
        X_test, y_test = _xy(splits.test)
        results = {
            B1: metrics(y_test, y_pred_rule),
            B2: metrics(y_test, bl.model.predict(X_test), bl.model.predict_proba(X_test)[:, 1]),
            H3: metrics(y_test, h3.model.predict(X_test), h3.model.predict_proba(X_test)[:, 1]),
        }
        if llm is not None and len(llm.valid):
            results[B4] = metrics(llm.valid["y_true"].values, llm.valid["y_pred"].values)
        if ag is not None and len(ag.valid):
            results[AG] = metrics(ag.valid["y_true"].values, ag.valid["y_pred"].values)
        else:
            results[AG] = dict.fromkeys(
                ["F1 (at-risk)", "F1 (macro)", "Accuracy", "Precision", "Recall"], np.nan
            )

        results_df = pd.DataFrame(results).T.round(3)
        print("=" * 78)
        print(f"  FINAL RESULTS  (test set = real-only, n={len(y_test)})")
        for name, stage in ((B4, llm), (AG, ag)):
            if stage is not None:
                print(f"  {name}: n={len(stage.valid)} valid of {len(stage.predictions)} sent")
        print("=" * 78)
        print(results_df.to_string())
        print("=" * 78)
        results_df.to_csv(self.out / "results_table.csv")
        return results, results_df

    def plot_results(self, results_df: pd.DataFrame, n_test: int) -> None:
        fig, ax = plt.subplots(figsize=(11, 5))
        plot_df = results_df[["F1 (at-risk)", "F1 (macro)", "Accuracy"]].dropna(how="all")
        plot_df.plot.bar(ax=ax, width=0.75)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"Model comparison on real-only test set (n={n_test})")
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=8, padding=2)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(self.out / "results_barplot.png", dpi=120)
        plt.show()
        plt.close(fig)

    def plot_confusion_matrices(
        self, y_test: np.ndarray, panes: list[tuple[str, np.ndarray, np.ndarray]]
    ) -> None:
        fig, axes = plt.subplots(1, len(panes), figsize=(4 * len(panes), 3.5))
        if len(panes) == 1:
            axes = [axes]
        for ax, (name, yt, yp) in zip(axes, panes, strict=True):
            cm = confusion_matrix(yt, yp, labels=[0, 1])
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=TARGET_NAMES,
                yticklabels=TARGET_NAMES,
                ax=ax,
            )
            ax.set_title(f"{name}\nF1={f1_score(yt, yp, zero_division=0):.2f}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
        plt.tight_layout()
        plt.savefig(self.out / "confusion_matrices.png", dpi=120)
        plt.show()
        plt.close(fig)

    def feature_importance(self, h3: XgbResult) -> pd.Series:
        """Gain importance by feature name (ascending); unused features are 0."""
        imp = h3.model.get_booster().get_score(importance_type="gain")
        return pd.Series(imp, dtype=float).reindex(NUMERIC_FEATURES, fill_value=0.0).sort_values()

    def plot_feature_importance(self, h3: XgbResult) -> pd.Series:
        imp_s = self.feature_importance(h3)
        imp_s.rename("gain").to_csv(self.out / "feature_importance.csv", index_label="feature")
        fig, ax = plt.subplots(figsize=(8, 6))
        imp_s.plot.barh(ax=ax, color=sns.color_palette("viridis", len(imp_s)))
        ax.set_xlabel("Gain")
        ax.set_title("XGB-H3 · feature importance (gain)")
        plt.tight_layout()
        plt.savefig(self.out / "feature_importance.png", dpi=120)
        plt.show()
        plt.close(fig)

        print("Top 5 features (gain):")
        for f, v in imp_s.tail(5)[::-1].items():
            print(f"  {f:<28s} {v:.3f}")
        return imp_s

    def run_config(self, llm: LlmStageResult | None, ag: LlmStageResult | None) -> dict:
        """Reproducibility block for ``final_benchmark.json``."""
        return {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "seed": self.config.seed,
            "limit": self.config.limit,
            "skip_llm": self.config.skip_llm,
            "health_cutoff": self.config.health_cutoff,
            "git_sha": git_sha(self.config.root),
            "llm_stages_ran": {"B4": llm is not None, "AG": ag is not None},
        }

    def write_benchmark(
        self,
        splits: Splits,
        bl: XgbResult,
        h3: XgbResult,
        results: dict,
        agentic: pd.DataFrame,
        llm: LlmStageResult | None = None,
        ag: LlmStageResult | None = None,
        importance: pd.Series | None = None,
    ) -> dict:
        """Persist ``final_benchmark.json`` (for slides) and print the headline numbers."""
        benchmark = benchmark_payload(splits, bl, h3, results, agentic)
        benchmark["run_config"] = self.run_config(llm, ag)
        benchmark["llm_stages"] = {
            name: stage_summary(stage) for name, stage in ((B4, llm), (AG, ag))
        }
        if importance is not None:
            benchmark["feature_importance_gain"] = {
                k: float(v) for k, v in importance[::-1].items()
            }
        (self.out / "final_benchmark.json").write_text(json.dumps(benchmark, indent=2))
        print(f"Wrote {self.out / 'final_benchmark.json'}")
        print("\nHeadline numbers for the slide deck:")
        print(f"  XGB-Baseline  CV F1 = {bl.cv_mean:.3f} ± {bl.cv_std:.3f}")
        print(f"  XGB-H3        CV F1 = {h3.cv_mean:.3f} ± {h3.cv_std:.3f}")
        print(f"  XGB-Baseline  test F1 = {results[B2]['F1 (at-risk)']:.3f}")
        print(f"  XGB-H3        test F1 = {results[H3]['F1 (at-risk)']:.3f}")
        for name in (B4, AG):
            m = results.get(name)
            if m is not None and not pd.isna(m["F1 (at-risk)"]):
                print(
                    f"  {name}: F1={m['F1 (at-risk)']:.3f}  macroF1={m['F1 (macro)']:.3f}  "
                    f"acc={m['Accuracy']:.3f}"
                )
        if len(agentic):
            print(f"  Agentic runs this invocation       = {len(agentic)}")
            print(f"  Agentic median latency             = {agentic['latency'].median():.1f} s")
            print(f"  Agentic median fallback rate       = {agentic['fallback'].median():.2f}")
            print(f"  Agentic median citation quality    = {agentic['citation'].median():.2f}")
        else:
            print("  Agentic: no runs.")
        return benchmark

    def report(
        self,
        splits: Splits,
        y_pred_rule: np.ndarray,
        bl: XgbResult,
        h3: XgbResult,
        llm: LlmStageResult | None,
        agentic: pd.DataFrame,
        ag: LlmStageResult | None = None,
    ) -> dict:
        """Results table, plots and benchmark JSON."""
        X_test, y_test = _xy(splits.test)
        results, results_df = self.results_table(splits, y_pred_rule, bl, h3, llm, ag)
        self.plot_results(results_df, len(y_test))

        panes = [
            ("B1 · Rule", y_test, y_pred_rule),
            ("B2 · XGB-BL", y_test, bl.model.predict(X_test)),
            ("H3 · XGB+syn", y_test, h3.model.predict(X_test)),
        ]
        for name, stage in (("B4 · LLM", llm), ("AG · Agentic", ag)):
            if stage is not None and len(stage.valid):
                panes.append((name, stage.valid["y_true"].values, stage.valid["y_pred"].values))
        self.plot_confusion_matrices(y_test, panes)
        importance = self.plot_feature_importance(h3)
        return self.write_benchmark(splits, bl, h3, results, agentic, llm, ag, importance)

    # -- all stages ---------------------------------------------------------- #

    def run(self) -> dict:
        """Run every stage; returns the benchmark payload written to disk."""
        self.setup()
        splits = self.split(self.load())
        y_pred_rule = self.run_rule_baseline(splits)
        bl, h3 = self.run_xgb_baselines(splits)
        llm = self.run_llm_baseline(splits)
        ag = self.run_agentic(splits)
        agentic = self.load_agentic()
        return self.report(splits, y_pred_rule, bl, h3, llm, agentic, ag)


def stage_summary(stage: LlmStageResult | None) -> dict | None:
    """Pure: sent / valid counts and wall time of one LLM stage (None if skipped)."""
    if stage is None:
        return None
    return {
        "n_sent": int(len(stage.predictions)),
        "n_valid": int(len(stage.valid)),
        "elapsed_s": round(float(stage.elapsed_s), 2),
    }


def _median(frame: pd.DataFrame, col: str) -> float | None:
    if col not in frame or frame[col].dropna().empty:
        return None
    return float(frame[col].median())


def benchmark_payload(
    splits: Splits, bl: XgbResult, h3: XgbResult, results: dict, agentic: pd.DataFrame
) -> dict:
    """Pure: the core ``final_benchmark.json`` document."""
    return {
        "experiment": "Final ML project results",
        "n_real_train": int(len(splits.train_bl)),
        "n_real_val": int(len(splits.val)),
        "n_real_test": int(len(splits.test)),
        "n_h3_train": int(len(splits.train_h3)),
        "cv_bl": {"mean": bl.cv_mean, "std": bl.cv_std},
        "cv_h3": {"mean": h3.cv_mean, "std": h3.cv_std},
        "results": {
            k: {kk: (None if pd.isna(vv) else float(vv)) for kk, vv in v.items()}
            for k, v in results.items()
        },
        "agentic_n_runs": int(len(agentic)),
        "agentic_medians_all": {c: _median(agentic, c) for c in AGENTIC_COLUMNS},
        "agentic_medians_last10": {c: _median(agentic.tail(10), c) for c in AGENTIC_COLUMNS},
    }


# --------------------------------------------------------------------------- #
#  CLI                                                                        #
# --------------------------------------------------------------------------- #


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the final ML experiment.")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output directory for tables, plots and final_benchmark.json (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip the LLM stages B4 and AG (never contacts Ollama).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Ollama model for B4 and AG (default: $OLLAMA_MODEL or {FALLBACK_MODEL}).",
    )
    parser.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Max number of test sprints sent to the LLM stages (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for splits, XGBoost, the LLM subset and Ollama (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--health-cutoff",
        type=float,
        default=DEFAULT_HEALTH_CUTOFF,
        help="AG: health_score below this is at-risk (default: %(default)s).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Where AG writes run-metrics JSON (default: <out>/runs). With --skip-llm, "
        "existing run_metrics_*.json there are aggregated instead.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        out_dir=args.out,
        skip_llm=args.skip_llm,
        model=args.model or default_model(),
        limit=args.limit,
        seed=args.seed,
        health_cutoff=args.health_cutoff,
        runs_dir=args.runs_dir,
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_eval.final_experiment``."""
    args = build_parser().parse_args(argv)
    ExperimentRunner(config_from_args(args)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
