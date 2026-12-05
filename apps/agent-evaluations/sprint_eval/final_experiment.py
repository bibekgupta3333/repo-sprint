"""Final ML Project — Experiment Runner.

Reproduces the results table used in ``docs/PRESENTATION_SLIDES.md``.

* **Task:** binary classification of ``is_at_risk`` per 14-day sprint.
* **Data:** real sprints from 3 ingested repos + 200 persona-calibrated synthetic sprints.
* **Models:** rule-based oracle · XGBoost (real-only) · XGBoost (real+synth, "H3") ·
  zero-shot LLM (optional) · agentic + RAG (aggregated from logged runs).

Outputs go to ``artifacts/final_experiment/`` by default (``--out`` to override)::

    python -m sprint_eval.final_experiment [--out DIR] [--skip-llm]
"""

from __future__ import annotations

import argparse
import glob
import json
import re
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
RUNS_GLOB = "artifacts/runs/run_metrics_*.json"

PARAM_GRID = {
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.1, 0.2],
    "n_estimators": [100, 200],
    "subsample": [0.8, 1.0],
}

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
OLLAMA_MODEL = "llama3"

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
AG = "AG · Agentic + RAG (median per-run)"


# --------------------------------------------------------------------------- #
#  Pure helpers                                                               #
# --------------------------------------------------------------------------- #


def sprint_row(sp: dict, source: str) -> dict:
    """Flatten one sprint into a DataFrame row (all METRIC_COLUMNS + label/id/source)."""
    m = sp.get("metrics", {})
    row = {k: float(m.get(k, 0) or 0) for k in METRIC_COLUMNS}
    row["label"] = int(bool(sp["risk_label"]["is_at_risk"]))
    row["sprint_id"] = sp.get("sprint_id", "")
    row["source"] = source
    return row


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


def parse_llm_label(text: str) -> int:
    """Map an LLM reply to 1 (AT-RISK), 0 (HEALTHY) or -1 (unparseable)."""
    t = text.strip().upper()
    if re.search(r"AT[_\s-]?RISK", t):
        return 1
    if "HEALTHY" in t:
        return 0
    return -1


def agentic_frame(runs: list[dict]) -> pd.DataFrame:
    """Per-run operational metrics from ``artifacts/runs/run_metrics_*.json`` payloads."""
    return pd.DataFrame(
        [
            {
                "f1": r["f1_score"] if r["f1_score"] <= 1 else r["f1_score"] / 100,
                "latency": r["latency_seconds"],
                "parse": r["parse_success_rate"],
                "fallback": r["fallback_rate"],
                "citation": r["citation_quality"]["score"],
                "risks": r["counts"]["risks"],
            }
            for r in runs
        ]
    )


def _stratify(frame: pd.DataFrame):
    return frame["label"] if frame["label"].nunique() > 1 else None


def _xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return frame[NUMERIC_FEATURES].values, frame["label"].values


def _report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, target_names=TARGET_NAMES, zero_division=0)


# --------------------------------------------------------------------------- #
#  Collaborators                                                              #
# --------------------------------------------------------------------------- #


class OllamaZeroShotClient:
    """Minimal Ollama ``/api/generate`` client for the B4 zero-shot baseline."""

    def __init__(self, url: str = OLLAMA_URL, model: str = OLLAMA_MODEL, http=requests) -> None:
        self.url = url
        self.model = model
        self._http = http

    def available(self) -> bool:
        try:
            r = self._http.get(OLLAMA_TAGS_URL, timeout=2)
            if r.status_code == 200:
                names = [m["name"] for m in r.json().get("models", [])]
                return any(self.model in n for n in names)
        except Exception:
            return False
        return False

    def classify(self, prompt: str) -> int:
        try:
            r = self._http.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=60,
            )
            return parse_llm_label(r.json().get("response", ""))
        except Exception:
            return -1


@dataclass(frozen=True)
class ExperimentConfig:
    """Where to read inputs, where to write outputs, and which stages to run."""

    out_dir: Path = DEFAULT_OUT
    skip_llm: bool = False
    root: Path = ROOT
    real_files: tuple[str, ...] = REAL_FILES
    synthetic_file: str = SYNTHETIC_FILE
    runs_glob: str = RUNS_GLOB
    param_grid: dict[str, list] = field(default_factory=lambda: dict(PARAM_GRID))
    cv_splits: int = 5


@dataclass
class Splits:
    """Real-only val/test plus the two training sets."""

    train_bl: pd.DataFrame
    train_h3: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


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
    :meth:`load_agentic` (AG) -> :meth:`report`.
    """

    def __init__(
        self, config: ExperimentConfig, llm_client: OllamaZeroShotClient | None = None
    ) -> None:
        self.config = config
        self.out = config.out_dir
        self.llm_client = llm_client or OllamaZeroShotClient()

    # -- 0. setup ------------------------------------------------------------ #

    def setup(self) -> None:
        warnings.filterwarnings("ignore")
        sns.set_theme(style="whitegrid", palette="muted", font_scale=1.0)
        np.random.seed(42)
        self.out.mkdir(parents=True, exist_ok=True)
        print("Project root:", self.config.root)
        print("Artifacts   :", self.out)

    # -- 1. load ------------------------------------------------------------- #

    def _read_json(self, rel: str) -> Any:
        with open(self.config.root / rel) as f:
            return json.load(f)

    def load(self) -> pd.DataFrame:
        """Load real + synthetic sprints into a unified DataFrame."""
        real_rows = [
            sprint_row(s, "real") for f in self.config.real_files for s in self._read_json(f)
        ]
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
        real_df = df[df.source == "real"].reset_index(drop=True)
        syn_df = df[df.source == "synthetic"].reset_index(drop=True)

        real_train, real_holdout = train_test_split(
            real_df, test_size=0.40, random_state=42, stratify=_stratify(real_df)
        )
        real_val, real_test = train_test_split(
            real_holdout, test_size=0.50, random_state=42, stratify=_stratify(real_holdout)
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
        cv = StratifiedKFold(n_splits=self.config.cv_splits, shuffle=True, random_state=42)
        base = XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0)
        grid = GridSearchCV(base, self.config.param_grid, cv=cv, scoring="f1", n_jobs=-1)
        grid.fit(X_tr, y_tr)
        best = {k: v for k, v in grid.best_params_.items() if k != "n_estimators"}
        final = XGBClassifier(
            **best,
            n_estimators=500,
            early_stopping_rounds=20,
            eval_metric="logloss",
            random_state=42,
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

    def run_llm_baseline(self, splits: Splits) -> np.ndarray | None:
        """Single-LLM zero-shot; skipped with ``--skip-llm`` or when Ollama is unavailable."""
        if self.config.skip_llm:
            print("Ollama available: skipped (--skip-llm)")
            print("Skipping B4 — --skip-llm was given.")
            return None

        llm_on = self.llm_client.available()
        print("Ollama available:", llm_on)
        if not llm_on:
            print(
                "Skipping B4 — Ollama not available. Start with `ollama serve && ollama pull llama3`."
            )
            return None

        test = splits.test
        y_test = test["label"].values
        t0 = time.time()
        preds = []
        for i, (_, row) in enumerate(test.iterrows()):
            preds.append(self.llm_client.classify(build_llm_prompt(row)))
            if (i + 1) % 5 == 0:
                print(f"  ... {i + 1}/{len(test)}")
        y_pred = np.array(preds)
        elapsed = time.time() - t0
        valid = y_pred >= 0
        print(
            f"B4 · Single-LLM zero-shot — {elapsed:.1f}s "
            f"({elapsed / len(test):.1f}s/sprint)  valid={valid.sum()}/{len(preds)}"
        )
        if valid.sum() > 0:
            print(_report(y_test[valid], y_pred[valid]))
        return y_pred

    # -- 6. AG --------------------------------------------------------------- #

    def load_agentic(self) -> pd.DataFrame:
        """Aggregate logged production runs (``artifacts/runs/``)."""
        run_files = sorted(glob.glob(str(self.config.root / self.config.runs_glob)))
        runs = []
        for p in run_files:
            with open(p) as f:
                runs.append(json.load(f))
        agentic = agentic_frame(runs)

        print(f"n runs: {len(agentic)}")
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
        y_pred_llm: np.ndarray | None,
        agentic: pd.DataFrame,
    ) -> tuple[dict, pd.DataFrame]:
        """Consolidated metrics for every model on the real-only test set."""
        X_test, y_test = _xy(splits.test)
        results = {
            B1: metrics(y_test, y_pred_rule),
            B2: metrics(y_test, bl.model.predict(X_test), bl.model.predict_proba(X_test)[:, 1]),
            H3: metrics(y_test, h3.model.predict(X_test), h3.model.predict_proba(X_test)[:, 1]),
        }
        if _llm_has_valid(y_pred_llm):
            v = y_pred_llm >= 0
            results[B4] = metrics(y_test[v], y_pred_llm[v])

        # Agentic: per-run F1 is single-sprint; report median as its best summary
        results[AG] = {
            "F1 (at-risk)": float(agentic["f1"].median()),
            "F1 (macro)": np.nan,
            "Accuracy": np.nan,
            "Precision": np.nan,
            "Recall": np.nan,
        }

        results_df = pd.DataFrame(results).T.round(3)
        print("=" * 78)
        print(f"  FINAL RESULTS  (test set = real-only, n={len(y_test)})")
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

    def plot_confusion_matrices(
        self, y_test: np.ndarray, panes: list[tuple[str, np.ndarray, np.ndarray]]
    ) -> None:
        fig, axes = plt.subplots(1, len(panes), figsize=(4 * len(panes), 3.5))
        if len(panes) == 1:
            axes = [axes]
        for ax, (name, yt, yp) in zip(axes, panes, strict=True):
            cm = confusion_matrix(yt, yp)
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

    def plot_feature_importance(self, h3: XgbResult) -> None:
        imp = h3.model.get_booster().get_score(importance_type="gain")
        imp_s = pd.Series(imp).reindex(NUMERIC_FEATURES, fill_value=0).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        imp_s.plot.barh(ax=ax, color=sns.color_palette("viridis", len(imp_s)))
        ax.set_xlabel("Gain")
        ax.set_title("XGB-H3 · feature importance (gain)")
        plt.tight_layout()
        plt.savefig(self.out / "feature_importance.png", dpi=120)
        plt.show()

        print("Top 5 features (gain):")
        for f, v in imp_s.tail(5)[::-1].items():
            print(f"  {f:<28s} {v:.3f}")

    def write_benchmark(
        self,
        splits: Splits,
        bl: XgbResult,
        h3: XgbResult,
        results: dict,
        agentic: pd.DataFrame,
    ) -> dict:
        """Persist ``final_benchmark.json`` (for slides) and print the headline numbers."""
        benchmark = benchmark_payload(splits, bl, h3, results, agentic)
        (self.out / "final_benchmark.json").write_text(json.dumps(benchmark, indent=2))
        print(f"Wrote {self.out / 'final_benchmark.json'}")
        print("\nHeadline numbers for the slide deck:")
        print(f"  XGB-Baseline  CV F1 = {bl.cv_mean:.3f} ± {bl.cv_std:.3f}")
        print(f"  XGB-H3        CV F1 = {h3.cv_mean:.3f} ± {h3.cv_std:.3f}")
        print(f"  XGB-Baseline  test F1 = {results[B2]['F1 (at-risk)']:.3f}")
        print(f"  XGB-H3        test F1 = {results[H3]['F1 (at-risk)']:.3f}")
        if B4 in results:
            llm_m = results[B4]
            print(
                f"  LLM zero-shot test F1={llm_m['F1 (at-risk)']:.3f}  macroF1={llm_m['F1 (macro)']:.3f}  acc={llm_m['Accuracy']:.3f}"
            )
        print(f"  Agentic median per-run F1 (all)    = {agentic['f1'].median():.2f}")
        print(f"  Agentic median per-run F1 (last 10)= {agentic.tail(10)['f1'].median():.2f}")
        print(f"  Agentic median latency             = {agentic['latency'].median():.1f} s")
        print(
            f"  Agentic median citation quality (all / last 10) = "
            f"{agentic['citation'].median():.2f} / {agentic.tail(10)['citation'].median():.2f}"
        )
        return benchmark

    def report(
        self,
        splits: Splits,
        y_pred_rule: np.ndarray,
        bl: XgbResult,
        h3: XgbResult,
        y_pred_llm: np.ndarray | None,
        agentic: pd.DataFrame,
    ) -> dict:
        """Results table, plots and benchmark JSON."""
        X_test, y_test = _xy(splits.test)
        results, results_df = self.results_table(splits, y_pred_rule, bl, h3, y_pred_llm, agentic)
        self.plot_results(results_df, len(y_test))

        panes = [
            ("B1 · Rule", y_test, y_pred_rule),
            ("B2 · XGB-BL", y_test, bl.model.predict(X_test)),
            ("H3 · XGB+syn", y_test, h3.model.predict(X_test)),
        ]
        if _llm_has_valid(y_pred_llm):
            v = y_pred_llm >= 0
            panes.append(("B4 · LLM", y_test[v], y_pred_llm[v]))
        self.plot_confusion_matrices(y_test, panes)
        self.plot_feature_importance(h3)
        return self.write_benchmark(splits, bl, h3, results, agentic)

    # -- all stages ---------------------------------------------------------- #

    def run(self) -> dict:
        """Run every stage; returns the benchmark payload written to disk."""
        self.setup()
        splits = self.split(self.load())
        y_pred_rule = self.run_rule_baseline(splits)
        bl, h3 = self.run_xgb_baselines(splits)
        y_pred_llm = self.run_llm_baseline(splits)
        agentic = self.load_agentic()
        return self.report(splits, y_pred_rule, bl, h3, y_pred_llm, agentic)


def _llm_has_valid(y_pred_llm: np.ndarray | None) -> bool:
    return y_pred_llm is not None and (y_pred_llm >= 0).sum() > 0


def benchmark_payload(
    splits: Splits, bl: XgbResult, h3: XgbResult, results: dict, agentic: pd.DataFrame
) -> dict:
    """Pure: the ``final_benchmark.json`` document."""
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
        "agentic_medians_all": {c: float(agentic[c].median()) for c in agentic.columns},
        "agentic_medians_last10": {c: float(agentic.tail(10)[c].median()) for c in agentic.columns},
    }


# --------------------------------------------------------------------------- #
#  CLI                                                                        #
# --------------------------------------------------------------------------- #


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
        help="Skip the B4 zero-shot LLM baseline (never contacts Ollama).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_eval.final_experiment``."""
    args = build_parser().parse_args(argv)
    ExperimentRunner(ExperimentConfig(out_dir=args.out, skip_llm=args.skip_llm)).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
