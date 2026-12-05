"""
Synthetic sprint generator for zero-history startups (M3).

Generates 5K+ realistic sprints calibrated from real golang/go data.
Supports two persona sets:
  - **Large OSS** (golang/go scale): calibrated from 475 real sprints
  - **Small Startup** (target use case): 3-10 devs, 2-3 repos

Produces 25 metrics per sprint (full schema match with
``SprintPreprocessor`` output) plus risk labels from ``RiskLabeler``.

Usage:
    python -m sprint_common.data.synthetic_generator
    python -m sprint_common.data.synthetic_generator --count 10000 --personas startup
    python -m sprint_common.data.synthetic_generator --calibrate data/golang_go_sprints.json

All sampling uses the module-level ``random`` generator seeded in
``SyntheticSprintGenerator.__init__``; the order of random draws is part of
the seeded output and must not change.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass

from sprint_common.data.features import RiskLabeler
from sprint_common.paths import DATA_DIR, PROJECT_ROOT

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Persona definition                                                 #
# ------------------------------------------------------------------ #


@dataclass(frozen=True)
class SprintPersona:
    """Template defining a realistic development pattern.

    Each range is (min, max) used with ``random.randint`` or
    ``random.uniform`` to produce per-sprint variation.
    """

    name: str
    commit_range: tuple = (1, 50)
    pr_range: tuple = (0, 30)
    issue_range: tuple = (0, 5)
    authors_range: tuple = (1, 5)
    additions_range: tuple = (100, 5000)
    deletion_ratio: tuple = (0.25, 0.45)  # deletions as fraction of additions
    files_per_1k_changes: tuple = (20, 60)  # files changed per 1000 LOC
    weight: float = 1.0


# ------------------------------------------------------------------ #
#  Persona sets                                                       #
# ------------------------------------------------------------------ #

# Calibrated from 475 golang/go real sprints (2-week windows)
LARGE_OSS_PERSONAS = [
    SprintPersona(
        "active_sprint",
        commit_range=(100, 250),
        pr_range=(80, 200),
        issue_range=(30, 80),
        authors_range=(25, 55),
        additions_range=(8000, 25000),
        deletion_ratio=(0.30, 0.50),
        files_per_1k_changes=(25, 45),
        weight=3.0,
    ),
    SprintPersona(
        "release_sprint",
        commit_range=(200, 420),
        pr_range=(150, 320),
        issue_range=(50, 155),
        authors_range=(40, 77),
        additions_range=(20000, 80000),
        deletion_ratio=(0.25, 0.45),
        files_per_1k_changes=(20, 40),
        weight=1.0,
    ),
    SprintPersona(
        "quiet_sprint",
        commit_range=(1, 50),
        pr_range=(0, 30),
        issue_range=(0, 10),
        authors_range=(1, 15),
        additions_range=(100, 3000),
        deletion_ratio=(0.20, 0.60),
        files_per_1k_changes=(30, 70),
        weight=1.0,
    ),
    SprintPersona(
        "blocked_sprint",
        commit_range=(30, 100),
        pr_range=(20, 80),
        issue_range=(60, 155),
        authors_range=(15, 40),
        additions_range=(3000, 15000),
        deletion_ratio=(0.30, 0.50),
        files_per_1k_changes=(25, 50),
        weight=1.0,
    ),
    SprintPersona(
        "refactor_sprint",
        commit_range=(50, 150),
        pr_range=(30, 80),
        issue_range=(5, 20),
        authors_range=(10, 30),
        additions_range=(10000, 50000),
        deletion_ratio=(0.50, 0.80),
        files_per_1k_changes=(15, 35),
        weight=1.0,
    ),
]

# Target use case: small startups (3-10 devs, 2-3 repos)
STARTUP_PERSONAS = [
    SprintPersona(
        "commit_first",
        commit_range=(5, 30),
        pr_range=(0, 10),
        issue_range=(0, 2),
        authors_range=(1, 2),
        additions_range=(50, 2000),
        deletion_ratio=(0.15, 0.40),
        files_per_1k_changes=(30, 80),
        weight=3.0,
    ),
    SprintPersona(
        "healthy_flow",
        commit_range=(10, 40),
        pr_range=(5, 20),
        issue_range=(3, 15),
        authors_range=(2, 4),
        additions_range=(500, 5000),
        deletion_ratio=(0.25, 0.45),
        files_per_1k_changes=(25, 60),
        weight=2.0,
    ),
    SprintPersona(
        "blocked_issues",
        commit_range=(5, 20),
        pr_range=(2, 10),
        issue_range=(10, 50),
        authors_range=(1, 3),
        additions_range=(200, 3000),
        deletion_ratio=(0.20, 0.50),
        files_per_1k_changes=(30, 70),
        weight=1.0,
    ),
    SprintPersona(
        "pr_bottleneck",
        commit_range=(15, 50),
        pr_range=(20, 60),
        issue_range=(0, 3),
        authors_range=(3, 6),
        additions_range=(1000, 8000),
        deletion_ratio=(0.25, 0.45),
        files_per_1k_changes=(20, 50),
        weight=1.0,
    ),
    SprintPersona(
        "quiet_sprint",
        commit_range=(0, 10),
        pr_range=(0, 3),
        issue_range=(0, 1),
        authors_range=(0, 2),
        additions_range=(0, 500),
        deletion_ratio=(0.10, 0.60),
        files_per_1k_changes=(30, 100),
        weight=1.0,
    ),
]

PERSONA_SETS = {
    "large_oss": LARGE_OSS_PERSONAS,
    "startup": STARTUP_PERSONAS,
    "all": LARGE_OSS_PERSONAS + STARTUP_PERSONAS,
}


# ------------------------------------------------------------------ #
#  Distribution helpers for calibration                                #
# ------------------------------------------------------------------ #


def _beta_params_from_data(vals: list) -> tuple[float, float]:
    """Estimate beta distribution alpha, beta from sample moments.

    Clamps inputs to (0.01, 0.99) to avoid degenerate cases.
    Returns (alpha, beta) tuple for ``random.betavariate``.
    """
    clamped = [max(0.01, min(0.99, v)) for v in vals if v > 0]
    if len(clamped) < 3:
        return (2.0, 2.0)
    mean = sum(clamped) / len(clamped)
    var = sum((v - mean) ** 2 for v in clamped) / len(clamped)
    var = max(var, 1e-6)
    common = mean * (1 - mean) / var - 1
    common = max(common, 0.5)
    alpha = max(0.5, mean * common)
    beta = max(0.5, (1 - mean) * common)
    return (alpha, beta)


def _lognormal_params(
    vals: list,
    robust: bool = False,
) -> tuple[float, float]:
    """Compute mu, sigma for lognormal from positive values.

    Args:
        vals: Positive numeric values.
        robust: If True, estimate sigma from IQR
            (resistant to outliers).
    """
    positive = [v for v in vals if v > 0]
    if len(positive) < 3:
        return (0.0, 1.0)
    logs = [math.log(v) for v in positive]
    mu = sum(logs) / len(logs)
    if robust and len(positive) >= 10:
        positive_sorted = sorted(positive)
        n = len(positive_sorted)
        p25 = positive_sorted[int(n * 0.25)]
        p75 = positive_sorted[int(n * 0.75)]
        if p75 > p25 > 0:
            sigma = math.log(p75 / p25) / (2 * 0.6745)
            sigma = max(sigma, 0.1)
            mu = math.log(positive_sorted[n // 2])
            return (mu, sigma)
    var = sum((log_v - mu) ** 2 for log_v in logs) / len(logs)
    sigma = max(math.sqrt(var), 0.1)
    return (mu, sigma)


def _build_distribution_profile(
    *,
    merge_rates: list,
    res_rates: list,
    stalled_vals: list,
    unreviewed_vals: list,
    issues_vals: list,
    adds_vals: list,
    files_vals: list,
    avg_pr_vals: list,
    dels: list,
    all_sprints: list | None = None,
) -> dict:
    """Build calibrated distribution profiles from real data.

    For rate metrics: beta distribution + spike at boundary.
    For derived metrics: ``"use_open_issues"`` flag.
    For ratio-based metrics: lognormal on the ratio itself.
    For zero-inflated counts: zero fraction + lognormal.
    For right-skewed counts: lognormal.
    """

    def _zero_frac(vals):
        if not vals:
            return 0.5
        return sum(1 for v in vals if v == 0) / len(vals)

    profile: dict = {}

    # --- Rate metrics → beta + spike ---
    if merge_rates:
        a, b = _beta_params_from_data(merge_rates)
        profile["pr_merge_rate"] = {
            "type": "beta",
            "alpha": a,
            "beta": b,
            "clip_min": max(0.0, min(merge_rates) - 0.05),
        }

    if res_rates:
        at_one_frac = sum(1 for v in res_rates if v >= 0.999) / len(res_rates)
        sub_one = [v for v in res_rates if v < 0.999]
        if sub_one:
            a, b = _beta_params_from_data(sub_one)
        else:
            a, b = (5.0, 1.0)
        profile["issue_resolution_rate"] = {
            "type": "beta_spike",
            "alpha": a,
            "beta": b,
            "spike_val": 1.0,
            "spike_frac": at_one_frac,
            "clip_min": max(0.0, min(res_rates) - 0.02),
        }

    # --- Derived: stalled = open_issues ---
    profile["stalled_issues"] = {"type": "use_open_issues"}

    # --- Zero-inflated: unreviewed_prs ---
    if unreviewed_vals:
        zf = _zero_frac(unreviewed_vals)
        nonzero = [v for v in unreviewed_vals if v > 0]
        mu, sigma = _lognormal_params(nonzero if nonzero else [1])
        profile["unreviewed_prs"] = {
            "type": "zero_inflated",
            "zero_frac": zf,
            "mu": mu,
            "sigma": sigma,
            "max_val": max(unreviewed_vals),
        }

    # --- Calibrated counts: issues/additions/deletions ---
    if issues_vals:
        positive_issues = [v for v in issues_vals if v > 0]
        if positive_issues:
            mu, sigma = _lognormal_params(positive_issues, robust=True)
            profile["total_issues"] = {
                "type": "lognormal",
                "mu": mu,
                "sigma": sigma,
                "max_val": max(issues_vals),
            }

    if adds_vals:
        positive_adds = [v for v in adds_vals if v > 0]
        if positive_adds:
            mu, sigma = _lognormal_params(positive_adds, robust=True)
            profile["total_additions"] = {
                "type": "lognormal",
                "mu": mu,
                "sigma": sigma,
                "max_val": max(adds_vals),
            }

    if dels:
        positive_dels = [v for v in dels if v > 0]
        if positive_dels:
            mu, sigma = _lognormal_params(positive_dels, robust=True)
            profile["total_deletions"] = {
                "type": "lognormal",
                "mu": mu,
                "sigma": sigma,
                "max_val": max(dels),
            }

    # --- Ratio-based: total_deletions = additions * ratio ---
    if all_sprints:
        del_ratios = []
        files_per_k = []
        for s in all_sprints:
            m = s["metrics"]
            adds = m.get("total_additions", 0)
            d = m.get("total_deletions", 0)
            fc = m.get("files_changed", 0)
            cc = m.get("total_code_changes", 0)
            if adds > 0:
                del_ratios.append(d / adds)
            if cc > 0 and fc > 0:
                files_per_k.append(fc / (cc / 1000))

        if del_ratios:
            mu, sigma = _lognormal_params([max(0.01, r) for r in del_ratios])
            profile["deletion_ratio"] = {
                "type": "lognormal_ratio",
                "mu": mu,
                "sigma": sigma,
                "max_val": max(del_ratios),
            }

        if files_vals:
            positive_fc = [v for v in files_vals if v > 0]
            if positive_fc:
                mu, sigma = _lognormal_params(positive_fc, robust=True)
                profile["files_changed"] = {
                    "type": "lognormal",
                    "mu": mu,
                    "sigma": sigma,
                    "max_val": max(files_vals),
                }

    # --- Right-skewed: avg_pr_size ---
    if avg_pr_vals:
        positive = [v for v in avg_pr_vals if v > 0]
        mu, sigma = _lognormal_params(positive if positive else [1])
        profile["avg_pr_size"] = {
            "type": "lognormal",
            "mu": mu,
            "sigma": sigma,
            "max_val": max(avg_pr_vals),
        }

    return profile


def _sample_metric(profile: dict) -> float:
    """Draw a single sample from a calibrated distribution profile.

    Supports: beta, beta_spike, zero_inflated, lognormal,
    lognormal_ratio.
    """
    dist_type = profile["type"]

    if dist_type == "beta":
        val = random.betavariate(profile["alpha"], profile["beta"])
        clip_min = profile.get("clip_min", 0.0)
        return max(clip_min, val)

    if dist_type == "beta_spike":
        if random.random() < profile.get("spike_frac", 0):
            return profile.get("spike_val", 1.0)
        val = random.betavariate(profile["alpha"], profile["beta"])
        clip_min = profile.get("clip_min", 0.0)
        return max(clip_min, min(val, 0.999))

    if dist_type == "zero_inflated":
        if random.random() < profile["zero_frac"]:
            return 0.0
        raw = math.exp(random.gauss(profile["mu"], profile["sigma"]))
        return min(round(raw), profile.get("max_val", 100))

    if dist_type == "lognormal":
        raw = math.exp(random.gauss(profile["mu"], profile["sigma"]))
        return min(round(raw), profile.get("max_val", 10000))

    if dist_type == "lognormal_ratio":
        raw = math.exp(random.gauss(profile["mu"], profile["sigma"]))
        return min(raw, profile.get("max_val", 10.0))

    return 0.0


# ------------------------------------------------------------------ #
#  Auto-calibration from real data                                     #
# ------------------------------------------------------------------ #


def _pct(vals: list, p: float) -> float:
    """Percentile helper."""
    if not vals:
        return 0
    idx = int(len(vals) * p)
    idx = min(idx, len(vals) - 1)
    return vals[idx]


def _sorted_metric(sprints: list, key: str) -> list:
    """Sorted numeric values of ``metrics[key]`` (missing counts as 0)."""
    return sorted(
        s["metrics"].get(key, 0)
        for s in sprints
        if isinstance(s["metrics"].get(key, 0), (int, float))
    )


def _deletion_ratios(sprints: list) -> list[float]:
    """Sorted deletions/additions ratios for sprints with additions."""
    ratios = []
    for s in sprints:
        m = s["metrics"]
        adds = m.get("total_additions", 0)
        if adds > 0:
            ratios.append(m.get("total_deletions", 0) / adds)
    ratios.sort()
    return ratios


def _percentile_range(vals: list, lo_p: float, hi_p: float) -> tuple[int, int]:
    """Integer (lo, hi) range from a percentile band, with hi > lo."""
    lo = max(0, int(_pct(vals, lo_p)))
    hi = max(lo + 1, int(_pct(vals, hi_p)))
    return (lo, hi)


def _real_sprint_files(data_dir: str) -> list[str]:
    """Every non-synthetic ``*_sprints.json`` under ``PROJECT_ROOT / data_dir``."""
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, data_dir, "*_sprints.json")))
    return [f for f in files if "synthetic" not in os.path.basename(f)]


def _load_sprint_files(files: list[str]) -> list:
    sprints: list = []
    for fpath in files:
        with open(fpath, encoding="utf-8") as f:
            sprints.extend(json.load(f))
    return sprints


def _calibrated_rates_profile(all_sprints: list) -> dict:
    """Distribution profile plus empirical pools for hard-to-fit metrics."""
    issues = _sorted_metric(all_sprints, "total_issues")
    adds = _sorted_metric(all_sprints, "total_additions")
    dels = _sorted_metric(all_sprints, "total_deletions")
    res_rates = _sorted_metric(all_sprints, "issue_resolution_rate")
    merge_rates = _sorted_metric(all_sprints, "pr_merge_rate")
    stalled_vals = _sorted_metric(all_sprints, "stalled_issues")
    unreviewed_vals = _sorted_metric(all_sprints, "unreviewed_prs")
    files_vals = _sorted_metric(all_sprints, "files_changed")
    avg_pr_vals = _sorted_metric(all_sprints, "avg_pr_size")

    profile = _build_distribution_profile(
        merge_rates=merge_rates,
        res_rates=res_rates,
        stalled_vals=stalled_vals,
        unreviewed_vals=unreviewed_vals,
        issues_vals=issues,
        adds_vals=adds,
        files_vals=files_vals,
        avg_pr_vals=avg_pr_vals,
        dels=dels,
        all_sprints=all_sprints,
    )
    # Empirical pools for hard-to-fit metrics (multi-repo mixtures).
    profile["empirical"] = {
        "total_issues": issues,
        "unique_authors": _sorted_metric(all_sprints, "unique_authors"),
        "issue_resolution_rate": res_rates,
        "pr_merge_rate": merge_rates,
        "stalled_issues": stalled_vals,
        "total_additions": adds,
        "total_deletions": dels,
        "files_changed": files_vals,
        "total_code_changes": _sorted_metric(all_sprints, "total_code_changes"),
        "avg_pr_size": avg_pr_vals,
        "code_concentration": _sorted_metric(all_sprints, "code_concentration"),
    }
    return profile


def _calibrated_personas(all_sprints: list) -> list[SprintPersona]:
    """Five personas whose ranges follow the real percentile bands."""
    commits = _sorted_metric(all_sprints, "total_commits")
    prs = _sorted_metric(all_sprints, "total_prs")
    issues = _sorted_metric(all_sprints, "total_issues")
    authors = _sorted_metric(all_sprints, "unique_authors")
    adds = _sorted_metric(all_sprints, "total_additions")

    del_ratios = _deletion_ratios(all_sprints)
    dr_lo = max(0.05, _pct(del_ratios, 0.1))
    dr_hi = min(1.5, _pct(del_ratios, 0.9))

    def persona(name, bands, deletion_ratio, files_per_1k, weight):
        commit_b, pr_b, issue_b, author_b, add_b = bands
        return SprintPersona(
            name,
            commit_range=_percentile_range(commits, *commit_b),
            pr_range=_percentile_range(prs, *pr_b),
            issue_range=_percentile_range(issues, *issue_b),
            authors_range=_percentile_range(authors, *author_b),
            additions_range=_percentile_range(adds, *add_b),
            deletion_ratio=deletion_ratio,
            files_per_1k_changes=files_per_1k,
            weight=weight,
        )

    typical = (dr_lo, dr_hi)
    return [
        persona(
            "active_sprint",
            ((0.25, 0.75), (0.25, 0.75), (0.25, 0.75), (0.25, 0.75), (0.25, 0.75)),
            typical,
            (20, 60),
            3.0,
        ),
        persona(
            "quiet_sprint",
            ((0.0, 0.25), (0.0, 0.25), (0.0, 0.30), (0.0, 0.25), (0.0, 0.30)),
            typical,
            (30, 80),
            1.5,
        ),
        persona(
            "high_load_sprint",
            ((0.75, 1.0), (0.75, 1.0), (0.70, 1.0), (0.75, 1.0), (0.75, 1.0)),
            typical,
            (15, 45),
            1.5,
        ),
        persona(
            "refactor_sprint",
            ((0.25, 0.75), (0.10, 0.50), (0.15, 0.50), (0.10, 0.50), (0.50, 0.90)),
            (min(dr_hi, 0.50), min(dr_hi * 1.5, 1.2)),
            (15, 40),
            1.0,
        ),
        persona(
            "healthy_sprint",
            ((0.30, 0.70), (0.30, 0.70), (0.20, 0.65), (0.30, 0.70), (0.15, 0.55)),
            typical,
            (20, 55),
            2.0,
        ),
    ]


def auto_calibrate_personas(
    data_dir: str = "data",
) -> tuple[list[SprintPersona], dict]:
    """Build personas from real sprint distributions.

    Reads every ``*_sprints.json`` (excluding synthetic)
    in ``data_dir`` (relative to the project root, or absolute) and
    creates 5 personas whose ranges match the actual percentile bands:

    - **active**: p25–p75 (typical sprints)
    - **quiet**: p0–p25 (low-activity)
    - **risky**: p75–p100 (high-load)
    - **refactor**: high deletions/additions ratio
    - **healthy**: high resolution + merge rates

    Returns ``(personas, rates_profile)``. Without enough real data it falls
    back to the ``'all'`` persona set and an empty profile.
    """
    files = _real_sprint_files(data_dir)
    if not files:
        logger.info("  No real sprint files found — falling back to 'all' personas")
        return PERSONA_SETS["all"], {}

    all_sprints = _load_sprint_files(files)
    if len(all_sprints) < 5:
        logger.info(f"  Only {len(all_sprints)} sprints — falling back to 'all' personas")
        return PERSONA_SETS["all"], {}

    personas = _calibrated_personas(all_sprints)
    logger.info(f"  Auto-calibrated from {len(all_sprints)} real sprints ({len(files)} file(s))")
    return personas, _calibrated_rates_profile(all_sprints)


def _random_language_breakdown(total_code_changes: int) -> dict[str, int]:
    """Random JavaScript-dominant language split of ``total_code_changes``."""
    primary_lang = "JavaScript"
    primary_pct = random.uniform(0.50, 0.85)
    breakdown = {primary_lang: int(total_code_changes * primary_pct)}
    remainder = total_code_changes - breakdown[primary_lang]
    if remainder > 0:
        for lang in ["Other", "TypeScript", "Python", "JSON", "CSS"]:
            chunk = random.randint(0, remainder)
            if chunk > 0:
                breakdown[lang] = chunk
                remainder -= chunk
            if remainder <= 0:
                break
    return breakdown


# ------------------------------------------------------------------ #
#  Generator                                                          #
# ------------------------------------------------------------------ #


class SyntheticSprintGenerator:
    """Generate realistic synthetic sprints for model training.

    Outputs the full 25-metric schema matching ``SprintPreprocessor``
    plus ``RiskLabeler`` risk labels.

    Note: the constructor reseeds the global ``random`` module.
    """

    def __init__(
        self,
        personas: str | list[SprintPersona] = "all",
        seed: int = 42,
        data_dir: str = "data",
    ):
        random.seed(seed)
        self.rates_profile: dict = {}  # calibrated rates
        if personas == "auto":
            # ``data_dir``: where the real ``*_sprints.json`` live (project-relative or absolute)
            self.personas, self.rates_profile = auto_calibrate_personas(data_dir)
        elif isinstance(personas, str):
            self.personas = PERSONA_SETS.get(personas, PERSONA_SETS["all"])
        else:
            self.personas = personas

    def generate(
        self,
        count: int = 5000,
        repo_name: str = "synthetic/repo",
    ) -> list[dict]:
        """Generate ``count`` synthetic sprints.

        Returns list of dicts with the same schema as
        ``SprintPreprocessor.create_sprints()`` output.
        """
        total_weight = sum(p.weight for p in self.personas)
        weights = [p.weight / total_weight for p in self.personas]
        sprints: list[dict] = []
        for i in range(count):
            persona = random.choices(self.personas, weights=weights, k=1)[0]
            metrics = self._generate_metrics(persona)
            sprints.append(
                {
                    "sprint_id": f"synthetic_{i:05d}",
                    "repo": repo_name,
                    "persona": persona.name,
                    "metrics": metrics,
                    "risk_label": RiskLabeler.label_sprint(metrics),
                }
            )
        return sprints

    # -------------------------------------------------------------- #
    #  Sampling primitives (each may consume random draws)            #
    # -------------------------------------------------------------- #

    def _empirical(self, key: str, cast: Callable = float):
        """Draw from the empirical pool for ``key`` or return None (no draw)."""
        vals = self.rates_profile.get("empirical", {}).get(key, [])
        if vals:
            return cast(random.choice(vals))
        return None

    def _profile(self, key: str) -> dict | None:
        return self.rates_profile.get(key) if self.rates_profile else None

    def _count(self, key: str, fallback: Callable[[], int]) -> int:
        """Empirical draw, else calibrated lognormal, else persona ``fallback``."""
        emp = self._empirical(key, int)
        if emp is not None:
            return max(0, emp)
        if self._profile(key):
            return max(0, int(_sample_metric(self.rates_profile[key])))
        return fallback()

    def _rate(self, key: str, total: int) -> float:
        """Resolution/merge rate; always 0 when ``total`` is 0.

        The empirical draw happens even when ``total`` is 0 (keeps RNG order).
        """
        emp = self._empirical(key, float)
        if emp is not None and total > 0:
            return max(0.0, min(1.0, emp))
        if self._profile(key) and total > 0:
            return _sample_metric(self.rates_profile[key])
        if total > 0:
            return random.uniform(0.3, 1.0)
        return 0

    # -------------------------------------------------------------- #
    #  Metrics generation (full 25-field schema)                       #
    # -------------------------------------------------------------- #

    def _deletions(self, p: SprintPersona, total_additions: int) -> int:
        emp = self._empirical("total_deletions", int)
        if emp is not None:
            return max(0, emp)
        if self._profile("total_deletions"):
            return max(0, int(_sample_metric(self.rates_profile["total_deletions"])))
        if self._profile("deletion_ratio"):
            dr = _sample_metric(self.rates_profile["deletion_ratio"])
            return max(1, int(total_additions * dr))
        return int(total_additions * random.uniform(*p.deletion_ratio))

    def _pr_code_metrics(self, total_prs: int, target_code_changes: int) -> tuple[int, int, float]:
        """PR-first churn generation: (total_code_changes, avg_pr_size, concentration)."""
        if total_prs <= 0:
            return 0, 0, 0.0

        emp_avg_pr = self._empirical("avg_pr_size", int)
        if emp_avg_pr is not None:
            base_size = max(1, emp_avg_pr)
        elif self._profile("avg_pr_size"):
            base_size = max(1, int(_sample_metric(self.rates_profile["avg_pr_size"])))
        else:
            base_size = max(1, target_code_changes // total_prs)

        pr_changes = [
            max(1, int(random.lognormvariate(math.log(max(1, base_size)), 0.55)))
            for _ in range(total_prs)
        ]
        raw_sum = sum(pr_changes)
        if raw_sum > 0 and target_code_changes > 0:
            scale = target_code_changes / raw_sum
            pr_changes = [max(1, int(v * scale)) for v in pr_changes]

        total_code_changes = sum(pr_changes)
        avg_pr_size = int(total_code_changes / total_prs)

        emp_concentration = self._empirical("code_concentration", float)
        if emp_concentration is not None:
            concentration = max(0.0, min(1.0, emp_concentration))
        else:
            ordered = sorted(pr_changes, reverse=True)
            top_2 = ordered[0] + (ordered[1] if len(ordered) > 1 else 0)
            concentration = top_2 / total_code_changes if total_code_changes > 0 else 0
        return total_code_changes, avg_pr_size, concentration

    def _files_changed(self, p: SprintPersona, total_additions: int, total_deletions: int) -> int:
        """Files changed stays a commit-diff metric."""
        emp = self._empirical("files_changed", int)
        if emp is not None:
            return max(0, emp)
        if self._profile("files_changed"):
            return max(0, int(_sample_metric(self.rates_profile["files_changed"])))
        files_per_k = random.randint(*p.files_per_1k_changes)
        commit_diff_changes = total_additions + total_deletions
        return int(commit_diff_changes * files_per_k / 1000) if commit_diff_changes > 0 else 0

    def _stalled(self, open_issues: int) -> int:
        emp = self._empirical("stalled_issues", int)
        if emp is not None:
            return min(max(0, emp), open_issues)
        stalled_profile = self._profile("stalled_issues")
        if stalled_profile and stalled_profile.get("type") == "use_open_issues":
            return open_issues
        if stalled_profile:
            return min(int(_sample_metric(stalled_profile)), open_issues)
        return min(random.randint(0, max(1, open_issues)), open_issues)

    def _unreviewed(self, total_prs: int) -> int:
        if self._profile("unreviewed_prs"):
            return min(int(_sample_metric(self.rates_profile["unreviewed_prs"])), total_prs)
        return random.randint(0, max(1, total_prs // 3))

    def _generate_metrics(self, p: SprintPersona) -> dict:
        """Generate all 25 metrics matching real sprint schema.

        The call order below fixes the sequence of random draws.
        """
        # --- Core counts ---
        total_commits = random.randint(*p.commit_range)
        total_prs = random.randint(*p.pr_range)
        total_issues = self._count("total_issues", lambda: random.randint(*p.issue_range))
        emp_authors = self._empirical("unique_authors", int)
        authors = (
            max(0, emp_authors) if emp_authors is not None else random.randint(*p.authors_range)
        )

        # --- Resolution / merge rates (distribution-aware) ---
        issue_resolution = self._rate("issue_resolution_rate", total_issues)
        pr_merge = self._rate("pr_merge_rate", total_prs)
        closed_issues = int(total_issues * issue_resolution)
        merged_prs = int(total_prs * pr_merge)

        # --- Commit-diff level churn (calibrated independently) ---
        total_additions = self._count("total_additions", lambda: random.randint(*p.additions_range))
        total_deletions = self._deletions(p, total_additions)

        # --- PR-first generation to mirror real feature extraction ---
        emp_total_changes = self._empirical("total_code_changes", int)
        if emp_total_changes is not None:
            target_code_changes = max(0, emp_total_changes)
        else:
            target_code_changes = max(0, total_additions + total_deletions)
        total_code_changes, avg_pr_size, concentration = self._pr_code_metrics(
            total_prs, target_code_changes
        )

        files_changed = self._files_changed(p, total_additions, total_deletions)

        # --- Risk indicators (distribution-aware) ---
        stalled = self._stalled(total_issues - closed_issues)
        unreviewed = self._unreviewed(total_prs)
        abandoned = random.randint(0, max(1, (total_prs - merged_prs) // 2))
        long_open = stalled

        lang_breakdown = _random_language_breakdown(total_code_changes)

        # Dict literal order matters: the remaining random draws happen here.
        return {
            # Temporal (3)
            "days_span": 13,
            "issue_age_avg": random.uniform(2, 10) if total_issues else 0,
            "pr_age_avg": random.uniform(1, 7) if total_prs else 0,
            # Activity (6)
            "total_issues": total_issues,
            "total_prs": total_prs,
            "total_commits": total_commits,
            "issue_resolution_rate": round(issue_resolution, 4),
            "pr_merge_rate": round(pr_merge, 4),
            "commit_frequency": round(total_commits / 13.0, 4),
            # Code (3)
            "total_code_changes": total_code_changes,
            "avg_pr_size": avg_pr_size,
            "code_concentration": round(concentration, 4),
            # Risk (4)
            "stalled_issues": stalled,
            "unreviewed_prs": unreviewed,
            "abandoned_prs": abandoned,
            "long_open_issues": long_open,
            # Team (2)
            "unique_authors": authors,
            "author_participation": round(random.uniform(0.5, 1.0) if authors else 0, 4),
            # === Extended fields ===
            "closed_issues": closed_issues,
            "merged_prs": merged_prs,
            "code_changes": total_code_changes,
            "total_additions": total_additions,
            "total_deletions": total_deletions,
            "files_changed": files_changed,
            "language_breakdown": lang_breakdown,
        }

    # -------------------------------------------------------------- #
    #  Calibration helper                                              #
    # -------------------------------------------------------------- #

    _STAT_KEYS = (
        "total_commits",
        "total_prs",
        "total_issues",
        "unique_authors",
        "total_additions",
        "total_deletions",
        "files_changed",
        "issue_resolution_rate",
        "pr_merge_rate",
        "commit_frequency",
        "total_code_changes",
        "avg_pr_size",
        "code_concentration",
        "stalled_issues",
        "unreviewed_prs",
    )

    @staticmethod
    def _compute_stats(sprints: list) -> dict:
        """Compute distribution stats for a list of sprints."""
        stats: dict = {}
        for key in SyntheticSprintGenerator._STAT_KEYS:
            vals = _sorted_metric(sprints, key)
            if not vals:
                continue
            n = len(vals)
            stats[key] = {
                "min": vals[0],
                "p10": vals[int(n * 0.10)],
                "p25": vals[int(n * 0.25)],
                "median": vals[n // 2],
                "p75": vals[int(n * 0.75)],
                "p90": vals[int(n * 0.90)],
                "max": vals[-1],
                "mean": sum(vals) / n,
            }

        at_risk = sum(1 for s in sprints if s.get("risk_label", {}).get("is_at_risk", False))
        return {
            "total_sprints": len(sprints),
            "at_risk_count": at_risk,
            "at_risk_pct": round(100 * at_risk / max(len(sprints), 1), 1),
            "distributions": stats,
        }

    @staticmethod
    def calibrate_from_real(
        sprints_path: str,
        data_dir: str | None = None,
    ) -> dict:
        """Read real sprint data and return stats.

        ``sprints_path`` can be:
          - A path to a single ``*_sprints.json``
          - ``"all"`` to auto-discover every
            real (non-synthetic) ``*_sprints.json`` in ``data_dir``
            (default ``data/``)
        """
        if sprints_path == "all":
            search_dir = str(data_dir or DATA_DIR)
            files = _real_sprint_files(search_dir)
            if not files:
                logger.info(f"No *_sprints.json found in {search_dir}")
                return {"total_sprints": 0}
        else:
            files = [sprints_path]

        all_sprints: list = []
        per_repo: dict = {}  # filename → sprints
        for fpath in files:
            with open(fpath, encoding="utf-8") as f:
                sprints = json.load(f)
            per_repo[os.path.basename(fpath)] = sprints
            all_sprints.extend(sprints)

        # Return combined + per-repo stats
        result = SyntheticSprintGenerator._compute_stats(all_sprints)
        result["files"] = list(per_repo.keys())
        result["per_repo"] = {
            name: SyntheticSprintGenerator._compute_stats(spr) for name, spr in per_repo.items()
        }
        return result


# ------------------------------------------------------------------ #
#  CLI                                                                 #
# ------------------------------------------------------------------ #


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate synthetic sprint data for training",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5000,
        help="Number of synthetic sprints to generate (default: 5000)",
    )
    parser.add_argument(
        "--personas",
        default="auto",
        choices=["large_oss", "startup", "all", "auto"],
        help=("Persona set to use. 'auto' calibrates from real sprint data (default: auto)"),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path (default: data/synthetic_sprints.json)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help=(
            "Directory with real *_sprints.json used by --personas auto and "
            "--calibrate all (absolute, or relative to the project root; default: data)"
        ),
    )
    parser.add_argument(
        "--calibrate",
        default=None,
        help=("Path to real sprints JSON, or 'all' to auto-discover every *_sprints.json in data/"),
    )
    return parser


def _print_stats_table(label: str, st: dict) -> None:
    print(f"\n{'=' * 96}")
    print(f"  {label}")
    print(f"{'=' * 96}")
    print(
        f"  Sprints: {st['total_sprints']}  |  At-risk: {st['at_risk_count']} ({st['at_risk_pct']}%)"
    )
    print(
        f"\n  {'Metric':<28s}"
        f"{'min':>8s}  {'p25':>8s}  "
        f"{'med':>8s}  {'p75':>8s}  "
        f"{'p90':>8s}  {'max':>8s}"
    )
    print(f"  {'-' * 84}")
    for key, d in st["distributions"].items():
        print(
            f"  {key:<28s}"
            f"{d['min']:8.1f}  "
            f"{d['p25']:8.1f}  "
            f"{d['median']:8.1f}  "
            f"{d['p75']:8.1f}  "
            f"{d['p90']:8.1f}  "
            f"{d['max']:8.1f}"
        )


def _run_calibration(sprints_path: str, data_dir: str | None = None) -> None:
    stats = SyntheticSprintGenerator.calibrate_from_real(sprints_path, data_dir)
    if stats.get("total_sprints", 0) == 0:
        return

    per_repo = stats.get("per_repo", {})
    for name, repo_stats in per_repo.items():
        _print_stats_table(name, repo_stats)
    # Combined table only when there are several repos.
    if len(per_repo) > 1:
        _print_stats_table("COMBINED (all repos)", stats)
    print()


def _print_generation_summary(sprints: list[dict], personas: str, output_path: str) -> None:
    at_risk = sum(1 for s in sprints if s["risk_label"]["is_at_risk"])
    persona_dist: dict[str, int] = {}
    for s in sprints:
        p = s.get("persona", "unknown")
        persona_dist[p] = persona_dist.get(p, 0) + 1

    print(f"Generated {len(sprints)} synthetic sprints")
    print(f"  Personas: {personas}")
    print(f"  At-risk: {at_risk} ({100 * at_risk / len(sprints):.1f}%)")
    print("  Persona distribution:")
    for name, cnt in sorted(persona_dist.items(), key=lambda x: -x[1]):
        print(f"    {name}: {cnt} ({100 * cnt / len(sprints):.1f}%)")
    print(f"  Saved to {output_path}")


def _run_generation(args: argparse.Namespace) -> None:
    gen = SyntheticSprintGenerator(personas=args.personas, seed=args.seed, data_dir=args.data_dir)
    sprints = gen.generate(count=args.count)

    output_path = args.output or str(DATA_DIR / "synthetic_sprints.json")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(sprints, f, indent=2)

    _print_generation_summary(sprints, args.personas, output_path)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    # Library progress messages (calibration) go to stdout like the CLI output.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    if args.calibrate:
        _run_calibration(args.calibrate, str(PROJECT_ROOT / args.data_dir))
        return 0
    _run_generation(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
