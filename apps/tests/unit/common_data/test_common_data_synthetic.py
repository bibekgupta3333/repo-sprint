"""Characterization tests for sprint_common.data.synthetic_generator."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import pytest

from sprint_common.data import synthetic_generator as sg
from sprint_common.data.synthetic_generator import SyntheticSprintGenerator
from sprint_common.paths import subprocess_env


@pytest.mark.parametrize("personas", ["all", "startup", "large_oss", "unknown_set"])
@pytest.mark.parametrize("seed", [42, 7])
def test_generate_seeded_output_is_stable(personas, seed, golden, sha):
    sprints = SyntheticSprintGenerator(personas=personas, seed=seed).generate(count=40)
    golden(f"synthetic_generate_{personas}_{seed}", {"sha": sha(sprints), "first": sprints[0]})


def test_generate_with_persona_list_and_repo_name(golden, sha):
    personas = [sg.STARTUP_PERSONAS[1], sg.LARGE_OSS_PERSONAS[2]]
    gen = SyntheticSprintGenerator(personas=personas, seed=3)
    sprints = gen.generate(count=10, repo_name="acme/x")
    assert {s["repo"] for s in sprints} == {"acme/x"}
    assert sprints[3]["sprint_id"] == "synthetic_00003"
    golden("synthetic_generate_persona_list", {"sha": sha(sprints)})


def test_distribution_helpers_golden(golden):
    import random

    vals = [0.1, 0.4, 0.45, 0.9, 1.0, 0.0, 0.33, 0.7, 0.2, 0.61, 0.52]
    counts = [3, 9, 27, 81, 2, 5, 44, 120, 7, 13, 1, 0]
    out = {
        "beta": sg._beta_params_from_data(vals),
        "beta_small": sg._beta_params_from_data([0.5]),
        "lognormal": sg._lognormal_params(counts),
        "lognormal_robust": sg._lognormal_params(counts, robust=True),
        "lognormal_small": sg._lognormal_params([1, 2]),
        "pct": [sg._pct(sorted(counts), p) for p in (0, 0.25, 0.5, 0.99, 1.0)],
        "pct_empty": sg._pct([], 0.5),
    }
    profile = {
        "beta": {"type": "beta", "alpha": 2.0, "beta": 3.0, "clip_min": 0.2},
        "beta_spike": {
            "type": "beta_spike",
            "alpha": 2.0,
            "beta": 1.0,
            "spike_frac": 0.4,
            "clip_min": 0.1,
        },
        "zero_inflated": {
            "type": "zero_inflated",
            "zero_frac": 0.3,
            "mu": 1.0,
            "sigma": 0.5,
            "max_val": 6,
        },
        "lognormal": {"type": "lognormal", "mu": 3.0, "sigma": 1.0, "max_val": 40},
        "lognormal_ratio": {"type": "lognormal_ratio", "mu": -1.0, "sigma": 0.3},
        "unknown": {"type": "nope"},
    }
    random.seed(11)
    out["samples"] = {k: [sg._sample_metric(p) for _ in range(6)] for k, p in profile.items()}
    golden("synthetic_distribution_helpers", out)


def test_auto_calibrate_personas_golden(real_data_dir, golden):
    personas, profile = sg.auto_calibrate_personas(str(real_data_dir))
    golden(
        "synthetic_auto_calibrate",
        {"personas": [dataclasses.asdict(p) for p in personas], "profile": profile},
    )


def test_auto_personas_generation(real_data_dir, monkeypatch, golden, sha):
    real = sg.auto_calibrate_personas
    monkeypatch.setattr(sg, "auto_calibrate_personas", lambda *_: real(str(real_data_dir)))
    sprints = SyntheticSprintGenerator(personas="auto", seed=42).generate(count=40)
    golden("synthetic_generate_auto", {"sha": sha(sprints), "first": sprints[0]})


def test_calibrate_from_real_single_file(real_data_dir, golden):
    stats = SyntheticSprintGenerator.calibrate_from_real(
        str(real_data_dir / "acme_widgets_sprints.json")
    )
    assert stats["files"] == ["acme_widgets_sprints.json"]
    golden("synthetic_calibrate_from_real", stats)


def test_cli_generation_output(tmp_path, golden, sha):
    out_file = tmp_path / "synth.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "sprint_common.data.synthetic_generator",
            "--count",
            "15",
            "--personas",
            "startup",
            "--seed",
            "5",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        env=subprocess_env(),
        timeout=60,
        check=True,
    )
    sprints = json.loads(out_file.read_text())
    stdout = proc.stdout.replace(str(out_file), "<OUT>")
    golden("synthetic_cli", {"sha": sha(sprints), "stdout": stdout})


def test_cli_calibrate_single_file(real_data_dir, golden):
    path = real_data_dir / "acme_widgets_sprints.json"
    proc = subprocess.run(
        [sys.executable, "-m", "sprint_common.data.synthetic_generator", "--calibrate", str(path)],
        capture_output=True,
        text=True,
        env=subprocess_env(),
        timeout=60,
        check=True,
    )
    golden("synthetic_cli_calibrate", {"stdout": proc.stdout})
