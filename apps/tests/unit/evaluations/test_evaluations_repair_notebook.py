"""Tests for the notebook repair helper (in-memory only; never rewrites the real notebook)."""

from __future__ import annotations

import json
from pathlib import Path

from sprint_common.paths import PROJECT_ROOT
from sprint_eval import repair_notebook


def test_notebook_path_points_at_apps_dir() -> None:
    assert repair_notebook.NB == (
        PROJECT_ROOT / "apps" / "agent-evaluations" / "notebooks" / "final_experiment.ipynb"
    )
    assert repair_notebook.NB.is_file()


def test_apply_replaces_sources_and_clears_outputs() -> None:
    nb = {
        "cells": [
            {"source": ["old"], "outputs": [{"x": 1}], "execution_count": 3} for _ in range(3)
        ]
    }
    out = repair_notebook.NotebookRepairer(overrides={1: "a\nb\n"}).apply(nb)
    assert out["cells"][1] == {"source": ["a\n", "b\n"], "outputs": [], "execution_count": None}
    assert out["cells"][0]["source"] == ["old"]
    assert out["cells"][2]["outputs"] == [{"x": 1}]


def test_repair_writes_to_given_path(tmp_path: Path) -> None:
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps({"cells": [{"source": [], "outputs": [], "execution_count": 1}]}))
    assert repair_notebook.NotebookRepairer(path, {0: "x = 1"}).repair() == [0]
    assert json.loads(path.read_text())["cells"][0]["source"] == ["x = 1"]


def test_default_overrides_are_the_four_known_cells() -> None:
    assert sorted(repair_notebook.OVERRIDES) == [15, 17, 18, 24]
