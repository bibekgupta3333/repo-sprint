"""Golden-output tests: run each CLI as ``python -m sprint_cli.<name>`` and
compare stdout with the output captured before the refactor."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from sprint_common.paths import PROJECT_ROOT, subprocess_env

GOLDEN = Path(__file__).parent / "golden"


def _run(args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = subprocess_env()
    env["COLUMNS"] = "80"
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-m", *args],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("args", "golden", "code"),
    [
        (["sprint_cli.ingest", "--help"], "ingest.help.txt", 0),
        (["sprint_cli.ingest"], "ingest.noargs.txt", 0),
        (["sprint_cli.ingest_local", "--help"], "ingest_local.help.txt", 0),
        (["sprint_cli.ingest_local"], "ingest_local.noargs.txt", 0),
        (["sprint_cli.analyze_data", "--help"], "analyze_data.help.txt", 0),
        (["sprint_cli.process_data", "--help"], "process_data.help.txt", 0),
        (["sprint_cli.prepare_training_data", "--help"], "prepare_training_data.help.txt", 0),
        (["sprint_cli.run_org_pipeline", "--help"], "run_org_pipeline.help.txt", 0),
        (["sprint_cli.agent_cli"], "agent_cli.noargs.txt", 1),
        (["sprint_cli.agent_cli", "analyze", "--help"], "agent_cli.analyze.help.txt", 0),
        (
            ["sprint_cli.agent_cli", "research-harness", "--help"],
            "agent_cli.research_harness.help.txt",
            0,
        ),
    ],
)
def test_cli_stdout_matches_golden(args: list[str], golden: str, code: int) -> None:
    proc = _run(args)
    assert proc.returncode == code, proc.stderr
    assert proc.stdout == (GOLDEN / golden).read_text()


def test_ingest_rejects_bad_days() -> None:
    proc = _run(["sprint_cli.ingest", "owner", "repo", "--days", "0"])
    assert proc.returncode == 1
    assert proc.stdout == "ERROR: --days must be a positive integer\n"


def test_run_org_pipeline_dry_run_matches_golden(tmp_path: Path) -> None:
    proc = _run(
        [
            "sprint_cli.run_org_pipeline",
            "https://github.com/Acme",
            "a",
            "b",
            "--repo-count",
            "2",
            "--dry-run",
            "--python",
            "PY",
            "--synthetic-step",
            "generate",
        ],
        env_extra={"REPO_SPRINT_ROOT": str(tmp_path)},
    )
    assert proc.returncode == 0, proc.stderr
    expected = (GOLDEN / "run_org_pipeline.dryrun.txt").read_text()
    assert proc.stdout.replace(str(tmp_path.resolve()), "<ROOT>") == expected


def test_run_org_pipeline_error_exit_code(tmp_path: Path) -> None:
    proc = _run(
        ["sprint_cli.run_org_pipeline", "acme", "a", "A", "--dry-run"],
        env_extra={"REPO_SPRINT_ROOT": str(tmp_path)},
    )
    assert proc.returncode == 1
    assert proc.stdout == "\nERROR: Duplicate repos detected in input: A\n"
