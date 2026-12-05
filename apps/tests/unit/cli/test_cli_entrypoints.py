"""Entry-point tests: every CLI exposes ``main(argv) -> int``, ``--help`` exits 0,
and parser defaults are pinned. Nothing here touches the network or Ollama."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pytest

from sprint_cli import __main__ as umbrella
from sprint_cli import (
    agent_cli,
    analyze_data,
    check_ollama,
    ingest,
    ingest_batch_repos,
    ingest_local,
    prepare_training_data,
    process_data,
    run_org_pipeline,
)
from sprint_common.paths import DATA_DIR

ALL_MODULES = [
    agent_cli,
    analyze_data,
    check_ollama,
    ingest,
    ingest_batch_repos,
    ingest_local,
    prepare_training_data,
    process_data,
    run_org_pipeline,
]


def _exit_code(fn, argv: list[str]) -> int:
    """Run ``fn(argv)``; normalise ``return n`` and ``raise SystemExit(n)`` to ``n``."""
    try:
        return fn(argv)
    except SystemExit as exc:
        return exc.code or 0


@pytest.fixture(autouse=True)
def _stable_argv(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.setenv("COLUMNS", "80")


@pytest.mark.parametrize("module", ALL_MODULES, ids=lambda m: m.__name__)
def test_help_exits_zero(module, capsys) -> None:
    assert _exit_code(module.main, ["--help"]) == 0
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize(
    ("command_cls", "argv", "expected"),
    [
        (
            ingest.IngestCommand,
            ["o", "r"],
            {"output": str(DATA_DIR), "pr_diff_limit": 1000, "diffs": False, "days": None},
        ),
        (
            ingest_local.IngestLocalCommand,
            ["p", "--owner", "o", "--repo", "r"],
            {"output": str(DATA_DIR), "issues_limit": 50, "prs_limit": 50, "pr_diff_limit": 20},
        ),
        (analyze_data.AnalyzeDataCommand, [], {"dir": str(DATA_DIR / "raw"), "help": False}),
        (
            process_data.ProcessDataCommand,
            [],
            {"input": str(DATA_DIR / "raw"), "output": str(DATA_DIR / "processed")},
        ),
        (
            prepare_training_data.PrepareTrainingDataCommand,
            [],
            {
                "real": "all",
                "synthetic_path": str(DATA_DIR / "synthetic_sprints.json"),
                "synthetic_count": 5000,
                "personas": "auto",
                "config": "all",
                "syn_ratio": 0.70,
                "output": str(DATA_DIR / "training"),
                "seed": 42,
            },
        ),
        (
            run_org_pipeline.OrgPipelineCommand,
            ["acme"],
            {
                "repos": None,
                "repos_positional": [],
                "repo_count": 1,
                "include_forks": False,
                "synthetic_step": "calibrate",
                "synthetic_count": 100,
                "synthetic_personas": "auto",
                "no_query_test": False,
                "python": sys.executable,
                "dry_run": False,
            },
        ),
        (
            ingest_batch_repos.IngestBatchReposCommand,
            [],
            {
                "csv": "data/repos_for_ingestion_100.csv",
                "repos_dir": "repos",
                "max_repos": 100,
            },
        ),
        (
            check_ollama.CheckOllamaCommand,
            [],
            {"base_url": "http://localhost:11434", "model": "qwen3:0.6b"},
        ),
        (
            agent_cli.ResearchHarnessCommand,
            [],
            {
                "output": "artifacts/research/research_harness.json",
                "claim_output": "artifacts/research/research_claim_report.json",
            },
        ),
        (
            agent_cli.AnalyzeCommand,
            ["owner/repo"],
            {"repositories": ["owner/repo"], "sprint_id": None, "output": None},
        ),
    ],
)
def test_parser_defaults(command_cls, argv, expected) -> None:
    args = vars(command_cls.build_parser().parse_args(argv))
    for key, value in expected.items():
        assert args[key] == value, key


def test_ingest_local_zero_limits_mean_no_limit(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(ingest_local, "ingest_local", lambda **kw: captured.update(kw))
    argv = ["p", "--owner", "o", "--repo", "r", "--issues-limit", "0", "--pr-diff-limit", "0"]
    assert ingest_local.main(argv) == 0
    assert captured["issues_limit"] == 999_999
    assert captured["prs_limit"] == 50
    assert captured["pr_diff_limit"] == 999_999
    assert captured["verbose"] is True


def test_ingest_dispatches_to_ingest_repo(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(ingest, "ingest_repo", lambda *a, **kw: captured.update(a=a, kw=kw))
    assert ingest.main(["o", "r", "--quiet", "--since", "2026-01-01T00:00:00Z"]) == 0
    assert captured["a"] == ("o", "r")
    assert captured["kw"]["verbose"] is False
    assert captured["kw"]["commit_since"] == "2026-01-01T00:00:00Z"


# ----------------------------------------------------------- umbrella CLI


def test_umbrella_help_and_unknown(capsys) -> None:
    assert umbrella.main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in umbrella.COMMANDS:
        assert name in out
    assert umbrella.main([]) == 1
    assert umbrella.main(["nope"]) == 2


@pytest.mark.parametrize("name", ["ingest", "ingest_local", "org-pipeline", "check-ollama"])
def test_umbrella_dispatches_help(name, capsys) -> None:
    assert _exit_code(umbrella.main, [name, "--help"]) == 0
    assert capsys.readouterr().out.strip()


def test_umbrella_runs_as_module() -> None:
    from sprint_common.paths import PROJECT_ROOT, subprocess_env

    proc = subprocess.run(
        [sys.executable, "-m", "sprint_cli", "analyze-data", "--help"],
        cwd=str(PROJECT_ROOT),
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0
    assert proc.stdout == (Path(__file__).parent / "golden" / "analyze_data.help.txt").read_text()


# ------------------------------------------------------------- agent_cli


def test_agent_cli_dispatch(monkeypatch, capsys) -> None:
    seen: list[argparse.Namespace] = []

    class _Fake(agent_cli.ResearchHarnessCommand):
        def run(self, args):
            seen.append(args)
            return 0

    monkeypatch.setitem(agent_cli.COMMANDS, "research-harness", _Fake)
    assert agent_cli.main(["research-harness", "-o", "x.json"]) == 0
    assert seen[0].output == "x.json"
    assert agent_cli.main(["bogus"]) == 1
    assert capsys.readouterr().out.endswith("Unknown command: bogus\n")


def test_agent_cli_research_harness_summary(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        agent_cli,
        "run_research_harness",
        lambda out, claim: {
            "mode": "strict",
            "status": "partial",
            "passed_objectives": 4,
            "total_objectives": 5,
            "claim_ready": False,
            "artifact_path": out,
            "claim_artifact_path": claim,
            "acceptance_gates": [{"name": "g1", "passed": False}, {"name": "g2", "passed": True}],
        },
    )
    assert agent_cli.main(["research-harness", "-o", "a.json", "--claim-output", "b.json"]) == 0
    assert capsys.readouterr().out == (
        "\nResearch Harness Summary\n"
        "  Mode: strict\n"
        "  Status: partial\n"
        "  Passed: 4/5\n"
        "  Claim Ready: False\n"
        "  Artifact: a.json\n"
        "  Claim Artifact: b.json\n"
        "  Failed Gates:\n"
        "    - g1\n"
    )


def test_agent_cli_analyze_error_summary(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        agent_cli, "run_sprint_analysis", lambda **kw: {"status": "error", "error": "boom"}
    )
    assert agent_cli.main(["analyze", "o/r"]) == 0
    assert capsys.readouterr().out == "Error: boom\n"


def test_agent_cli_health_check_without_ollama(monkeypatch, capsys) -> None:
    def _boom():
        raise RuntimeError("no server")

    monkeypatch.setattr(agent_cli, "get_ollama_config", _boom)
    assert agent_cli.main(["health-check"]) == 0
    out = capsys.readouterr().out
    assert "✗ Ollama connection: FAILED\n  Error: no server\n" in out
    assert "✓ Pydantic: OK" in out


# ---------------------------------------------------------- check_ollama


def test_ollama_health_check_with_fake_http(capsys) -> None:
    class _Resp:
        def __init__(self, code, payload):
            self.status_code = code
            self._payload = payload
            self.text = "bad request"

        def json(self):
            return self._payload

    calls: list[str] = []

    def fake_post(url, json, timeout):
        calls.append(url)
        if url.endswith("/api/chat"):
            return _Resp(200, {"message": {"content": "hi there"}})
        raise ConnectionError("refused")

    check_ollama.OllamaHealthCheck(base_url="http://x", http_post=fake_post).run()
    assert calls == ["http://x/api/chat", "http://x/api/generate"]
    assert capsys.readouterr().out == (
        "\nTesting /api/chat endpoint...\n"
        "✓ /api/chat: 200\n"
        "  Response: hi there\n"
        "\nTesting /api/generate endpoint...\n"
        "✗ /api/generate failed: refused\n"
    )


# ---------------------------------------------------- ingest_batch_repos


def test_batch_ingestor_with_fake_runner(tmp_path: Path, capsys) -> None:
    csv_path = tmp_path / "repos.csv"
    csv_path.write_text(
        "full_name,html_url\na/x,https://github.com/a/x\nb/y,https://github.com/b/y\n"
        "c/z,https://github.com/c/z\n"
    )
    specs = ingest_batch_repos.read_repo_specs(csv_path, max_repos=2)
    assert specs == [
        ingest_batch_repos.RepoSpec("a", "x", "https://github.com/a/x.git"),
        ingest_batch_repos.RepoSpec("b", "y", "https://github.com/b/y.git"),
    ]
    (tmp_path / "repos" / "a" / "x").mkdir(parents=True)

    commands: list[str] = []

    def fake_run(cmd, shell, check, cwd, env):
        commands.append(cmd)
        assert cwd == str(tmp_path)
        if cmd.startswith("git clone"):
            raise subprocess.CalledProcessError(128, cmd)

    ingestor = ingest_batch_repos.BatchRepoIngestor(root=tmp_path, runner=fake_run, python_cmd="PY")
    ingestor.run(specs, max_repos=2)
    assert commands == [
        "cd repos/a/x && git pull origin main 2>/dev/null || git pull origin master",
        "PY -m sprint_cli.ingest_local repos/a/x --owner a --repo x --diffs "
        "--issues-limit 0 --prs-limit 0 --pr-diff-limit 0",
        "PY -m sprint_common.vectorstore --org a --repo x",
        "git clone https://github.com/b/y.git repos/b/y",
    ]
    out = capsys.readouterr().out
    assert "✓ Successful: 1\n⊘ Skipped: 1\n\nTotal repos processed: 2/2\n" in out


# ------------------------------------------------------ run_org_pipeline


def test_org_pipeline_runs_commands_through_runner(tmp_path: Path, capsys) -> None:
    (tmp_path / "repos" / "acme" / "a" / ".git").mkdir(parents=True)
    ran: list[list[str]] = []

    def fake_run(cmd, cwd, env, check):
        ran.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    args = run_org_pipeline.build_parser().parse_args(
        ["acme", "--synthetic-step", "skip", "--no-query-test"]
    )
    pipeline = run_org_pipeline.OrgPipeline(tmp_path, "PY", dry_run=False, runner=fake_run)
    pipeline.run("acme", ["a"], args)
    target = str(tmp_path / "repos" / "acme" / "a")
    assert ran == [
        ["git", "-C", target, "pull", "--ff-only"],
        [
            "PY",
            "-m",
            "sprint_cli.ingest_local",
            target,
            "--owner",
            "acme",
            "--repo",
            "a",
            "--diffs",
            "--issues-limit",
            "0",
            "--prs-limit",
            "0",
            "--pr-diff-limit",
            "0",
        ],
        ["PY", "-m", "sprint_common.vectorstore", "--org", "acme", "--repo", "a"],
    ]
    assert "Skipping synthetic stage (--synthetic-step skip)" in capsys.readouterr().out


def test_org_pipeline_raises_on_failed_command(tmp_path: Path) -> None:
    pipeline = run_org_pipeline.OrgPipeline(
        tmp_path,
        "PY",
        dry_run=False,
        runner=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 3),
    )
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run_command(["false"])


def test_resolve_repos_tops_up_from_org() -> None:
    def fake_fetch(org, repo_count, include_forks, token):
        return ["A", "c", "d"]

    assert run_org_pipeline.resolve_repos("o", ["a"], 3, False, fetch=fake_fetch) == [
        "a",
        "c",
        "d",
    ]
    with pytest.raises(ValueError, match="Received 2 repos but --repo-count is 1"):
        run_org_pipeline.resolve_repos("o", ["a", "b"], 1, False, fetch=fake_fetch)


def test_org_pipeline_dry_run_routes_outputs_and_writes_nothing(tmp_path: Path, capsys) -> None:
    """``--offline --data-dir --db-path --repos-dir`` reach every child command, and a
    dry run does not even create the clone directory."""
    args = run_org_pipeline.build_parser().parse_args(
        ["acme", "a", "--synthetic-step", "generate", "--synthetic-count", "7"]
    )
    data, db, repos = str(tmp_path / "d"), str(tmp_path / "db"), str(tmp_path / "r")
    pipeline = run_org_pipeline.OrgPipeline(
        tmp_path / "root",
        "PY",
        dry_run=True,
        runner=lambda *a, **k: pytest.fail("dry run must not execute"),
        offline=True,
        data_dir=data,
        db_path=db,
        repos_dir=repos,
    )
    pipeline.run("acme", ["a"], args)
    out = capsys.readouterr().out
    assert f"$ git clone https://github.com/acme/a.git {repos}/acme/a" in out
    assert (
        f"$ PY -m sprint_cli.ingest_local {repos}/acme/a --owner acme --repo a --diffs "
        f"--issues-limit 0 --prs-limit 0 --pr-diff-limit 0 --offline --output {data}"
    ) in out
    assert (
        f"$ PY -m sprint_common.data.synthetic_generator --count 7 --personas auto "
        f"--data-dir {data} --output {data}/synthetic_sprints.json"
    ) in out
    assert (
        f"$ PY -m sprint_common.vectorstore --org acme --repo a --query-test "
        f"--data-dir {data} --db-path {db}"
    ) in out
    assert list(tmp_path.iterdir()) == []


def test_batch_ingest_routes_offline_data_dir_and_db_path(tmp_path: Path) -> None:
    (tmp_path / "repos" / "a" / "x").mkdir(parents=True)
    commands: list[str] = []
    ingestor = ingest_batch_repos.BatchRepoIngestor(
        root=tmp_path,
        runner=lambda cmd, **kw: commands.append(cmd),
        python_cmd="PY",
        offline=True,
        data_dir="/s/data",
        db_path="/s/db",
    )
    assert ingestor.ingest_repo("a", "x")
    assert commands == [
        "PY -m sprint_cli.ingest_local repos/a/x --owner a --repo x --diffs "
        "--issues-limit 0 --prs-limit 0 --pr-diff-limit 0 --offline --output /s/data",
        "PY -m sprint_common.vectorstore --org a --repo x --data-dir /s/data --db-path /s/db",
    ]
