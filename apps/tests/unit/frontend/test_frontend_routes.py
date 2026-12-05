"""Characterization tests for the FastAPI routes in sprint_frontend.app.

MasterOrchestrator, Ollama (httpx) and the org-pipeline subprocess are all
faked; the data and inference-history directories point at tmp folders.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sprint_agents.state import OrchestratorState

RESULT_KEYS = {"status", "organization", "run_id", "result", "model_used"}


class FakeOrchestrator:
    """Stand-in for MasterOrchestrator: echoes the input state with an analysis."""

    instances: list[FakeOrchestrator] = []

    def __init__(self) -> None:
        self.ollama_client = SimpleNamespace(
            base_url="http://ollama.test",
            config=SimpleNamespace(model_name="base-model"),
        )
        self.calls: list[tuple[OrchestratorState, str]] = []
        FakeOrchestrator.instances.append(self)

    def invoke(self, state: OrchestratorState) -> OrchestratorState:
        self.calls.append((state, self.ollama_client.config.model_name))
        out = state.model_copy(deep=True)
        out.sprint_analysis = {
            "health_score": 72.0,
            "completion_probability": 0.8,
            "health_status": "on_track",
        }
        return out


class BrokenOrchestrator(FakeOrchestrator):
    def invoke(self, state: OrchestratorState) -> OrchestratorState:
        raise RuntimeError("boom")


class FakeProcess:
    def __init__(self, returncode: int = 0, stdout: bytes = b"out", stderr: bytes = b"") -> None:
        self.returncode = returncode
        self._stdout = stdout
        self._stderr = stderr

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def kill(self) -> None:  # pragma: no cover - timeout path not exercised
        pass


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Configure the app against tmp dirs and fakes; yields a namespace."""
    from sprint_common.paths import PROJECT_ROOT
    from sprint_frontend.app import create_app
    from sprint_frontend.settings import FrontendSettings

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    history_dir = tmp_path / "artifacts" / "inference_history"

    spawned: list[dict[str, Any]] = []

    async def fake_exec(*cmd, **kwargs):
        spawned.append({"cmd": list(cmd), **kwargs})
        return FakeProcess()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    FakeOrchestrator.instances.clear()

    state = SimpleNamespace(
        data_dir=data_dir,
        history_dir=history_dir,
        spawned=spawned,
        project_root=PROJECT_ROOT,
        orchestrator_cls=FakeOrchestrator,
    )

    def make_client(orchestrator_cls=FakeOrchestrator) -> TestClient:
        settings = FrontendSettings(data_dir=data_dir, inference_history_dir=history_dir)
        return TestClient(create_app(settings=settings, orchestrator_factory=orchestrator_cls))

    state.make_client = make_client
    return state


@pytest.fixture
def client(env):
    with env.make_client() as c:
        yield c


# ── basics ──────────────────────────────────────────────────────────────────


def test_index_serves_static_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "<html" in resp.text.lower()


def test_legacy_page(client):
    resp = client.get("/legacy")
    assert resp.status_code == 200
    assert "Sprint Intelligence" in resp.text


def test_static_mount(client):
    assert client.get("/static/js/app.js").status_code == 200


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"status", "orchestrator_ready", "timestamp"}
    assert body["status"] == "ok"
    assert body["orchestrator_ready"] is True


def test_module_level_app_is_exposed():
    from fastapi import FastAPI

    from sprint_frontend import app as app_module

    assert isinstance(app_module.app, FastAPI)


# ── orchestrator-unavailable paths ──────────────────────────────────────────


class FailingInit:
    def __init__(self) -> None:
        raise RuntimeError("no ollama")


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/api/analyze/mock", {}),
        ("post", "/api/analyze/sprint", {"owner": "o", "repo": "r", "sprint_data": {}}),
        ("post", "/api/analyze/query", {"owner": "o", "repo": "r", "query_text": "x"}),
    ],
)
def test_analyze_routes_503_without_orchestrator(env, method, path, body):
    with env.make_client(FailingInit) as c:
        resp = getattr(c, method)(path, json=body)
    assert resp.status_code == 503
    assert resp.json() == {"error": "Orchestrator not initialised. Check Ollama connection."}


def test_health_and_models_without_orchestrator(env):
    with env.make_client(FailingInit) as c:
        assert c.get("/api/health").json()["orchestrator_ready"] is False
        resp = c.get("/api/models")
    assert resp.status_code == 503
    assert resp.json() == {"error": "Orchestrator not initialised", "models": []}


# ── /api/models ─────────────────────────────────────────────────────────────


def test_models_lists_sorted(client, monkeypatch):
    import httpx

    seen: list[str] = []

    class FakeResp:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {
                "models": [
                    {"name": "zeta", "digest": "d2", "size": 2},
                    {"name": ""},
                    {"name": "alpha", "digest": "d1", "size": 1},
                ]
            }

    class FakeHttpClient:
        def __init__(self, timeout=None) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            pass

        def get(self, url: str) -> FakeResp:
            seen.append(url)
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeHttpClient)
    resp = client.get("/api/models")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "models": [
            {"name": "alpha", "digest": "d1", "size": 1},
            {"name": "zeta", "digest": "d2", "size": 2},
        ],
        "current_model": "base-model",
    }
    assert seen == ["http://ollama.test/api/tags"]


def test_models_error(client, monkeypatch):
    import httpx

    class Boom:
        def __init__(self, timeout=None) -> None:
            raise RuntimeError("down")

    monkeypatch.setattr(httpx, "Client", Boom)
    resp = client.get("/api/models")
    assert resp.status_code == 500
    assert resp.json() == {"error": "Failed to fetch models: down", "models": []}


# ── analysis routes ─────────────────────────────────────────────────────────


def test_analyze_mock(client, env):
    resp = client.post("/api/analyze/mock", json={"eval_mode": "strict"})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"status", "organization", "run_id", "result"}
    assert body["status"] == "success"
    assert body["organization"] == "Mintplex-Labs"
    assert body["run_id"]
    assert body["result"]["repositories"] == ["Mintplex-Labs/anything-llm"]
    assert body["result"]["eval_mode"] == "strict"
    assert len(body["result"]["github_issues"]) == 3
    assert (env.history_dir / "Mintplex-Labs.json").exists()

    last = client.get("/api/last-result")
    assert last.status_code == 200
    assert last.json()["repositories"] == ["Mintplex-Labs/anything-llm"]


def test_last_result_404_initially(client):
    resp = client.get("/api/last-result")
    assert resp.status_code == 404
    assert resp.json() == {"error": "No analysis has been run yet."}


def test_analyze_sprint(client, env):
    sprint = {
        "sprint_id": "s-1",
        "start_date": "2024-01-01T00:00:00Z",
        "end_date": "2024-01-11T00:00:00Z",
        "issues": [
            {"number": 1, "title": "a", "state": "closed"},
            {"number": 2, "title": "b"},
        ],
        "pull_requests": [{"merged": True}, {"state": "open"}],
        "commits": [{"author": "alice"}, {"author": {"login": "bob"}}, {"author": "alice"}],
    }
    resp = client.post(
        "/api/analyze/sprint",
        json={"owner": " acme ", "repo": "widget", "sprint_data": [sprint], "model": "other"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == RESULT_KEYS
    assert body["organization"] == "acme"
    assert body["model_used"] == "other"
    result = body["result"]
    assert result["repositories"] == ["acme/widget"]
    assert result["sprint_id"] == "s-1"
    assert result["features"]["activity"]["issue_resolution_rate"] == 0.5
    assert result["features"]["team"]["unique_authors"] == 2
    assert result["milestone_data"] == {
        "created_at": "2024-01-01T00:00:00Z",
        "due_on": "2024-01-11T00:00:00Z",
    }

    orch = FakeOrchestrator.instances[-1]
    # Model was switched during the call and restored afterwards.
    assert orch.calls[-1][1] == "other"
    assert orch.ollama_client.config.model_name == "base-model"

    history = json.loads((env.history_dir / "acme.json").read_text())
    assert history["runs"][-1]["source"] == "analyze_sprint"
    assert history["runs"][-1]["run_id"] == body["run_id"]


@pytest.mark.parametrize(
    "body,error",
    [
        ({"repo": "r", "sprint_data": {"a": 1}}, "owner and repo fields are required"),
        ({"owner": "o", "repo": "r"}, "sprint_data JSON is required"),
    ],
)
def test_analyze_sprint_validation(client, body, error):
    resp = client.post("/api/analyze/sprint", json=body)
    assert resp.status_code == 400
    assert resp.json() == {"error": error}


def test_analyze_query(client):
    resp = client.post(
        "/api/analyze/query",
        json={"owner": "acme", "repo": "widget", "query_text": "  is it late?  "},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == RESULT_KEYS
    assert body["model_used"] == "base-model"
    result = body["result"]
    assert result["github_issues"][0]["body"] == "is it late?"
    assert result["github_issues"][0]["labels"] == ["query_input"]
    assert result["milestone_data"]["query_context"] == "is it late?"


@pytest.mark.parametrize(
    "body,error",
    [
        ({"owner": "o"}, "owner and repo fields are required"),
        ({"owner": "o", "repo": "r", "query_text": "  "}, "query_text is required"),
    ],
)
def test_analyze_query_validation(client, body, error):
    resp = client.post("/api/analyze/query", json=body)
    assert resp.status_code == 400
    assert resp.json() == {"error": error}


def test_analyze_failure_returns_traceback(env):
    with env.make_client(BrokenOrchestrator) as c:
        resp = c.post("/api/analyze/query", json={"owner": "o", "repo": "r", "query_text": "q"})
    assert resp.status_code == 500
    body = resp.json()
    assert set(body) == {"error", "traceback"}
    assert body["error"] == "boom"


def _local_sprints(env, name: str = "Acme_widget_sprints.json") -> None:
    sprints = [
        {"sprint_id": "old", "end_date": "2024-01-01T00:00:00Z", "repo": "acme/widget"},
        {
            "sprint_id": "new",
            "start_date": "2024-02-01T00:00:00Z",
            "end_date": "2024-02-14T00:00:00Z",
            "repo": "acme/widget",
            "issues": [{"number": 7, "title": "t", "state": "closed"}],
            "prs": [{"merged": True}],
            "commits": [{"author": "alice"}],
        },
    ]
    (env.data_dir / name).write_text(json.dumps(sprints))


def test_analyze_repo_uses_latest_local_sprint(client, env):
    # The UI's repo-only mode posts here; it used to 404 (handler had no route).
    _local_sprints(env)
    resp = client.post(
        "/api/analyze", json={"repositories": ["acme/widget"], "model": "other", "eval_mode": None}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == RESULT_KEYS | {"data_source"}
    assert body["organization"] == "acme"
    assert body["model_used"] == "other"
    assert body["data_source"] == "data/Acme_widget_sprints.json"
    result = body["result"]
    assert result["sprint_id"] == "new"
    assert result["eval_mode"] == "resilient"
    assert [i["number"] for i in result["github_issues"]] == [7]
    assert FakeOrchestrator.instances[-1].ollama_client.config.model_name == "base-model"
    history = json.loads((env.history_dir / "acme.json").read_text())
    assert history["runs"][-1]["source"] == "analyze"


def test_analyze_repo_accepts_github_url(client, env):
    _local_sprints(env)
    resp = client.post("/api/analyze", json={"repositories": ["https://github.com/acme/widget"]})
    assert resp.status_code == 200
    assert resp.json()["result"]["sprint_id"] == "new"


@pytest.mark.parametrize(
    "body,status,error",
    [
        ({}, 400, "repositories list is required"),
        ({"repositories": None}, 400, "repositories list is required"),
        ({"repositories": [None, " "]}, 400, "repositories list is required"),
        ({"repositories": ["widget"]}, 400, "repository must be given as 'owner/repo'"),
    ],
)
def test_analyze_repo_validation(client, body, status, error):
    resp = client.post("/api/analyze", json=body)
    assert resp.status_code == status
    assert resp.json() == {"error": error}


def test_analyze_repo_without_local_data(client):
    resp = client.post("/api/analyze", json={"repositories": ["ghost/repo"]})
    assert resp.status_code == 404
    assert "No local sprint data for 'ghost/repo'" in resp.json()["error"]


def test_analyze_repo_invalid_local_file(client, env):
    (env.data_dir / "acme_widget_sprints.json").write_text("{not json")
    resp = client.post("/api/analyze", json={"repositories": ["acme/widget"]})
    assert resp.status_code == 422
    assert "acme_widget_sprints.json is not valid JSON" in resp.json()["error"]


def test_analyze_repo_503_without_orchestrator(env):
    with env.make_client(FailingInit) as c:
        resp = c.post("/api/analyze", json={"repositories": ["a/b"]})
    assert resp.status_code == 503


@pytest.mark.parametrize("path", ["/api/analyze/sprint", "/api/analyze/query", "/api/analyze"])
@pytest.mark.parametrize(
    "raw,error",
    [
        ("{not json", "Request body must be valid JSON."),
        ("[1, 2]", "Request body must be a JSON object."),
    ],
)
def test_analyze_routes_reject_bad_bodies(client, path, raw, error):
    resp = client.post(path, content=raw, headers={"Content-Type": "application/json"})
    assert resp.status_code == 400
    assert resp.json() == {"error": error}


@pytest.mark.parametrize(
    "path,body,error",
    [
        (
            "/api/analyze/sprint",
            {"owner": None, "repo": "r", "sprint_data": {"a": 1}},
            "owner and repo fields are required",
        ),
        (
            "/api/analyze/sprint",
            {"owner": "o", "repo": "r", "sprint_data": "text"},
            "sprint_data must be a JSON object or a list of sprints",
        ),
        (
            "/api/analyze/query",
            {"owner": "o", "repo": 5, "query_text": "q"},
            "owner and repo fields are required",
        ),
        (
            "/api/analyze/query",
            {"owner": "o", "repo": "r", "query_text": None},
            "query_text is required",
        ),
    ],
)
def test_analyze_routes_reject_null_and_wrong_types(client, path, body, error):
    resp = client.post(path, json=body)
    assert resp.status_code == 400
    assert resp.json() == {"error": error}


# ── results/history ─────────────────────────────────────────────────────────


def test_results_flow(client):
    assert client.get("/api/results/orgs").json() == {"organizations": []}
    r1 = client.post("/api/analyze/query", json={"owner": "acme", "repo": "w", "query_text": "q"})
    time.sleep(0.002)  # run_id has microsecond resolution
    r2 = client.post("/api/analyze/query", json={"owner": "acme", "repo": "w", "query_text": "q2"})
    run1, run2 = r1.json()["run_id"], r2.json()["run_id"]

    orgs = client.get("/api/results/orgs").json()["organizations"]
    assert len(orgs) == 1
    assert set(orgs[0]) == {
        "organization",
        "slug",
        "run_count",
        "latest_timestamp",
        "latest_run_id",
        "latest_summary",
    }
    assert orgs[0]["run_count"] == 2
    assert orgs[0]["latest_run_id"] == run2
    assert set(orgs[0]["latest_summary"]) == {
        "health_score",
        "completion_probability",
        "health_status",
        "risk_count",
        "recommendation_count",
    }

    latest = client.get("/api/results/org/acme")
    assert latest.status_code == 200
    assert set(latest.json()) == {"organization", "entry", "result"}
    assert latest.json()["entry"]["run_id"] == run2
    assert set(latest.json()["entry"]) == {
        "run_id",
        "created_at",
        "organization",
        "repositories",
        "source",
        "eval_mode",
        "summary",
    }

    specific = client.get("/api/results/org/acme", params={"run_id": run1})
    assert specific.json()["entry"]["run_id"] == run1
    assert specific.json()["result"]["milestone_data"]["query_context"] == "q"

    missing = client.get("/api/results/org/acme", params={"run_id": "nope"})
    assert missing.status_code == 404
    assert missing.json() == {"error": "Run 'nope' not found for organization 'acme'."}

    hist = client.get("/api/results/org/acme/history", params={"limit": 1})
    assert hist.status_code == 200
    assert set(hist.json()) == {"organization", "run_count", "runs"}
    assert hist.json()["run_count"] == 2
    assert [r["run_id"] for r in hist.json()["runs"]] == [run2]

    full = client.get("/api/results/org/acme/history").json()
    assert [r["run_id"] for r in full["runs"]] == [run2, run1]


def test_results_unknown_org(client):
    resp = client.get("/api/results/org/ghost")
    assert resp.status_code == 404
    assert resp.json() == {"error": "No recorded results for organization 'ghost'."}
    resp = client.get("/api/results/org/ghost/history")
    assert resp.status_code == 404
    assert resp.json() == {"error": "No recorded results for organization 'ghost'."}


def test_results_empty_runs(client, env):
    env.history_dir.mkdir(parents=True, exist_ok=True)
    (env.history_dir / "empty.json").write_text(json.dumps({"organization": "empty", "runs": []}))
    resp = client.get("/api/results/org/empty")
    assert resp.status_code == 404
    assert resp.json() == {"error": "No recorded runs for organization 'empty'."}
    orgs = client.get("/api/results/orgs").json()["organizations"]
    assert orgs[0]["run_count"] == 0
    assert orgs[0]["latest_summary"]["risk_count"] == 0


def test_history_caps_runs_at_50(client, env):
    for i in range(52):
        client.post("/api/analyze/query", json={"owner": "cap", "repo": "w", "query_text": f"{i}"})
    history = json.loads((env.history_dir / "cap.json").read_text())
    assert len(history["runs"]) == 50
    assert set(history) == {"organization", "slug", "updated_at", "runs"}


# ── data routes ─────────────────────────────────────────────────────────────


def test_data_routes(client, env):
    (env.data_dir / "b_sprints.json").write_text(json.dumps([{"sprint_id": "x"}]))
    (env.data_dir / "a_sprints_v2.json").write_text("{}")
    (env.data_dir / "other.json").write_text("{}")
    (env.data_dir / "c_sprints.txt").write_text("x")

    resp = client.get("/api/data/sprints")
    assert resp.status_code == 200
    assert resp.json() == {"files": ["data/a_sprints_v2.json", "data/b_sprints.json"]}

    loaded = client.get("/api/data/sprint/data/b_sprints.json")
    assert loaded.status_code == 200
    assert loaded.json() == [{"sprint_id": "x"}]

    assert client.get("/api/data/sprint/nope.json").status_code == 404
    assert client.get("/api/data/sprint/nope.json").json() == {"error": "File not found: nope.json"}

    bad = client.get("/api/data/sprint/c_sprints.txt")
    assert bad.status_code == 400
    assert bad.json() == {"error": "Only JSON files are supported"}

    (env.data_dir / "broken_sprints.json").write_text("{oops")
    broken = client.get("/api/data/sprint/broken_sprints.json")
    assert broken.status_code == 422
    assert broken.json()["error"].startswith("broken_sprints.json is not valid JSON")


# ── org pipeline ────────────────────────────────────────────────────────────


def test_org_pipeline_sync(client, env):
    resp = client.post(
        "/api/ingestion/org-pipeline",
        json={"org_link": "https://github.com/acme", "repos": "acme/one, two.git"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "status",
        "command",
        "returncode",
        "duration_seconds",
        "org_link",
        "repos",
        "repo_count",
        "stdout",
        "stderr",
        "stdout_truncated",
        "stderr_truncated",
    }
    assert body["status"] == "success"
    assert body["repos"] == ["one", "two"]
    assert body["repo_count"] == 2
    assert body["stdout"] == "out"

    call = env.spawned[-1]
    assert call["cmd"][:3] == [sys.executable, "-m", "sprint_cli.run_org_pipeline"]
    assert call["cmd"][3:] == [
        "https://github.com/acme",
        "--repo-count",
        "2",
        "--repos",
        "one",
        "two",
        "--synthetic-step",
        "calibrate",
    ]
    assert call["cwd"] == str(env.project_root)
    assert "apps" in call["env"]["PYTHONPATH"]


@pytest.mark.parametrize(
    "raw,error",
    [
        ("not json", "Request body must be valid JSON."),
        ("[1, 2]", "Request body must be a JSON object."),
        ('{"repos": []}', "org_link is required (GitHub org URL or org name)."),
        ('{"org_link": "x", "repo_count": 0}', "repo_count must be >= 1."),
        (
            '{"org_link": "x", "synthetic_step": "nope"}',
            "synthetic_step must be one of: calibrate, generate, skip.",
        ),
    ],
)
@pytest.mark.parametrize(
    "path", ["/api/ingestion/org-pipeline", "/api/ingestion/org-pipeline/start"]
)
def test_org_pipeline_validation(client, path, raw, error):
    resp = client.post(path, content=raw, headers={"Content-Type": "application/json"})
    assert resp.status_code == 400
    assert resp.json() == {"error": error}


def test_org_pipeline_background_job(client, env):
    resp = client.post(
        "/api/ingestion/org-pipeline/start",
        json={"org_link": "acme", "synthetic_step": "generate", "dry_run": True},
    )
    assert resp.status_code == 202
    job = resp.json()
    assert set(job) == {
        "job_id",
        "status",
        "created_at",
        "started_at",
        "finished_at",
        "http_status",
        "command",
        "org_link",
        "repos",
        "repo_count",
        "stdout",
        "stderr",
        "stdout_truncated",
        "stderr_truncated",
    }
    assert job["status"] == "queued"
    assert job["command"].endswith(
        "acme --repo-count 1 --synthetic-step generate --synthetic-count 100 "
        "--synthetic-personas auto --dry-run"
    )

    status: dict[str, Any] = {}
    for _ in range(50):
        status = client.get(f"/api/ingestion/org-pipeline/{job['job_id']}").json()
        if status["status"] not in ("queued", "running"):
            break
        time.sleep(0.02)
    assert status["status"] == "success"
    assert status["http_status"] == 200
    assert status["returncode"] == 0
    assert status["finished_at"]


def test_org_pipeline_unknown_job(client):
    resp = client.get("/api/ingestion/org-pipeline/missing")
    assert resp.status_code == 404
    assert resp.json() == {"error": "Ingestion job not found: missing"}


def test_org_pipeline_registry_keeps_task_reference(env):
    from sprint_frontend.services.pipeline import OrgPipelineJobRegistry

    class SlowRunner:
        async def run(self, cmd, context, *, started_at=None):
            await asyncio.sleep(0)
            return 200, {"status": "success"}

    async def scenario() -> None:
        registry = OrgPipelineJobRegistry(SlowRunner())
        job = registry.start(["echo"], {})
        assert len(registry._tasks) == 1
        await asyncio.gather(*registry._tasks)
        await asyncio.sleep(0)
        assert registry._tasks == set()
        assert registry.status(job["job_id"])["status"] == "success"

    asyncio.run(scenario())


def test_settings_artifacts_dir_env_override(tmp_path, monkeypatch):
    from sprint_common.paths import ARTIFACTS_DIR
    from sprint_frontend.settings import FrontendSettings

    monkeypatch.delenv("REPO_SPRINT_ARTIFACTS_DIR", raising=False)
    assert FrontendSettings().inference_history_dir == ARTIFACTS_DIR / "inference_history"

    monkeypatch.setenv("REPO_SPRINT_ARTIFACTS_DIR", str(tmp_path))
    assert FrontendSettings().inference_history_dir == tmp_path.resolve() / "inference_history"
