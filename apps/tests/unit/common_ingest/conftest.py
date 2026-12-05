"""Shared fixtures for the common_ingest characterization tests.

Everything here is offline: a tiny fake of the GitHub REST API that the
``requests`` calls are routed to, and a builder for a deterministic local
git repository.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest
import requests

GOLDEN_DIR = Path(__file__).parent / "golden"
API = "https://api.github.com"


# --------------------------------------------------------------------------- #
#  Golden files                                                               #
# --------------------------------------------------------------------------- #


def _dump(obj: Any) -> str:
    """Serialise without sorting keys, so record key order is pinned too."""
    return json.dumps(obj, indent=2, default=str) + "\n"


@pytest.fixture
def golden():
    """Compare ``obj`` with ``golden/<name>.json``.

    Set ``UPDATE_INGEST_GOLDEN=1`` to (re)write the file instead.
    """

    def check(name: str, obj: Any) -> None:
        path = GOLDEN_DIR / f"{name}.json"
        data = _dump(obj)
        if os.environ.get("UPDATE_INGEST_GOLDEN") == "1" or not path.exists():
            if os.environ.get("UPDATE_INGEST_GOLDEN") != "1":
                pytest.fail(f"missing golden file {path}; run with UPDATE_INGEST_GOLDEN=1")
            GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(data, encoding="utf-8")
            return
        expected = path.read_text(encoding="utf-8")
        assert json.loads(data) == json.loads(expected)  # readable diff first
        assert data == expected  # then key order

    return check


# --------------------------------------------------------------------------- #
#  Fake GitHub API                                                            #
# --------------------------------------------------------------------------- #


class FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, status_code: int = 200, payload: Any = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> Any:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def _ts(day: int, hour: int = 0) -> str:
    return f"2026-01-{day:02d}T{hour:02d}:00:00Z"


def make_issue(num: int, day: int, *, pr: bool = False, merged: str | None = None, **extra) -> dict:
    item = {
        "number": num,
        "title": f"Item {num}",
        "body": extra.pop("body", f"Body of {num}"),
        "state": extra.pop("state", "closed" if num % 2 else "open"),
        "created_at": _ts(day),
        "updated_at": extra.pop("updated_at", _ts(day, 1)),
        "closed_at": extra.pop("closed_at", _ts(day, 2) if num % 2 else None),
        "html_url": f"https://github.com/o/r/issues/{num}",
        "user": extra.pop("user", {"login": f"user{num % 3}", "html_url": "https://x"}),
        "labels": extra.pop("labels", [{"name": "bug"}] if num % 4 == 0 else []),
    }
    if pr:
        item["pull_request"] = {"merged_at": merged}
    item.update(extra)
    return item


def make_pull(num: int, day: int, **extra) -> dict:
    item = {
        "number": num,
        "title": extra.pop("title", f"PR {num}"),
        "body": extra.pop("body", f"Fixes #{num - 1}"),
        "state": extra.pop("state", "closed"),
        "created_at": _ts(day),
        "updated_at": _ts(day, 3),
        "merged_at": extra.pop("merged_at", _ts(day, 4)),
        "closed_at": _ts(day, 4),
        "html_url": f"https://github.com/o/r/pull/{num}",
        "user": {"login": "dev", "html_url": "https://dev"},
        "labels": [{"name": "feat"}],
        "additions": num * 10,
        "deletions": num,
    }
    item.update(extra)
    return item


def make_commit(sha: str, day: int, msg: str = "Commit msg\n\nbody", **extra) -> dict:
    item = {
        "sha": sha,
        "html_url": f"https://github.com/o/r/commit/{sha}",
        "author": {"login": "dev", "html_url": "https://dev"},
        "commit": {"message": msg, "author": {"name": "Dev Name", "date": _ts(day)}},
    }
    item.update(extra)
    return item


class FakeGitHub:
    """Route GitHub REST URLs to canned, paginated payloads."""

    def __init__(self) -> None:
        self.repo = {
            "html_url": "https://github.com/o/r",
            "stargazers_count": 7,
            "forks_count": 3,
            "language": "Python",
            "description": "A repo",
        }
        self.issues: list[dict] = []  # /issues items (issues + PR stubs)
        self.pulls: list[dict] = []
        self.commits: list[dict] = []
        self.pull_commits: dict[int, list[dict]] = {}
        self.pull_files: dict[int, list[dict]] = {}
        self.commit_details: dict[str, dict] = {}
        self.overrides: dict[str, list[FakeResponse]] = {}
        self.calls: list[tuple[str, list | None]] = []  # params kept in order

    # -- request entry points ------------------------------------------- #

    def session_get(self, url: str, params: dict | None = None, timeout: Any = None, **_kw):
        self.calls.append((url, list(params.items()) if params is not None else None))
        return self._respond(url, params)

    def requests_get(self, url: str, headers=None, params=None, timeout=None, **_kw):
        self.calls.append((url, list(params.items()) if params is not None else None))
        return self._respond(url, params)

    # -- routing --------------------------------------------------------- #

    def _respond(self, url: str, params: dict | None) -> FakeResponse:
        path = urlparse(url).path
        if path in self.overrides and self.overrides[path]:
            return self.overrides[path].pop(0)
        params = params or {}
        parts = path.strip("/").split("/")  # repos, o, r, ...
        tail = parts[3:]
        if not tail:
            return FakeResponse(200, self.repo)
        if tail == ["issues"]:
            items = list(self.issues)
            if params.get("sort") == "updated":
                items.sort(key=lambda i: i["updated_at"], reverse=params.get("direction") == "desc")
            if "since" in params:
                items = [i for i in items if i["updated_at"] >= params["since"]]
            return self._page(items, params)
        if tail == ["pulls"]:
            return self._page(self.pulls, params)
        if tail == ["commits"]:
            items = self.commits
            if "since" in params:
                items = [c for c in items if c["commit"]["author"]["date"] >= params["since"]]
            if "until" in params:
                items = [c for c in items if c["commit"]["author"]["date"] <= params["until"]]
            return self._page(items, params)
        if len(tail) == 2 and tail[0] == "commits":
            detail = self.commit_details.get(tail[1])
            return FakeResponse(200, detail) if detail else FakeResponse(404, {})
        if len(tail) == 3 and tail[0] == "pulls":
            num = int(tail[1])
            source = self.pull_commits if tail[2] == "commits" else self.pull_files
            return self._page(source.get(num, []), params)
        return FakeResponse(404, {})

    @staticmethod
    def _page(items: list, params: dict) -> FakeResponse:
        per_page = int(params.get("per_page", 30))
        page = int(params.get("page", 1))
        start = (page - 1) * per_page
        return FakeResponse(200, items[start : start + per_page])


@pytest.fixture
def fake_github(monkeypatch) -> FakeGitHub:
    """A fake GitHub wired into ``requests.get`` and ``requests.Session.get``."""
    fake = FakeGitHub()
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(requests, "get", fake.requests_get)
    monkeypatch.setattr(
        requests.Session, "get", lambda self, url, **kw: fake.session_get(url, **kw)
    )
    return fake


# --------------------------------------------------------------------------- #
#  Deterministic local git repository                                         #
# --------------------------------------------------------------------------- #

COMMITS = [
    # (date, files {path: content or None to delete}, message)
    (
        "2026-02-01T10:00:00+00:00",
        {"main.py": "print('hi')\n", "README.md": "# Demo\n"},
        "init: first commit",
    ),
    (
        "2026-02-03T11:00:00+00:00",
        {"main.py": "print('hi')\nprint('there')\n", "lib/util.go": "package lib\n"},
        "net/http: add util\n\nAdds a helper.\n\nFixes #12\nUpdates #13\n\n"
        "Change-Id: I0001\nReviewed-on: https://go-review.googlesource.com/c/go/+/4242\n"
        "Reviewed-by: Alice Smith <alice@example.com>\nAuto-Submit: Bot <bot@example.com>\n"
        "LUCI-TryBot-Result: Go LUCI <golang-scoped@luci>",
    ),
    (
        "2026-02-05T12:00:00+00:00",
        {"README.md": None, "data.bin": b"\x00\x01\x02\xff", "asm.s": "TEXT x\n"},
        "cmd: remove readme\n\nCloses #13\nResolves #14\n\nChange-Id: I0002\n"
        "Reviewed-on: https://go-review.googlesource.com/c/go/+/4243\n"
        "Reviewed-by: Bob <bob@example.com>",
    ),
    (
        "2026-02-07T09:30:00+00:00",
        {"lib/util.go": "package lib\n\nfunc X() {}\n"},
        "lib: tweak\n\nChange-Id: I0001",
    ),
]


def _git(repo: Path, *args: str, env: dict) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, env=env, text=True
    ).stdout


@pytest.fixture
def git_env(monkeypatch, tmp_path) -> dict:
    """Isolate git from the user's config for both fixture and code under test."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TZ", "UTC")
    return dict(os.environ)


@pytest.fixture
def local_repo(tmp_path, git_env) -> Path:
    """A four-commit repo with fixed authors/dates, so SHAs are stable."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main", env=git_env)
    _git(repo, "config", "commit.gpgsign", "false", env=git_env)
    for i, (date, files, message) in enumerate(COMMITS):
        for rel, content in files.items():
            target = repo / rel
            if content is None:
                _git(repo, "rm", "-q", rel, env=git_env)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8")
            _git(repo, "add", rel, env=git_env)
        env = dict(git_env)
        name = "Alice Smith" if i % 2 == 0 else "Bob Jones"
        env.update(
            GIT_AUTHOR_NAME=name,
            GIT_AUTHOR_EMAIL=f"{name.split()[0].lower()}@example.com",
            GIT_COMMITTER_NAME=name,
            GIT_COMMITTER_EMAIL=f"{name.split()[0].lower()}@example.com",
            GIT_AUTHOR_DATE=date,
            GIT_COMMITTER_DATE=date,
        )
        _git(repo, "commit", "-q", "-m", message, env=env)
    return repo


@pytest.fixture
def gh():
    """Factories for fake GitHub payloads (conftest is not importable by name)."""
    from types import SimpleNamespace

    return SimpleNamespace(
        Response=FakeResponse,
        issue=make_issue,
        pull=make_pull,
        commit=make_commit,
        ts=_ts,
    )
