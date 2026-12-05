"""Characterization tests for sprint_common.vectorstore (no real chroma_db, no network)."""

from __future__ import annotations

import json
from typing import Any

from sprint_common import vectorstore as vs
from sprint_common.data import SprintPreprocessor
from sprint_common.vectorstore import SprintChromaDB


class FakeCollection:
    """Records calls and returns canned results, mimicking a chromadb Collection."""

    def __init__(self, query_result=None, get_results=None, fail=False):
        self.query_result = query_result
        self.get_results = list(get_results or [])
        self.fail = fail
        self.calls: list[tuple[str, dict]] = []
        self.upserted: list[dict] = []
        self.deleted: list[str] = []

    def upsert(self, ids, documents, metadatas):
        self.calls.append(("upsert", {"n": len(ids)}))
        self.upserted.extend(
            {"id": i, "content": d, "metadata": m}
            for i, d, m in zip(ids, documents, metadatas, strict=True)
        )

    def query(self, **kwargs):
        self.calls.append(("query", kwargs))
        if self.fail:
            raise RuntimeError("boom")
        return self.query_result

    def get(self, **kwargs):
        self.calls.append(("get", kwargs))
        if self.fail:
            raise RuntimeError("boom")
        return (
            self.get_results.pop(0)
            if self.get_results
            else {"ids": [], "metadatas": [], "documents": []}
        )

    def delete(self, ids):
        self.deleted.extend(ids)

    def count(self):
        return len(self.upserted)


def _db(collection: FakeCollection) -> SprintChromaDB:
    return SprintChromaDB(collection=collection)


def _features() -> dict[str, Any]:
    return {
        "activity": {
            "total_issues": 4,
            "total_prs": 3.0,
            "total_commits": 9,
            "issue_resolution_rate": 0.25,
            "pr_merge_rate": 2 / 3,
        },
        "risk": {"stalled_issues": 3, "unreviewed_prs": 0, "abandoned_prs": 1},
        "team": {"unique_authors": 4},
        "temporal": {"days_span": 13},
    }


def test_pure_helpers():
    assert vs._safe_meta(True) is True
    assert vs._safe_meta(3) == 3
    assert vs._safe_meta(None) == ""
    assert vs._safe_meta(["a", "b"]) == '["a", "b"]'
    assert vs._safe_meta({"k": "v" * 600}) == json.dumps({"k": "v" * 600})[:512]
    assert vs._safe_meta(object()).startswith("<object")
    assert vs._github_url("o", "r", "issue", 3) == "https://github.com/o/r/issues/3"
    assert vs._github_url("o", "r", "pr", 4) == "https://github.com/o/r/pull/4"
    assert vs._github_url("o", "r", "commit", "abc") == "https://github.com/o/r/commit/abc"
    assert vs._github_url("o", "r", "other", 1) == "https://github.com/o/r"
    assert vs._extract_owner_repo("a/b/c") == ("a", "b")
    assert vs._extract_owner_repo("solo") == ("", "solo")
    assert vs.COLLECTION_SPRINTS == "sprint_documents"


def test_document_builders_golden(repo_data, golden):
    sprints = SprintPreprocessor(repo_data).create_sprints()
    out = []
    for s in sprints:
        out.append(vs._build_sprint_summary_doc(s, "acme", "widgets"))
        out.extend(vs._build_issue_doc(s, i, "acme", "widgets") for i in s["issues"])
        out.extend(vs._build_pr_doc(s, p, "acme", "widgets") for p in s["prs"])
        out.extend(vs._build_commit_doc(s, c, "acme", "widgets") for c in s["commits"])
    synthetic = {
        "sprint_id": "synthetic_00001",
        "persona": "quiet_sprint",
        "metrics": {"total_issues": 2, "issue_resolution_rate": 0.5},
        "risk_label": {
            "risk_score": 0.45,
            "is_at_risk": True,
            "risk_factors": ["stalled_issues", None],
        },
    }
    out.append(vs._build_synthetic_summary_doc(synthetic))
    out.append(vs._build_synthetic_summary_doc({**synthetic, "repo": "solo"}))
    golden("vectorstore_documents", out)


def test_query_text_and_context_golden(golden):
    similar = [
        {
            "sprint_id": "s1",
            "similarity": 0.91234,
            "repo": "o/r",
            "risk_score": 0.4,
            "is_at_risk": True,
            "is_synthetic": False,
            "content": "body",
        },
        {
            "sprint_id": "s2",
            "similarity": 0.5,
            "repo": "o/r",
            "risk_score": 0,
            "is_at_risk": False,
            "is_synthetic": True,
            "content": "",
        },
    ]
    out = {
        "query_full": vs.build_query_text("o", "r", "sprint_002", _features()),
        "query_bare": vs.build_query_text("o", "r", None, None),
        "query_no_risk": vs.build_query_text("o", "r", "s", {"risk": {"stalled_issues": 0}}),
        "context": vs.format_rag_context(
            similar, [f"https://github.com/o/r/issues/{i}" for i in range(25)]
        ),
        "context_empty": vs.format_rag_context([], []),
    }
    golden("vectorstore_query_text", out)


def _query_result():
    metas = [
        {"sprint_id": "sprint_002", "repo_full": "o/r", "risk_score": 0.2},  # self -> skipped
        {"sprint_id": "sprint_001", "repo_full": "o/r", "risk_score": 0.5, "is_at_risk": True},
        {"sprint_id": "sprint_001", "repo_full": "o/r"},  # duplicate -> skipped
        {"sprint_id": "synthetic_00009", "repo_full": "synthetic/repo", "is_synthetic": True},
        {"sprint_id": "sprint_000", "repo_full": "o/r"},
    ]
    return {
        "ids": [[f"id{i}" for i in range(len(metas))]],
        "distances": [[0.1, 0.25, 0.3, 1.4, None]],
        "metadatas": [metas],
        "documents": [[f"doc {i}" for i in range(len(metas))]],
    }


def test_query_similar_sprints(golden):
    citations_get = {
        "ids": ["a", "b", "c", "d"],
        "metadatas": [
            {"type": "issue", "number": 7, "url": "https://github.com/o/r/issues/7"},
            {"type": "pr", "number": 8},
            {"type": "commit", "sha": "abc"},
            {"type": "issue", "url": "http://insecure"},
        ],
    }
    col = FakeCollection(query_result=_query_result(), get_results=[citations_get])
    out = _db(col).query_similar_sprints(
        "o", "r", sprint_id="sprint_002", features=_features(), k=2
    )
    assert [s["sprint_id"] for s in out["similar_sprints"]] == ["sprint_001", "synthetic_00009"]
    assert out["evidence_citations"][:3] == [
        "https://github.com/o/r/issues/7",
        "https://github.com/o/r/pull/8",
        "https://github.com/o/r/commit/abc",
    ]
    query_call = col.calls[0][1]
    assert query_call["n_results"] == 8
    assert query_call["where"] == {"$and": [{"type": "sprint_summary"}, {"repo_full": "o/r"}]}
    golden("vectorstore_query_similar", {"out": out, "calls": col.calls})


def test_query_similar_sprints_no_repo_and_failures():
    col = FakeCollection(query_result={"ids": [[]]})
    assert _db(col).query_similar_sprints("", "", k=20) == {
        "similar_sprints": [],
        "evidence_citations": [],
        "context_text": "",
    }
    assert col.calls[0][1]["where"] == {"type": "sprint_summary"}
    assert col.calls[0][1]["n_results"] == 60
    failing = _db(FakeCollection(fail=True))
    assert failing.query_similar_sprints("o", "r")["similar_sprints"] == []
    assert failing.get_sprint_evidence("o", "r", "s") == {"issues": [], "prs": [], "commits": []}
    assert failing.query_by_risk("stalled") == []


def test_get_sprint_evidence(golden):
    get_result = {
        "ids": ["1", "2", "3", "4"],
        "metadatas": [
            {"type": "issue", "number": 5, "state": "open"},
            {"type": "pr", "number": 6, "state": "closed", "additions": 3, "url": "https://u/pr"},
            {"type": "commit", "sha": "abc", "author": "al"},
            {"type": "sprint_summary"},
        ],
        "documents": ["x" * 300, None, "commit msg", "summary"],
    }
    col = FakeCollection(get_results=[get_result])
    out = _db(col).get_sprint_evidence("o", "r", "sprint_001")
    golden("vectorstore_evidence", {"out": out, "calls": col.calls})


def test_query_by_risk(golden):
    col = FakeCollection(query_result=_query_result())
    out = _db(col).query_by_risk("stalled issues", owner="o", repo="r", k=3)
    col2 = FakeCollection(query_result={"ids": [[]]})
    _db(col2).query_by_risk("   ")
    golden("vectorstore_query_by_risk", {"out": out, "calls": col.calls, "calls_blank": col2.calls})


def test_ingest_and_purge(tmp_path, repo_data, golden):
    sprints = SprintPreprocessor(repo_data).create_sprints()
    synthetic = [
        {"sprint_id": "synthetic_00000", "repo": "synthetic/repo", "metrics": {}, "risk_label": {}}
    ]
    (tmp_path / "acme_widgets_sprints.json").write_text(json.dumps(sprints))
    (tmp_path / "synthetic_sprints.json").write_text(json.dumps(synthetic))
    (tmp_path / "bad_sprints.json").write_text(json.dumps({"not": "a list"}))
    (tmp_path / "unrelated.json").write_text("[]")
    col = FakeCollection()
    db = _db(col)
    results = db.ingest_all_data(tmp_path)
    assert results == {
        "acme_widgets_sprints.json": 13,
        "bad_sprints.json": 0,
        "synthetic_sprints.json": 1,
    }
    assert db.ingest_sprint_file(tmp_path / "missing.json") == 0
    assert db.get_collection_stats() == {"collection": "sprint_documents", "total_documents": 14}
    assert db.ingest_all_data(tmp_path / "empty_dir_does_not_exist") == {}
    golden("vectorstore_ingest", {"upserted": col.upserted, "calls": col.calls})

    col.get_results = [{"ids": [d["id"] for d in col.upserted]}]
    assert db.purge_all() == {
        "purged": True,
        "collection": "sprint_documents",
        "documents_deleted": 14,
    }
    assert len(col.deleted) == 14
    assert db.purge_all() == {
        "purged": True,
        "collection": "sprint_documents",
        "documents_deleted": 0,
    }
    assert _db(FakeCollection(fail=True)).purge_all() == {"purged": False, "error": "boom"}


def test_batch_upsert_batches():
    col = FakeCollection()
    docs = [{"id": str(i), "content": "c", "metadata": {}} for i in range(450)]
    _db(col)._batch_upsert(docs)
    assert [c[1]["n"] for c in col.calls] == [200, 200, 50]


def test_build_sprint_documents_matches_ingest(repo_data):
    sprint = SprintPreprocessor(repo_data).create_sprints()[0]
    col = FakeCollection()
    assert _db(col)._ingest_single_sprint(sprint) == len(vs.build_sprint_documents(sprint)) == 9
    assert col.upserted == [
        {"id": d["id"], "content": d["content"], "metadata": d["metadata"]}
        for d in vs.build_sprint_documents(sprint)
    ]


def test_cli_ingest_specific_repo(tmp_path, monkeypatch, repo_data, capsys):
    sprints = SprintPreprocessor(repo_data).create_sprints()
    (tmp_path / "acme_widgets_sprints.json").write_text(json.dumps(sprints))
    monkeypatch.setattr(vs, "DATA_DIR", tmp_path)
    col = FakeCollection(query_result={"ids": [[]]})
    args = vs._build_parser().parse_args(["--org", "acme", "--repo", "widgets", "--query-test"])
    assert vs._run_ingest(args, db_factory=lambda _path=None: _db(col)) == 0
    out = capsys.readouterr().out
    assert "Documents added: 13" in out
    assert "Similar sprints found: 0" in out
    missing = vs._build_parser().parse_args(["--org", "nope", "--repo", "x"])
    assert vs._run_ingest(missing, db_factory=lambda _path=None: _db(FakeCollection())) == 1


def test_cli_purge_requires_confirmation(monkeypatch, capsys):
    col = FakeCollection(get_results=[{"ids": ["a", "b"]}])
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    assert vs._run_purge(db_factory=lambda _path=None: _db(col)) == 0
    assert col.deleted == []
    monkeypatch.setattr("builtins.input", lambda _prompt: "PURGE")
    assert vs._run_purge(db_factory=lambda _path=None: _db(col)) == 0
    assert col.deleted == ["a", "b"]
    assert "Documents deleted: 2" in capsys.readouterr().out


def test_cli_data_dir_and_db_path_options(tmp_path, repo_data, capsys):
    """``--data-dir``/``--db-path`` route reads and the store away from the project dirs."""
    sprints = SprintPreprocessor(repo_data).create_sprints()
    (tmp_path / "acme_widgets_sprints.json").write_text(json.dumps(sprints))
    col = FakeCollection(query_result={"ids": [[]]})
    seen_paths: list = []

    def factory(path=None):
        seen_paths.append(path)
        return _db(col)

    argv = ["--data-dir", str(tmp_path), "--db-path", str(tmp_path / "db")]
    assert vs._run_ingest(vs._build_parser().parse_args(argv), db_factory=factory) == 0
    assert seen_paths == [str(tmp_path / "db")]
    assert "Total documents: 13" in capsys.readouterr().out
    defaults = vs._build_parser().parse_args([])
    assert (defaults.data_dir, defaults.db_path, defaults.query, defaults.k) == (
        None,
        None,
        None,
        5,
    )


def test_cli_query_prints_ranked_hits(capsys):
    col = FakeCollection(
        query_result={
            "ids": [["d1"]],
            "distances": [[0.25]],
            "metadatas": [[{"type": "commit", "repo_full": "acme/widgets", "sprint_id": "s1"}]],
            "documents": [["Commit abc: fix flaky test\nmore"]],
        }
    )
    args = vs._build_parser().parse_args(["--query", "flaky", "--org", "acme", "--repo", "widgets"])
    assert vs._run_query(args, db_factory=lambda _path=None: _db(col)) == 0
    out = capsys.readouterr().out
    assert "1. [commit] acme/widgets s1  similarity=0.750" in out
    assert "Commit abc: fix flaky test" in out
    assert col.calls[-1] == (
        "query",
        {"query_texts": ["flaky"], "n_results": 5, "where": {"repo_full": "acme/widgets"}},
    )
    empty = FakeCollection(query_result={"ids": [[]]})
    assert vs._run_query(args, db_factory=lambda _path=None: _db(empty)) == 1
    assert _db(FakeCollection(fail=True)).search("x") == []
