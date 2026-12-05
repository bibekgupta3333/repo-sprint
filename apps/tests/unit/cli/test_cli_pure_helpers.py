"""Characterization tests for the stateless helpers inside the CLI modules."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sprint_cli import ingest, ingest_local, prepare_training_data, run_org_pipeline

# --------------------------------------------------------------- ingest.py


@pytest.mark.parametrize(
    "resolver", [ingest.resolve_commit_time_window, ingest_local.resolve_time_window]
)
def test_time_window_resolution(resolver) -> None:
    assert resolver(None, None, None) == (None, None)
    assert resolver("2026-03-01T00:00:00Z", "2026-03-24T23:59:59+00:00", None) == (
        "2026-03-01T00:00:00Z",
        "2026-03-24T23:59:59Z",
    )
    # naive timestamps are treated as UTC
    assert resolver("2026-03-01T05:00:00", None, None) == ("2026-03-01T05:00:00Z", None)
    since, until = resolver(None, None, 3)
    assert until is None
    parsed = datetime.strptime(since, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert abs((datetime.now(UTC) - parsed) - timedelta(days=3)) < timedelta(minutes=1)


@pytest.mark.parametrize(
    "resolver", [ingest.resolve_commit_time_window, ingest_local.resolve_time_window]
)
@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((None, None, 0), "--days must be a positive integer"),
        (("2026-01-01T00:00:00Z", None, 2), "--days cannot be used together"),
        (("2026-02-01T00:00:00Z", "2026-01-01T00:00:00Z", None), "--since must be earlier"),
    ],
)
def test_time_window_errors(resolver, args, message) -> None:
    with pytest.raises(ValueError, match=message):
        resolver(*args)


def test_extract_language_from_filename() -> None:
    assert ingest.extract_language_from_filename("a/b.PY") == "Python"
    assert ingest.extract_language_from_filename("x.yml") == "YAML"
    assert ingest.extract_language_from_filename("Makefile") == "Other"
    assert ingest.extract_language_from_filename("weird.zzz") == "Other"


def test_commit_in_time_window() -> None:
    since = datetime(2026, 1, 1, tzinfo=UTC)
    until = datetime(2026, 2, 1, tzinfo=UTC)
    f = ingest._commit_in_time_window
    assert f({}, None, None)
    assert f({}, since, until)
    assert f({"created_at": "garbage"}, since, until)
    assert f({"created_at": "2026-01-15T00:00:00Z"}, since, until)
    assert not f({"created_at": "2025-12-31T00:00:00Z"}, since, until)
    assert not f({"created_at": "2026-02-02T00:00:00Z"}, since, until)


def test_commit_sha_for_api() -> None:
    assert ingest._commit_sha_for_api({"sha_full": " abc ", "sha": "a"}) == "abc"
    assert ingest._commit_sha_for_api({"sha": "abc1234"}) == "abc1234"
    assert ingest._commit_sha_for_api({}) == ""


def test_get_commit_diff_shapes_response() -> None:
    class _Resp:
        status_code = 200

        def json(self):
            return {
                "sha": "abcdef0123",
                "commit": {"message": "Fix\n\nbody", "author": {"name": "Ann", "date": "D"}},
                "files": [
                    {"filename": "a.py", "additions": 3, "deletions": 1, "patch": "@@"},
                    {"filename": "b.md", "status": "added", "additions": 2, "changes": 9},
                ],
            }

    class _Session:
        def get(self, url, timeout):
            assert url == "https://api.github.com/repos/o/r/commits/abc"
            return _Resp()

    diff = ingest.get_commit_diff("o", "r", "abc", _Session())
    assert diff == {
        "sha": "abcdef0",
        "message": "Fix",
        "author": "Ann",
        "created_at": "D",
        "total_additions": 5,
        "total_deletions": 1,
        "files_changed": 2,
        "file_diffs": [
            {
                "filename": "a.py",
                "status": "modified",
                "additions": 3,
                "deletions": 1,
                "changes": 4,
                "patch": "@@",
            },
            {
                "filename": "b.md",
                "status": "added",
                "additions": 2,
                "deletions": 0,
                "changes": 9,
                "patch": "",
            },
        ],
        "language_breakdown": {"Python": 4, "Markdown": 2},
    }
    assert ingest.get_commit_diff("o", "r", "", _Session()) is None


def test_enrich_commit_diffs_dedupes_and_attaches(capsys) -> None:
    class _Scraper:
        session = object()

        def get_pull_commits(self, owner, repo, num):
            return [{"sha": "bbbbbbb999", "created_at": "2026-01-02T00:00:00Z"}]

        def get_pull_files(self, owner, repo, num):
            return [{"filename": f"pr{num}.py"}]

    calls: list[str] = []

    def fake_diff(owner, repo, sha, session):
        calls.append(sha)
        return {"sha": sha[:7], "total_additions": 1}

    repo_data = {
        "commits": [
            {"sha": "aaaaaaa", "sha_full": "aaaaaaa111", "created_at": "2026-01-01T00:00:00Z"},
            {"sha": "bbbbbbb", "created_at": "2026-01-02T00:00:00Z"},
        ],
        "prs": [{"number": 1}, {"number": 2}],
    }
    original = ingest.get_commit_diff
    ingest.get_commit_diff = fake_diff
    try:
        ingest._enrich_commit_diffs("o", "r", repo_data, _Scraper(), verbose=False, pr_diff_limit=1)
    finally:
        ingest.get_commit_diff = original
    assert calls == ["aaaaaaa111", "bbbbbbb"]
    assert [d["sha"] for d in repo_data["commit_diffs"]] == ["aaaaaaa", "bbbbbbb"]
    assert repo_data["prs"][0]["file_diffs"] == [{"filename": "pr1.py"}]
    assert repo_data["prs"][1] == {"number": 2, "commits": [], "file_diffs": []}
    assert repo_data["commits"][1]["diff"] == {"sha": "bbbbbbb", "total_additions": 1}
    assert capsys.readouterr().out == ""


# --------------------------------------------------------- ingest_local.py


def _local_repo_data() -> dict:
    return {
        "commits": [
            {"sha": "1111111aaa", "message": "Add thing (#12)"},
            {"sha": "2222222bbb", "message": "Merge pull request #7 from x/y"},
            {"sha": "3333333ccc", "message": "No ref"},
        ],
        "commit_diffs": [
            {
                "sha": "1111111",
                "file_diffs": [{"filename": "a.py"}],
                "total_additions": 4,
                "total_deletions": 2,
            }
        ],
        "prs": [
            {"number": 12, "additions": 0, "deletions": 5},
            {"number": 7},
            {"number": 99},
        ],
    }


def test_build_pr_commit_map() -> None:
    pr_map = ingest_local._build_pr_commit_map(_local_repo_data())
    assert sorted(pr_map) == [7, 12]
    assert pr_map[12]["commits"] == [{"sha": "1111111aaa", "message": "Add thing (#12)"}]
    assert len(pr_map[12]["diffs"]) == 1
    assert pr_map[7]["diffs"] == []


def test_enrich_prs_from_api(capsys) -> None:
    data = _local_repo_data()
    ingest_local._enrich_prs_from_api("o", "r", data, api_scraper=None, verbose=True)
    pr12, pr7, pr99 = data["prs"]
    assert pr12["file_diffs"] == [{"filename": "a.py"}]
    assert (pr12["additions"], pr12["deletions"]) == (4, 5)
    assert pr7["file_diffs"] == [] and pr7["additions"] == 0 and pr7["deletions"] == 0
    assert pr99 == {"number": 99, "commits": [], "file_diffs": []}
    assert capsys.readouterr().out == "\n  PR enrichment (local only): 2 matched, 1 unmatched\n"


def test_print_code_summary(capsys) -> None:
    ingest_local._print_code_summary(
        {
            "commit_diffs": [
                {
                    "total_additions": 1000,
                    "total_deletions": 3,
                    "files_changed": 2,
                    "language_breakdown": {"Go": 5, "Python": 9},
                }
            ]
        }
    )
    assert capsys.readouterr().out == (
        "\n" + "=" * 60 + "\nCode-Change Summary\n" + "=" * 60 + "\n"
        "  Commits with diffs: 1\n"
        "  Total additions:    +1,000\n"
        "  Total deletions:    -3\n"
        "  Total files changed: 2\n"
        "  Top languages: {'Python': 9, 'Go': 5}\n"
    )


# ------------------------------------------------------ run_org_pipeline.py


@pytest.mark.parametrize(
    ("link", "org"),
    [
        ("https://github.com/Mintplex-Labs", "Mintplex-Labs"),
        ("https://www.github.com/orgs/acme/", "acme"),
        ("acme.git", "acme"),
        ("/acme/", "acme"),
    ],
)
def test_parse_org_name(link: str, org: str) -> None:
    assert run_org_pipeline.parse_org_name(link) == org


@pytest.mark.parametrize(
    "link", ["https://gitlab.com/acme", "https://github.com/", "https://github.com/orgs", ""]
)
def test_parse_org_name_errors(link: str) -> None:
    with pytest.raises(ValueError):
        run_org_pipeline.parse_org_name(link)


def test_dedupe_repo_names() -> None:
    assert run_org_pipeline.dedupe_repo_names(["a", " B ", "", "b", "A"]) == (
        ["a", "B"],
        ["b", "A"],
    )


def test_fetch_top_repos_pages_and_filters(monkeypatch) -> None:
    pages = {
        1: [{"name": "x", "fork": True}, {"name": "y"}, {"name": None}, {"name": "Y"}],
        2: [{"name": "z"}, {"name": "w"}],
    }
    seen_urls: list[str] = []

    def fake_get(url, token):
        seen_urls.append(url)
        page = int(url.rsplit("page=", 1)[1])
        return pages.get(page, [])

    monkeypatch.setattr(run_org_pipeline, "_github_api_get", fake_get)
    assert run_org_pipeline.fetch_top_repos("my org", 2, False, None) == ["y", "z"]
    assert seen_urls[0] == (
        "https://api.github.com/orgs/my%20org/repos?type=all&sort=updated&per_page=100&page=1"
    )
    with pytest.raises(ValueError, match="Found only 4 repos"):
        run_org_pipeline.fetch_top_repos("o", 5, True, None)


# ------------------------------------------------- prepare_training_data.py


def _examples() -> tuple[list[dict], list[dict]]:
    real = [
        {"sprint_id": f"r{i}", "label": int(i % 3 == 0), "source": "real", "features": {}}
        for i in range(20)
    ]
    syn = [
        {"sprint_id": f"s{i}", "label": int(i % 2 == 0), "source": "synthetic", "features": {}}
        for i in range(30)
    ]
    return real, syn


def _ids(parts) -> list[list[str]]:
    return [[e["sprint_id"] for e in part] for part in parts]


def test_stratified_split_is_seed_stable() -> None:
    real, syn = _examples()
    random.seed(7)
    assert _ids(prepare_training_data.stratified_split(real)) == [
        ["r10", "r5", "r12", "r11", "r2", "r16", "r4", "r0", "r18", "r17", "r15", "r7", "r19"],
        ["r13", "r9"],
        ["r8", "r14", "r1", "r3", "r6"],
    ]
    random.seed(7)
    train, val, test = _ids(prepare_training_data.build_h3(real, syn))
    assert train[:6] == ["s26", "s7", "r4", "s5", "r10", "s0"] and len(train) == 43
    assert (val, test) == (["r13", "r9"], ["r8", "r14", "r1", "r3", "r6"])
    random.seed(7)
    train, val, test = _ids(prepare_training_data.build_syn_only(real, syn))
    assert train[:4] == ["s13", "s0", "s14", "s11"] and len(train) == 24
    assert all(i.startswith("r") for i in val + test)


def test_load_real_sprints_from_file(tmp_path: Path) -> None:
    path = tmp_path / "acme_repo_sprints.json"
    path.write_text(
        json.dumps(
            [
                {
                    "sprint_id": "s1",
                    "metrics": {"total_commits": 3},
                    "risk_label": {"is_at_risk": True, "risk_score": 0.7},
                },
                {"sprint_id": "s2", "repo": "x/y"},
            ]
        )
    )
    assert prepare_training_data.load_real_sprints(str(path)) == [
        {
            "sprint_id": "s1",
            "repo": "acme_repo",
            "features": {"total_commits": 3},
            "label": 1,
            "risk_score": 0.7,
            "source": "real",
        },
        {
            "sprint_id": "s2",
            "repo": "x/y",
            "features": {},
            "label": 0,
            "risk_score": 0,
            "source": "real",
        },
    ]


def test_load_or_generate_synthetic_reads_existing(tmp_path: Path) -> None:
    path = tmp_path / "syn.json"
    path.write_text(json.dumps([{"sprint_id": "x", "persona": "p", "risk_label": {}}]))
    out = prepare_training_data.load_or_generate_synthetic(str(path), 5, "auto", 1)
    assert out == [
        {
            "sprint_id": "x",
            "repo": "",
            "features": {},
            "label": 0,
            "risk_score": 0,
            "source": "synthetic",
            "persona": "p",
        }
    ]


def test_save_split_writes_four_files(tmp_path: Path, capsys) -> None:
    prepare_training_data.save_split(str(tmp_path), "cfg", [{"a": 1}], [], [{"b": 2}])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "cfg_all.json",
        "cfg_test.json",
        "cfg_train.json",
        "cfg_val.json",
    ]
    assert json.loads((tmp_path / "cfg_all.json").read_text()) == [{"a": 1}, {"b": 2}]
    assert capsys.readouterr().out == f"  Saved to {tmp_path}/cfg_*.json\n"


def test_ks_test_realism_and_report(capsys) -> None:
    real = [{"features": {"total_commits": v}, "source": "real", "label": 0} for v in range(10)]
    syn = [{"features": {"total_commits": v}, "source": "synthetic", "label": 1} for v in range(10)]
    ks = prepare_training_data.ks_test_realism(real, syn)
    assert len(ks) == 15 and list(ks)[0] == "total_commits"
    assert bool(ks["total_commits"]["similar"]) is True
    prepare_training_data.print_split_report("h3", real, [], syn, ks)
    out = capsys.readouterr().out
    assert "  Config: h3" in out
    assert "    Train: real=10 | at-risk=0.0%" in out
    assert "  KS Realism Test: 15/15 metrics pass (p > 0.05)" in out
