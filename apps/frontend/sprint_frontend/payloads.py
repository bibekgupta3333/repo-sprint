"""Pure helpers that shape request/response payloads for the web app."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any

from sprint_agents.state import OrchestratorState
from sprint_agents.tools import sanitize_result_payload

from .settings import PIPELINE_OUTPUT_LIMIT

TRUNCATION_PREFIX = "...[truncated; showing latest output]\n"


def extract_org_from_repo(repo_ref: str) -> str:
    """Return the organisation part of ``owner/repo`` or a GitHub URL."""
    value = (repo_ref or "").strip()
    if not value:
        return "unknown-org"

    if "github.com/" in value:
        tail = value.split("github.com/", 1)[1].strip("/")
        if tail:
            org = tail.split("/", 1)[0].strip()
            if org:
                return org

    if "/" in value:
        org = value.split("/", 1)[0].strip()
        return org or "unknown-org"

    return value


def org_slug(org: str) -> str:
    """Filesystem-safe slug for an organisation name."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", org.strip())
    slug = slug.strip("._-")
    return slug or "unknown-org"


def commit_author_key(commit: dict[str, Any]) -> str:
    """Return a hashable author identifier for a commit.

    Commits in the wild carry `author` as either a string ("alice"),
    a dict ({"name": "...", "email": "..."}), or a GitHub-style
    {"login": "..."}.  Handle all three plus `author_login` / `user`
    fallbacks.
    """
    for key in ("author", "author_login", "user", "committer"):
        val = commit.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, dict):
            for sub in ("login", "name", "email"):
                if isinstance(val.get(sub), str) and val[sub].strip():
                    return val[sub].strip()
    return ""


def _item_state(item: Any, default: str = "open") -> str:
    if isinstance(item, dict):
        return (item.get("state") or default).lower()
    return default


def _sprint_duration_days(sprint: dict[str, Any]) -> float:
    """Sprint length (days) from milestone dates; default to 14."""
    duration_days = 14.0
    start = sprint.get("start_date")
    end = sprint.get("end_date")
    try:
        if start and end:
            s = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
            e = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
            duration_days = max(1.0, (e - s).total_seconds() / 86400.0)
    except Exception:
        pass
    return duration_days


def seed_features_from_sprint(sprint: dict[str, Any]) -> dict[str, Any]:
    """Derive the activity/team/code/temporal feature buckets that
    `sprint_analyzer_node` reads, directly from a user-supplied sprint payload.

    Non-local repos skip the data-collector fetch, so without this seeding
    `state.features["activity"]` would stay empty and every sprint would score
    health ~= 34 (critical).  See notebooks/final_experiment.ipynb cell 15.
    """
    issues = sprint.get("issues", []) or []
    prs = sprint.get("pull_requests", sprint.get("prs", [])) or []
    commits = sprint.get("commits", []) or []

    total_issues = len(issues)
    closed_issues = sum(1 for i in issues if _item_state(i) == "closed")
    total_prs = len(prs)
    merged_prs = sum(
        1
        for p in prs
        if isinstance(p, dict)
        and (
            p.get("merged") is True or p.get("merged_at") or _item_state(p) in ("merged", "closed")
        )
    )

    duration_days = _sprint_duration_days(sprint)
    unique_authors = len({commit_author_key(c) for c in commits if isinstance(c, dict)} - {""})

    resolution_rate = closed_issues / total_issues if total_issues else 0.0
    merge_rate = merged_prs / total_prs if total_prs else 0.0
    commit_freq = len(commits) / duration_days

    return {
        "activity": {
            "issue_resolution_rate": float(resolution_rate),
            "pr_merge_rate": float(merge_rate),
            "commit_frequency": float(commit_freq),
            "stalled_issues": float(total_issues - closed_issues),
            "unreviewed_prs": float(total_prs - merged_prs),
        },
        "code": {"code_concentration": 0.0},
        "team": {
            "author_participation": min(1.0, unique_authors / 10.0),
            "unique_authors": unique_authors,
        },
        "temporal": {"sprint_duration_days": duration_days},
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError


def state_to_result_json(result_state: OrchestratorState) -> dict[str, Any]:
    """Serialise an orchestrator state into a sanitised JSON-safe dict."""
    result_dict = result_state.dict()
    return sanitize_result_payload(json.loads(json.dumps(result_dict, default=_json_default)))


def build_result_summary(result_json: dict[str, Any]) -> dict[str, Any]:
    """Headline numbers (health, completion, counts) for a result payload."""
    sanitized = sanitize_result_payload(result_json)
    analysis = sanitized.get("sprint_analysis", {})
    if not isinstance(analysis, dict):
        analysis = {}

    risks = sanitized.get("identified_risks", [])
    recs = sanitized.get("recommendations", [])

    if not isinstance(risks, list):
        risks = []
    if not isinstance(recs, list):
        recs = []

    return {
        "health_score": analysis.get("health_score"),
        "completion_probability": analysis.get("completion_probability"),
        "health_status": analysis.get("health_status"),
        "risk_count": len(risks),
        "recommendation_count": len(recs),
    }


def entry_summary(entry: dict[str, Any]) -> dict[str, Any]:
    """Summary for a stored run: recomputed from its result when possible."""
    result_json = entry.get("result", {})
    if isinstance(result_json, dict):
        return build_result_summary(result_json)
    return entry.get("summary", {})


def run_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    """Run metadata (no full result payload) for history listings."""
    return {
        "run_id": entry.get("run_id"),
        "created_at": entry.get("created_at"),
        "organization": entry.get("organization"),
        "repositories": entry.get("repositories", []),
        "source": entry.get("source"),
        "eval_mode": entry.get("eval_mode"),
        "summary": entry_summary(entry),
    }


def truncate_output(text: str, max_chars: int = PIPELINE_OUTPUT_LIMIT) -> tuple[str, bool]:
    """Keep the last ``max_chars`` characters of ``text``; flag if truncated."""
    if len(text) <= max_chars:
        return text, False
    return TRUNCATION_PREFIX + text[-max_chars:], True


def shape_model_list(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reduce Ollama ``/api/tags`` entries to name/digest/size, sorted by name."""
    model_list = [
        {
            "name": model.get("name", ""),
            "digest": model.get("digest", ""),
            "size": model.get("size", 0),
        }
        for model in models
        if model.get("name", "")
    ]
    model_list.sort(key=lambda x: x["name"])
    return model_list
