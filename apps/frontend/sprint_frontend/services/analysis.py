"""Runs sprint analyses through the orchestrator and records their results."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

from sprint_agents.state import GitHubIssue, OrchestratorState

from ..payloads import seed_features_from_sprint, state_to_result_json
from .history import InferenceHistoryStore
from .orchestrator import OrchestratorService

logger = logging.getLogger(__name__)

MOCK_REPOSITORY = "Mintplex-Labs/anything-llm"


class AnalysisService:
    """Invokes the orchestrator, persists the run and remembers the last result."""

    def __init__(self, orchestrator: OrchestratorService, history: InferenceHistoryStore) -> None:
        self.orchestrator = orchestrator
        self.history = history

    async def run(
        self,
        input_state: OrchestratorState,
        *,
        organization: str,
        repositories: list[str],
        eval_mode: str,
        source: str,
    ) -> dict[str, Any]:
        """Run one analysis and return the ``status/organization/run_id/result`` payload.

        History persistence failures are logged and yield ``run_id: None``.
        """
        result_state = await self.orchestrator.invoke(input_state)
        result_json = state_to_result_json(result_state)

        run_entry: dict[str, Any] | None = None
        try:
            run_entry = self.history.persist(
                organization=organization,
                repositories=repositories,
                eval_mode=eval_mode,
                source=source,
                result_json=result_json,
            )
        except Exception as persist_exc:
            logger.warning("Could not persist org run history: %s", persist_exc)

        self.orchestrator.last_result = result_json
        return {
            "status": "success",
            "organization": organization,
            "run_id": run_entry.get("run_id") if run_entry else None,
            "result": result_json,
        }


# ── input-state builders ────────────────────────────────────────────────────


def build_mock_state(eval_mode: str) -> OrchestratorState:
    """Fixed three-issue demo sprint for ``/api/analyze/mock``."""
    now = datetime.now()
    issues = [
        GitHubIssue(
            number=1,
            title="Fix authentication bug",
            body="Users unable to login with OAuth",
            state="closed",
            labels=["bug", "priority-high"],
            created_at=(now - timedelta(days=5)).isoformat(),
        ),
        GitHubIssue(
            number=2,
            title="Add dark mode support",
            body="UI redesign for dark theme",
            state="open",
            labels=["feature", "ui"],
            created_at=(now - timedelta(days=10)).isoformat(),
        ),
        GitHubIssue(
            number=3,
            title="Optimize database queries",
            body="Performance improvement for slow reports",
            state="open",
            labels=["performance", "backend"],
            created_at=(now - timedelta(days=3)).isoformat(),
        ),
    ]

    return OrchestratorState(
        repositories=[MOCK_REPOSITORY],
        eval_mode=eval_mode,
        github_issues=issues,
        github_prs=[],
        commits=[],
        milestone_data={
            "created_at": (now - timedelta(days=7)).isoformat(),
            "due_on": now.isoformat(),
        },
    )


def select_sprint(sprint_data: Any) -> dict[str, Any]:
    """Accept a single sprint dict or a list of sprints (first one wins)."""
    if isinstance(sprint_data, dict):
        return sprint_data
    if isinstance(sprint_data, list) and sprint_data:
        return sprint_data[0]
    return {}


def build_sprint_state(repository: str, sprint_data: Any, eval_mode: str) -> OrchestratorState:
    """State for a user-supplied sprint JSON payload."""
    sprint = select_sprint(sprint_data)
    now = datetime.now()

    issues = [
        GitHubIssue(
            number=raw_issue.get("number", 0),
            title=raw_issue.get("title", ""),
            body=raw_issue.get("body"),
            state=raw_issue.get("state", "open"),
            labels=raw_issue.get("labels", []),
            created_at=raw_issue.get("created_at"),
            updated_at=raw_issue.get("updated_at"),
        )
        for raw_issue in sprint.get("issues", [])
    ]
    prs = sprint.get("pull_requests", sprint.get("prs", []))
    commits = sprint.get("commits", [])

    start_date = sprint.get("start_date", (now - timedelta(days=14)).isoformat())
    end_date = sprint.get("end_date", now.isoformat())

    return OrchestratorState(
        repositories=[repository],
        sprint_id=sprint.get("sprint_id", "user_sprint"),
        eval_mode=eval_mode,
        github_issues=issues,
        github_prs=prs,
        commits=commits,
        features=seed_features_from_sprint(
            {
                **sprint,
                "start_date": start_date,
                "end_date": end_date,
            }
        ),
        milestone_data={
            "created_at": start_date,
            "due_on": end_date,
        },
    )


def build_query_state(repository: str, query_text: str, eval_mode: str) -> OrchestratorState:
    """State seeded with freeform query text so reasoning agents can use it."""
    now = datetime.now()
    query_issue = GitHubIssue(
        number=0,
        title="User Query Context",
        body=query_text,
        state="open",
        labels=["query_input"],
        created_at=now.isoformat(),
        updated_at=now.isoformat(),
    )

    return OrchestratorState(
        repositories=[repository],
        eval_mode=eval_mode,
        github_issues=[query_issue],
        github_prs=[],
        commits=[],
        milestone_data={
            "created_at": (now - timedelta(days=14)).isoformat(),
            "due_on": now.isoformat(),
            "query_context": query_text,
        },
    )
