"""Format sprint data for Chroma ingestion.

Each document type has a pure builder function; ``ChromaFormatter`` composes
them for one sprint.
"""

from __future__ import annotations

from typing import Any, TypedDict


class ChromaDocument(TypedDict):
    """Chroma vector store document."""

    id: str
    content: str
    metadata: dict


MAX_FILES_IN_COMMIT_DOC = 10


# ------------------------------------------------------------------ #
#  Pure document builders                                             #
# ------------------------------------------------------------------ #


def commit_author_label(raw_author: Any) -> str:
    """Display name for a commit author (dict from the API, string, or missing)."""
    if isinstance(raw_author, dict):
        return raw_author.get("login") or raw_author.get("url") or "unknown"
    return raw_author or "unknown"


def build_summary_document(sprint: dict) -> ChromaDocument:
    """Sprint-level summary document (metadata carries every metric)."""
    sprint_id = sprint["sprint_id"]
    repo = sprint["repo"]
    metrics = sprint["metrics"]
    risk_label = sprint.get("risk_label", {})

    content = (
        f"Sprint: {sprint_id}\n"
        f"Repository: {repo}\n"
        f"Period: {sprint['start_date']} to {sprint['end_date']}\n"
        f"Issues: {metrics['total_issues']} (closed: {metrics['closed_issues']})\n"
        f"PRs: {metrics['total_prs']} (merged: {metrics['merged_prs']})\n"
        f"Commits: {metrics['total_commits']}\n"
        f"Code Changes: +{metrics.get('total_additions', 0)} -{metrics.get('total_deletions', 0)} "
        f"across {metrics.get('files_changed', 0)} files"
    )
    return {
        "id": f"{sprint_id}_summary",
        "content": content.strip(),
        "metadata": {
            "sprint_id": sprint_id,
            "repo": repo,
            "type": "sprint_summary",
            "date": sprint["start_date"],
            "risk_score": risk_label.get("risk_score", 0),
            "is_at_risk": risk_label.get("is_at_risk", False),
            **metrics,
        },
    }


def build_issue_document(sprint_id: str, repo: str, issue: dict) -> ChromaDocument:
    """One document per issue."""
    return {
        "id": f"{sprint_id}_issue_{issue['number']}",
        "content": (
            f"Issue #{issue['number']}: {issue['title']}\n\n"
            f"State: {issue['state']}\n"
            f"Labels: {', '.join(issue['labels']) or 'none'}\n\n"
            f"{issue['body']}"
        ),
        "metadata": {
            "sprint_id": sprint_id,
            "repo": repo,
            "type": "issue",
            "issue_number": issue["number"],
            "state": issue["state"],
            "labels": issue["labels"],
            "date": issue["created_at"],
        },
    }


def build_pr_document(sprint_id: str, repo: str, pr: dict) -> ChromaDocument:
    """One document per pull request."""
    return {
        "id": f"{sprint_id}_pr_{pr['number']}",
        "content": (
            f"PR #{pr['number']}: {pr['title']}\n\n"
            f"State: {pr['state']}\n"
            f"Changes: +{pr['additions']} -{pr['deletions']}\n\n"
            f"{pr['body']}"
        ),
        "metadata": {
            "sprint_id": sprint_id,
            "repo": repo,
            "type": "pr",
            "pr_number": pr["number"],
            "state": pr["state"],
            "additions": pr["additions"],
            "deletions": pr["deletions"],
            "date": pr["created_at"],
        },
    }


def _file_summary_text(file_diffs: list) -> str:
    lines = [
        f"- {fd.get('filename', '')} [{fd.get('status', 'modified')}] "
        f"(+{fd.get('additions', 0)} -{fd.get('deletions', 0)})"
        for fd in file_diffs[:MAX_FILES_IN_COMMIT_DOC]
    ]
    return "\n".join(lines) if lines else "- none"


def build_commit_document(sprint_id: str, repo: str, commit: dict) -> ChromaDocument:
    """One document per commit, including a short per-file diff summary."""
    author_label = commit_author_label(commit.get("author"))
    diff = commit.get("diff") or {}
    additions = diff.get("total_additions", 0)
    deletions = diff.get("total_deletions", 0)
    files_changed = diff.get("files_changed", 0)

    content = (
        f"Commit {commit['sha']} by {author_label}\n\n"
        f"{commit['message']}\n\n"
        f"Code Changes: +{additions} -{deletions} across {files_changed} files\n"
        f"Files:\n{_file_summary_text(diff.get('file_diffs') or [])}"
    )
    return {
        "id": f"{sprint_id}_commit_{commit['sha']}",
        "content": content,
        "metadata": {
            "sprint_id": sprint_id,
            "repo": repo,
            "type": "commit",
            "sha": commit["sha"],
            "author": author_label,
            "date": commit["created_at"],
            "has_diff": bool(diff),
            "total_additions": additions,
            "total_deletions": deletions,
            "files_changed": files_changed,
            "file_diffs": diff.get("file_diffs", []),
        },
    }


def build_sprint_documents(sprint: dict) -> list[ChromaDocument]:
    """All flat documents for a sprint: summary, then issues, PRs and commits."""
    sprint_id = sprint["sprint_id"]
    repo = sprint["repo"]
    docs = [build_summary_document(sprint)]
    docs.extend(build_issue_document(sprint_id, repo, i) for i in sprint["issues"])
    docs.extend(build_pr_document(sprint_id, repo, p) for p in sprint["prs"])
    docs.extend(build_commit_document(sprint_id, repo, c) for c in sprint["commits"])
    return docs


# ------------------------------------------------------------------ #
#  Formatter                                                          #
# ------------------------------------------------------------------ #


class ChromaFormatter:
    """Format sprint data for Chroma ingestion."""

    def __init__(self, sprint_data: dict):
        self.sprint = sprint_data

    def format_documents(self) -> list[ChromaDocument]:
        """Format sprint data as Chroma flat documents."""
        return build_sprint_documents(self.sprint)

    def format_documents_by_sprint(self) -> dict:
        """Format sprint data in a sprint-aligned document structure."""
        flat_docs = build_sprint_documents(self.sprint)

        def of_type(doc_type: str) -> list[ChromaDocument]:
            return [d for d in flat_docs if d["metadata"].get("type") == doc_type]

        summaries = of_type("sprint_summary")
        return {
            "sprint_id": self.sprint["sprint_id"],
            "repo": self.sprint["repo"],
            "start_date": self.sprint["start_date"],
            "end_date": self.sprint["end_date"],
            "summary": summaries[0] if summaries else None,
            "issues": of_type("issue"),
            "prs": of_type("pr"),
            "commits": of_type("commit"),
        }
