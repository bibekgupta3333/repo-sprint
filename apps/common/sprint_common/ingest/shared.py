"""Stateless helpers shared by the GitHub, core and local-git scrapers.

Pure functions only: issue/PR linking, language detection tables, record
normalisation and the raw-JSON writer.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

# PR title/body patterns that link a PR to an issue (GitHub closing keywords).
ISSUE_LINK_PATTERN = re.compile(
    r"(?:close|closes|closed|fix|fixes|fixed|resolve|resolves|resolved)\s+#(\d+)",
    re.IGNORECASE,
)

# ``diff --git a/<old> b/<new>`` header that starts each file in a patch.
_DIFF_HEADER = re.compile(r"^diff --git a/(.+) b/(.+)$")

# Extension -> language label used by ``GitHubScraper``.  ``local_git`` extends
# it with ``.s`` (Assembly); the two tables differ on purpose (see tests).
BASE_EXT_TO_LANG: dict[str, str] = {
    ".py": "Python",
    ".js": "JavaScript",
    ".ts": "TypeScript",
    ".jsx": "JSX",
    ".tsx": "TSX",
    ".go": "Go",
    ".java": "Java",
    ".cpp": "C++",
    ".c": "C",
    ".h": "C Header",
    ".rs": "Rust",
    ".rb": "Ruby",
    ".php": "PHP",
    ".cs": "C#",
    ".swift": "Swift",
    ".kt": "Kotlin",
    ".scala": "Scala",
    ".r": "R",
    ".sql": "SQL",
    ".sh": "Shell",
    ".json": "JSON",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".xml": "XML",
    ".html": "HTML",
    ".css": "CSS",
    ".scss": "SCSS",
    ".md": "Markdown",
    ".txt": "Text",
    ".vim": "Vim",
}


def github_token() -> str | None:
    """Return the GitHub token from ``GITHUB_TOKEN`` or ``GH_TOKEN``, if set."""
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def link_issues_to_pull_requests(issues: list[dict], prs: list[dict]) -> None:
    """Populate ``issue['related_prs']`` from PR closing-keyword references.

    Two passes, O(issues + PRs): scan each PR's title+body once to map
    referenced issue numbers to PR numbers, then look each issue up.  Each
    issue gets the sorted, de-duplicated list of PR numbers that reference it.
    """
    issue_to_prs: dict[int, set[int]] = {}
    for pr in prs:
        text = f"{pr.get('title', '')}\n{pr.get('body') or ''}"
        pr_num = pr["number"]
        for match in ISSUE_LINK_PATTERN.finditer(text):
            issue_to_prs.setdefault(int(match.group(1)), set()).add(pr_num)

    for issue in issues:
        linked = issue_to_prs.get(issue["number"])
        issue["related_prs"] = sorted(linked) if linked else []


def parse_pr_file(item: dict) -> dict:
    """Normalise one entry of GitHub's ``/pulls/{n}/files`` response."""
    return {
        "filename": item.get("filename", ""),
        "status": item.get("status", "modified"),
        "additions": item.get("additions", 0),
        "deletions": item.get("deletions", 0),
        "changes": item.get("changes", item.get("additions", 0) + item.get("deletions", 0)),
        "patch": item.get("patch") or "",
    }


def split_patches(patch_lines: list[str]) -> dict[str, str]:
    """Split combined ``git diff`` output lines into ``{filename: patch_text}``.

    The key is the ``b/`` (new) path of each ``diff --git`` header.  Lines
    before the first header are dropped.
    """
    file_patches: dict[str, str] = {}
    current_file: str | None = None
    current_chunk: list[str] = []

    for line in patch_lines:
        m = _DIFF_HEADER.match(line)
        if m:
            if current_file is not None:
                file_patches[current_file] = "\n".join(current_chunk)
            current_file = m.group(2)
            current_chunk = [line]
        else:
            current_chunk.append(line)

    if current_file is not None:
        file_patches[current_file] = "\n".join(current_chunk)
    return file_patches


def write_repo_json(repo_data: dict, output_dir: str) -> str:
    """Write ``repo_data`` to ``<output_dir>/<owner>_<name>.json`` and return the path."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = f"{output_dir}/{repo_data['owner']}_{repo_data['name']}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(repo_data, f, indent=2)
    return filename
