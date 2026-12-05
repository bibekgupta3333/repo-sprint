"""Local git repository scraper — extracts commits and diffs from a cloned repo.

Produces the same data structures as GitHubScraper so that downstream
SprintPreprocessor / ChromaFormatter / FeatureExtractor work unchanged.

Usage:
    scraper = LocalGitScraper("/path/to/repos/go")
    commits = scraper.get_commits(since="2026-03-01", until="2026-03-24")
    diff    = scraper.get_commit_diff("abc1234")
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from sprint_common.ingest.shared import BASE_EXT_TO_LANG, split_patches

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
#  Language detection (GitHubScraper's table plus Assembly)                   #
# --------------------------------------------------------------------------- #

_EXT_TO_LANG = {**BASE_EXT_TO_LANG, ".s": "Assembly"}


def _lang_from_filename(filename: str) -> str:
    """Map file extension to language label."""
    ext = os.path.splitext(filename)[1].lower()
    return _EXT_TO_LANG.get(ext, "Other")


# --------------------------------------------------------------------------- #
#  Git CLI helpers                                                            #
# --------------------------------------------------------------------------- #


def _run_git(repo_path: str, args: list[str], timeout: int = 120) -> str:
    """Run a git command and return stdout.

    Reads output as bytes and decodes with ``errors='replace'`` so that
    binary content in patches (images, test fixtures) doesn't crash.

    Raises ``subprocess.CalledProcessError`` on non-zero exit.
    """
    cmd = ["git", "-C", repo_path, *args]
    result = subprocess.run(cmd, capture_output=True, timeout=timeout)
    stdout = result.stdout.decode("utf-8", errors="replace")
    stderr = result.stderr.decode("utf-8", errors="replace")
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, stdout, stderr)
    return stdout


# --------------------------------------------------------------------------- #
#  Commit log separators — unique delimiters so that multi-line commit        #
#  messages don't break the parser.                                           #
# --------------------------------------------------------------------------- #

_FIELD_SEP = "†"  # separates fields within a record
_RECORD_SEP = "‡‡‡END‡‡‡"  # separates records
_BODY_SEP = "‡‡‡BODY‡‡‡"  # separates commit body from header fields

_LOG_FORMAT = (
    _FIELD_SEP.join(
        [
            "%H",  # full SHA
            "%h",  # short SHA
            "%s",  # subject (first line of message)
            "%an",  # author name
            "%ae",  # author email
            "%aI",  # author date ISO 8601
        ]
    )
    + _BODY_SEP
    + "%b"
    + _RECORD_SEP
)

# Separator for batch diff extraction via `git log --numstat`
_BATCH_COMMIT_SEP = "‡‡‡COMMIT‡‡‡"

_GIT_STATUS_TO_API = {
    "A": "added",
    "D": "removed",
    "M": "modified",
    "R": "renamed",
    "C": "copied",
    "T": "changed",
}

# Commit-trailer patterns (Gerrit / Go-style CLs).
_CHANGE_ID_RE = re.compile(r"Change-Id:\s+(\S+)")
_REVIEWED_ON_RE = re.compile(r"Reviewed-on:\s+(https?://\S+)")
_CL_NUMBER_RE = re.compile(r"/\+/(\d+)")
_REVIEWED_BY_RE = re.compile(r"Reviewed-by:\s+(.+?)\s*<(.+?)>")
_SUBJECT_PREFIX_RE = re.compile(r"^([\w/]+):")
_PR_ISSUE_REF_RE = re.compile(r"(?:Fixes|Updates|Closes|Resolves)\s+#(\d+)")
_FIXES_RE = re.compile(r"Fixes\s+#(\d+)")
_OPEN_REF_RE = re.compile(r"(?:Updates|Closes|Resolves)\s+#(\d+)")
# GitHub-style PR references in a commit subject: merge commits and squash merges.
_GITHUB_PR_SUBJECT_RE = re.compile(r"^Merge pull request #(\d+)|\(#(\d+)\)\s*$")
_SHORTLOG_RE = re.compile(r"(\d+)\t(.+?)\s+<(.+?)>")


# --------------------------------------------------------------------------- #
#  Pure parsers                                                               #
# --------------------------------------------------------------------------- #


def _git_status_to_api(code: str) -> str:
    """Map git diff-tree status code to GitHub API status string."""
    return _GIT_STATUS_TO_API.get(code[0].upper(), "modified")


def _normalise_remote_url(remote_url: str, owner: str, repo: str) -> str:
    """Turn an ``origin`` URL (SSH or HTTPS) into a browsable GitHub URL."""
    html_url = remote_url or f"https://github.com/{owner}/{repo}"
    if html_url.startswith("git@github.com:"):
        html_url = html_url.replace("git@github.com:", "https://github.com/")
    if html_url.endswith(".git"):
        html_url = html_url[:-4]
    return html_url


def _parse_log_output(raw: str) -> list[dict]:
    """Parse ``git log`` output produced with ``_LOG_FORMAT``."""
    commits = []
    for record in raw.split(_RECORD_SEP):
        record = record.strip()
        if not record:
            continue

        header_part, _, body = record.partition(_BODY_SEP)
        parts = header_part.split(_FIELD_SEP)
        if len(parts) < 6:
            continue

        full_sha, short_sha, message, author_name, _email, date_str = (p.strip() for p in parts[:6])
        commits.append(
            {
                "sha": short_sha or full_sha[:7],
                "sha_full": full_sha,
                "message": message[:200],
                "author": {"login": author_name, "url": ""},
                "created_at": date_str,
                "url": "",
                "body": body.strip(),
                "diff": None,
            }
        )
    return commits


def _parse_name_status(raw: str) -> dict[str, str]:
    """Parse ``diff-tree --name-status`` output into ``{filename: api_status}``."""
    status_map: dict[str, str] = {}
    for line in raw.strip().splitlines():
        if not line.strip():
            continue
        status_parts = line.split("\t", 1)
        if len(status_parts) == 2:
            status_code, fname = status_parts
            status_map[fname] = _git_status_to_api(status_code)
    return status_map


def _parse_numstat_lines(
    numstat_text: str,
    status_map: dict | None = None,
) -> tuple[list[dict], dict[str, int], int, int]:
    """Parse ``--numstat`` output into file_diffs + language breakdown.

    Returns (file_diffs, language_breakdown, total_additions, total_deletions).
    """
    file_diffs: list[dict] = []
    language_breakdown: dict[str, int] = defaultdict(int)
    total_additions = 0
    total_deletions = 0

    for line in numstat_text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        # numstat format: additions\tdeletions\tfilename
        num_parts = line.split("\t")
        if len(num_parts) < 3:
            continue
        add_str, del_str, filename = num_parts[0], num_parts[1], num_parts[2]

        # Binary files show "-" for additions/deletions
        additions = int(add_str) if add_str != "-" else 0
        deletions = int(del_str) if del_str != "-" else 0

        language_breakdown[_lang_from_filename(filename)] += additions + deletions
        total_additions += additions
        total_deletions += deletions

        file_status = status_map.get(filename, "modified") if status_map else "modified"
        file_diffs.append(
            {
                "filename": filename,
                "status": file_status,
                "additions": additions,
                "deletions": deletions,
                "changes": additions + deletions,
                "patch": "",
            }
        )

    return file_diffs, dict(language_breakdown), total_additions, total_deletions


def _parse_batch_block(block: str, include_patches: bool) -> dict | None:
    """Parse one ``_BATCH_COMMIT_SEP`` block of ``git log --numstat [-p]`` output.

    Returns a ``CommitDiffData``-compatible dict, or ``None`` for a malformed block.
    """
    lines = block.split("\n")
    meta_parts = lines[0].strip().split(_FIELD_SEP)
    if len(meta_parts) < 4:
        return None
    full_sha, message, author, date_str = (p.strip() for p in meta_parts[:4])

    # numstat lines come first; patch sections start with "diff --git a/... b/..."
    numstat_lines: list[str] = []
    patch_lines: list[str] = []
    in_patch = False
    for line in lines[1:]:
        if in_patch:
            patch_lines.append(line)
            continue
        stripped = line.strip()
        if stripped.startswith("diff --git "):
            in_patch = True
            patch_lines.append(line)
        elif stripped:
            numstat_lines.append(line)

    file_diffs, language_breakdown, total_add, total_del = _parse_numstat_lines(
        "\n".join(numstat_lines)
    )
    if include_patches and patch_lines:
        file_patches = split_patches(patch_lines)
        for fd in file_diffs:
            fd["patch"] = file_patches.get(fd["filename"], "")

    return {
        "sha": full_sha[:7],
        "sha_full": full_sha,
        "message": message[:200],
        "author": author,
        "created_at": date_str,
        "total_additions": total_add,
        "total_deletions": total_del,
        "files_changed": len(file_diffs),
        "file_diffs": file_diffs,
        "language_breakdown": dict(language_breakdown),
    }


def _pr_from_commit(commit: dict, body: str, change_id: str) -> dict:
    """Build a PR/CL-like record from one commit carrying a ``Change-Id`` trailer."""
    review_match = _REVIEWED_ON_RE.search(body)
    review_url = review_match.group(1) if review_match else ""
    cl_match = _CL_NUMBER_RE.search(review_url)
    cl_number = int(cl_match.group(1)) if cl_match else 0

    subject = commit.get("message", "")
    prefix_match = _SUBJECT_PREFIX_RE.match(subject)  # e.g. "net/http:"
    labels = [prefix_match.group(1)] if prefix_match else []
    created = commit.get("created_at", "")

    pr_data = {
        "number": cl_number,
        "title": subject[:200],
        "state": "merged",  # On main branch = merged
        "created_at": created,
        "updated_at": created,
        "merged_at": created,
        "closed_at": created,
        "author": commit.get("author", {"login": "", "url": ""}),
        "url": review_url,
        "labels": labels,
        "body": body.split("Change-Id:")[0].strip(),
        "additions": 0,
        "deletions": 0,
        "commits": [{"sha": commit.get("sha", ""), "message": subject[:200]}],
        "file_diffs": [],
        "reviewers": [
            {"login": name.strip(), "email": email} for name, email in _REVIEWED_BY_RE.findall(body)
        ],
        "change_id": change_id,
        "auto_submit": "Auto-Submit:" in body,
        "ci_passed": "LUCI-TryBot-Result:" in body,
        "related_issues": [int(n) for n in _PR_ISSUE_REF_RE.findall(body)],
    }

    diff = commit.get("diff")
    if diff:
        pr_data["additions"] = diff.get("total_additions", 0)
        pr_data["deletions"] = diff.get("total_deletions", 0)
        pr_data["file_diffs"] = diff.get("file_diffs", [])
    return pr_data


def _github_base_url(owner: str | None, repo: str | None, remote_url: str = "") -> str:
    """Browsable URL of ``owner/repo`` (falls back to the ``origin`` remote, else ``""``)."""
    if owner and repo:
        return f"https://github.com/{owner}/{repo}"
    if remote_url:
        return _normalise_remote_url(remote_url, "", "")
    return ""


def _github_pr_from_commit(commit: dict, number: int, repo_url: str) -> dict:
    """PR-like record for a GitHub merge / squash-merge commit (``#N`` in the subject).

    Only the merge itself is visible locally, so created/merged/closed all use
    the commit date and the title is the merge body's first line when present.
    """
    subject = commit.get("message", "")
    body = commit.get("body", "")
    title = body.splitlines()[0].strip() if subject.startswith("Merge pull request") else ""
    created = commit.get("created_at", "")
    pr_data = {
        "number": number,
        "title": (title or subject)[:200],
        "state": "merged",
        "created_at": created,
        "updated_at": created,
        "merged_at": created,
        "closed_at": created,
        "author": commit.get("author", {"login": "", "url": ""}),
        "url": f"{repo_url}/pull/{number}" if repo_url else "",
        "labels": [],
        "body": body,
        "additions": 0,
        "deletions": 0,
        "commits": [{"sha": commit.get("sha", ""), "message": subject[:200]}],
        "file_diffs": [],
        "reviewers": [],
        "related_issues": [int(n) for n in _PR_ISSUE_REF_RE.findall(body)],
    }
    diff = commit.get("diff")
    if diff:
        pr_data["additions"] = diff.get("total_additions", 0)
        pr_data["deletions"] = diff.get("total_deletions", 0)
        pr_data["file_diffs"] = diff.get("file_diffs", [])
    return pr_data


def _issue_stub(num: int, commit: dict, closed: bool, issues_base: str = "") -> dict:
    """Issue-like record for an issue referenced from a commit body."""
    created = commit.get("created_at", "")
    return {
        "number": num,
        "title": f"Issue #{num}",
        "state": "closed" if closed else "open",
        "created_at": created,
        "updated_at": created,
        "closed_at": created if closed else None,
        "author": commit.get("author", {"login": "", "url": ""}),
        "url": f"{issues_base}/{num}" if issues_base else "",
        "labels": [],
        "body": "",
        "related_prs": [],
    }


# --------------------------------------------------------------------------- #
#  LocalGitScraper                                                            #
# --------------------------------------------------------------------------- #


class LocalGitScraper:
    """Extract commits and code diffs from a local git clone.

    Designed as a drop-in replacement for the *commit* and *diff* portions of
    ``GitHubScraper`` / ``Scraper``.  Issues and PRs must still come from the
    GitHub API (see hybrid ingestion in ``sprint_cli.ingest_local``).
    """

    def __init__(self, repo_path: str):
        self.repo_path = str(Path(repo_path).resolve())
        if not Path(self.repo_path, ".git").exists():
            raise FileNotFoundError(f"Not a git repository: {self.repo_path}")

    def _git(self, args: list[str], timeout: int = 120) -> str:
        return _run_git(self.repo_path, args, timeout=timeout)

    # ------------------------------------------------------------------ #
    #  Repository metadata                                                #
    # ------------------------------------------------------------------ #

    def get_repo_info(self, owner: str, repo: str) -> dict:
        """Return basic repository metadata derived from the local clone.

        Fields that only exist in the GitHub API (stars, forks, description)
        are set to sensible defaults so that the ``RepoData`` schema is valid.
        """
        language = self._detect_primary_language()

        return {
            "owner": owner,
            "name": repo,
            "url": _normalise_remote_url(self._origin_url(), owner, repo),
            "stars": 0,
            "forks": 0,
            "language": language,
            "description": "",
        }

    # ------------------------------------------------------------------ #
    #  Commits                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _range_args(since: str | None, until: str | None, limit: int | None = None) -> list[str]:
        args = []
        if since:
            args.append(f"--since={since}")
        if until:
            args.append(f"--until={until}")
        if limit:
            args.append(f"-n{limit}")
        return args

    def get_commits(
        self,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        branch: str = "HEAD",
    ) -> list[dict]:
        """Extract commits via ``git log``.

        Returns a list of dicts matching the ``CommitData`` schema used by
        ``sprint_common.ingest.core.scraper.parse_commit`` (plus ``body``).
        """
        args = ["log", branch, f"--format={_LOG_FORMAT}", *self._range_args(since, until, limit)]
        return _parse_log_output(self._git(args, timeout=300))

    def get_commit_count(
        self,
        since: str | None = None,
        until: str | None = None,
        branch: str = "HEAD",
    ) -> int:
        """Fast commit count without parsing full log."""
        args = ["rev-list", "--count", branch, *self._range_args(since, until)]
        return int(self._git(args).strip())

    # ------------------------------------------------------------------ #
    #  Commit diffs                                                       #
    # ------------------------------------------------------------------ #

    def get_commit_diff(self, sha: str) -> dict | None:
        """Extract detailed diff for a single commit via ``git show``.

        Returns a dict matching the ``CommitDiffData`` schema, or ``None`` if
        the commit cannot be found.
        """
        if not sha:
            return None

        try:
            meta_raw = self._git(
                [
                    "show",
                    sha,
                    f"--format=%H{_FIELD_SEP}%s{_FIELD_SEP}%an{_FIELD_SEP}%aI",
                    "--no-patch",
                ]
            )
            parts = meta_raw.strip().split(_FIELD_SEP)
            if len(parts) < 4:
                return None
            full_sha, message, author, date_str = parts[0], parts[1], parts[2], parts[3]

            numstat_raw = self._git(["show", sha, "--numstat", "--format="])
            status_raw = self._git(["diff-tree", "--no-commit-id", "-r", "--name-status", sha])

            file_diffs, language_breakdown, total_additions, total_deletions = _parse_numstat_lines(
                numstat_raw, _parse_name_status(status_raw)
            )
            return {
                "sha": full_sha[:7],
                "message": message[:200],
                "author": author,
                "created_at": date_str,
                "total_additions": total_additions,
                "total_deletions": total_deletions,
                "files_changed": len(file_diffs),
                "file_diffs": file_diffs,
                "language_breakdown": dict(language_breakdown),
            }
        except Exception as e:
            logger.warning("Could not get diff for %s: %s", sha, e)
            return None

    def get_commit_diffs_batch(
        self,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        branch: str = "HEAD",
        include_patches: bool = True,
        verbose: bool = True,
    ) -> list[dict]:
        """Extract diffs for many commits in a SINGLE git process.

        Uses ``git log --numstat -p`` which outputs commit metadata, per-file
        stats, AND full patch text together.  This replaces N individual
        ``git show`` calls with one command — **100x+ faster** for large repos.

        Args:
            include_patches: If True, include the ``patch`` text per file
                (uses ``-p``).  Set to False for faster runs when patches
                are not needed.

        Returns a list of ``CommitDiffData``-compatible dicts.
        """
        fmt = f"{_BATCH_COMMIT_SEP}%n%H{_FIELD_SEP}%s{_FIELD_SEP}%an{_FIELD_SEP}%aI"
        args = ["log", branch, f"--format={fmt}", "--numstat"]
        if include_patches:
            args.append("-p")
        args.extend(self._range_args(since, until, limit))

        if verbose:
            label = "git log --numstat -p" if include_patches else "git log --numstat"
            print(f"  Extracting diffs in batch via {label} ...")

        raw = self._git(args, timeout=1800)

        diffs: list[dict] = []
        seen: set[str] = set()
        for block in raw.split(_BATCH_COMMIT_SEP):
            block = block.strip()
            if not block:
                continue
            diff = _parse_batch_block(block, include_patches)
            if diff is None or diff["sha"] in seen:
                continue
            seen.add(diff["sha"])
            diffs.append(diff)

        if verbose:
            print(
                f"  Batch extracted {len(diffs)} commit diffs"
                f"{' (with patches)' if include_patches else ''}"
            )
        return diffs

    @staticmethod
    def _split_patches(patch_lines: list[str]) -> dict[str, str]:
        """Split combined patch output into per-file patches (filename → patch text)."""
        return split_patches(patch_lines)

    def get_commit_diff_with_patch(self, sha: str) -> dict | None:
        """Like ``get_commit_diff`` but also includes the ``patch`` text.

        This is slower because it runs ``git show -p`` which can produce
        large output for big commits.
        """
        diff = self.get_commit_diff(sha)
        if diff is None:
            return None

        try:
            patch_raw = self._git(["show", sha, "--format=", "-p"], timeout=30)
            file_patches = split_patches(patch_raw.splitlines())
            for fd in diff["file_diffs"]:
                fd["patch"] = file_patches.get(fd["filename"], "")
        except Exception:
            pass  # file_diffs keep empty patch strings

        return diff

    # ------------------------------------------------------------------ #
    #  Contributor statistics                                             #
    # ------------------------------------------------------------------ #

    def get_contributors(
        self,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict]:
        """Return contributor commit counts via ``git shortlog``."""
        raw = self._git(["shortlog", "-sne", "--all", *self._range_args(since, until)])
        contributors = []
        for line in raw.strip().splitlines():
            m = _SHORTLOG_RE.match(line.strip())  # "  <count>\t<name> <email>"
            if m:
                contributors.append(
                    {"commits": int(m.group(1)), "name": m.group(2), "email": m.group(3)}
                )
        return contributors

    # ------------------------------------------------------------------ #
    #  PRs & Issues from commit trailers (fully offline)                  #
    # ------------------------------------------------------------------ #

    def get_prs_from_commits(
        self, commits: list[dict], owner: str | None = None, repo: str | None = None
    ) -> list[dict]:
        """Extract PR/CL-like objects from commit metadata.

        Gerrit-style trailers (as in golang/go):
        - ``Change-Id`` → unique CL identifier (first commit seen wins)
        - ``Reviewed-on`` → code review URL (acts as PR link)
        - ``Reviewed-by`` → reviewers
        - ``Auto-Submit`` → auto-merge flag
        - ``Fixes/Updates #N`` → linked issues

        GitHub-style subjects (``Merge pull request #N ...`` or ``... (#N)``)
        become merged PRs linked to ``owner/repo`` (or the ``origin`` remote).

        Returns a list of dicts matching the PR schema expected by
        downstream components (Processor, Analyzer, etc.).
        """
        prs: list[dict] = []
        seen_change_ids: set[str] = set()
        seen_pr_numbers: set[int] = set()
        repo_url: str | None = None
        for commit in commits:
            body = commit.get("body", "")
            change_id_match = _CHANGE_ID_RE.search(body) if body else None
            if not change_id_match:
                gh_match = _GITHUB_PR_SUBJECT_RE.search(commit.get("message", ""))
                if not gh_match:
                    continue
                number = int(gh_match.group(1) or gh_match.group(2))
                if number in seen_pr_numbers:
                    continue
                seen_pr_numbers.add(number)
                if repo_url is None:
                    remote = "" if owner and repo else self._origin_url()
                    repo_url = _github_base_url(owner, repo, remote)
                prs.append(_github_pr_from_commit(commit, number, repo_url))
                continue
            change_id = change_id_match.group(1)
            if change_id in seen_change_ids:
                continue
            seen_change_ids.add(change_id)
            prs.append(_pr_from_commit(commit, body, change_id))
        return prs

    def get_issues_from_commits(
        self, commits: list[dict], owner: str | None = None, repo: str | None = None
    ) -> list[dict]:
        """Extract issue references from commit bodies.

        Parses ``Fixes #N`` (closed) and ``Updates/Closes/Resolves #N`` (open)
        patterns to build issue-like objects.  Limited to what git provides —
        no title or body from GitHub, but we get the issue number, state, and
        which commits reference it.  Issue URLs point at ``owner/repo`` on GitHub,
        or at the ``origin`` remote when no owner/repo is given.
        """
        remote = "" if owner and repo else self._origin_url()
        repo_url = _github_base_url(owner, repo, remote)
        issues_base = f"{repo_url}/issues" if repo_url else ""
        issue_map: dict[int, dict] = {}
        for commit in commits:
            body = commit.get("body", "")
            if not body:
                continue
            for pattern, closed in ((_FIXES_RE, True), (_OPEN_REF_RE, False)):
                for m in pattern.finditer(body):
                    num = int(m.group(1))
                    if num not in issue_map:
                        issue_map[num] = _issue_stub(num, commit, closed, issues_base)
                    issue_map[num]["related_prs"].append(commit.get("sha", ""))
        return list(issue_map.values())

    # ------------------------------------------------------------------ #
    #  Full scrape (commits + diffs)                                      #
    # ------------------------------------------------------------------ #

    def scrape(
        self,
        owner: str,
        repo: str,
        fetch_diffs: bool = False,
        since: str | None = None,
        until: str | None = None,
        limit: int | None = None,
        verbose: bool = True,
        skip_local_prs: bool = False,
        skip_local_issues: bool = False,
    ) -> dict:
        """Extract commits and optionally diffs from the local clone.

        Returns the same ``RepoData`` schema as ``GitHubScraper.scrape()``,
        with ``issues`` and ``prs`` populated from commit body trailers
        (Change-Id, Reviewed-on, Reviewed-by, Fixes/Updates #NNN).

        Diffs are extracted in batch using a single ``git log --numstat``
        command instead of spawning a separate process per commit.
        """
        if verbose:
            total = self.get_commit_count(since=since, until=until)
            effective = min(total, limit) if limit else total
            print(f"  Local repo: {self.repo_path}")
            print(
                f"  Commits in range: {total}"
                + (f" (limited to {effective})" if limit and limit < total else "")
            )

        repo_info = self.get_repo_info(owner, repo)

        if verbose:
            print("  Extracting commits via git log ...")
        commits = self.get_commits(since=since, until=until, limit=limit)
        if verbose:
            print(f"  Extracted {len(commits)} commits")

        commit_diffs: list[dict] = []
        if fetch_diffs:
            commit_diffs = self.get_commit_diffs_batch(
                since=since, until=until, limit=limit, verbose=verbose
            )
            diff_by_short: dict[str, dict] = {d["sha"][:7]: d for d in commit_diffs}
            for commit in commits:
                commit["diff"] = diff_by_short.get((commit.get("sha") or "")[:7])
        else:
            for c in commits:
                c["diff"] = None

        prs, issues = self._trailer_prs_and_issues(
            commits, skip_local_prs, skip_local_issues, verbose, owner=owner, repo=repo
        )
        return {
            **repo_info,
            "issues": issues,
            "prs": prs,
            "commits": commits,
            "commit_diffs": commit_diffs,
        }

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                   #
    # ------------------------------------------------------------------ #

    def _trailer_prs_and_issues(
        self,
        commits: list[dict],
        skip_local_prs: bool,
        skip_local_issues: bool,
        verbose: bool,
        owner: str | None = None,
        repo: str | None = None,
    ) -> tuple[list[dict], list[dict]]:
        """PRs/issues from commit trailers, honouring the skip flags."""
        prs: list[dict] = []
        issues: list[dict] = []
        if skip_local_prs and skip_local_issues:
            if verbose:
                print("  Skipping local PR/issue extraction (flags set)")
            return prs, issues

        if verbose:
            print("  Extracting PRs/CLs from commit trailers ...")
        if not skip_local_prs:
            prs = self.get_prs_from_commits(commits, owner=owner, repo=repo)
        if not skip_local_issues:
            issues = self.get_issues_from_commits(commits, owner=owner, repo=repo)
        if verbose:
            print(f"  Found {len(prs)} PRs/CLs, {len(issues)} issue refs")
        return prs, issues

    def _origin_url(self) -> str:
        """``origin`` remote URL, or ``""`` when there is none."""
        try:
            return self._git(["remote", "get-url", "origin"]).strip()
        except Exception:
            return ""

    def _parse_log_output(self, raw: str) -> list[dict]:
        """Parse ``git log`` output produced with ``_LOG_FORMAT``."""
        return _parse_log_output(raw)

    _parse_numstat_lines = staticmethod(_parse_numstat_lines)
    _git_status_to_api = staticmethod(_git_status_to_api)

    def _detect_primary_language(self) -> str:
        """Detect the primary language by sampling tracked file extensions."""
        try:
            raw = self._git(["ls-files", "--cached"], timeout=30)
            counts: dict[str, int] = defaultdict(int)
            for line in raw.splitlines():
                lang = _lang_from_filename(line.strip())
                if lang != "Other":
                    counts[lang] += 1
            if counts:
                return max(counts, key=counts.get)
        except Exception:
            pass
        return ""
