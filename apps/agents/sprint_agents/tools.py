"""
Tool definitions for agent workflows.
Tools represent distinct capabilities that agents can invoke.
Compatible with LangChain's tool_choice and tool_use patterns.

Pure normalisation lives in :mod:`sprint_agents.guardrails` and prompt/parse
logic in :mod:`sprint_agents.llm_prompts`; both are re-exported here so
``sprint_agents.tools.<name>`` keeps working.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from sprint_agents.guardrails import (  # noqa: F401  (re-exported public API)
    _coerce_float,
    _health_status_from_score,
    _normalize_health_status,
    _normalize_issue_numbers,
    _normalize_non_negative_int,
    _normalize_percentage,
    _normalize_string,
    _normalize_string_list,
    _normalize_unit_interval,
    guardrail_state_results,
    normalize_recommendation_item,
    normalize_risk_item,
    normalize_run_metrics,
    normalize_sprint_analysis,
    sanitize_result_payload,
)
from sprint_agents.llm_prompts import (
    build_completion_prompt,
    build_recommendation_prompt,
    build_risk_analysis_prompt,
    parse_completion_response,
    parse_recommendation_response,
    parse_risk_response,
)
from sprint_agents.runtime_paths import chroma_dir, github_cache_dir

logger = logging.getLogger(__name__)

__all__ = [
    "FeatureExtractionTool",
    "GitHubDataTool",
    "LLMInferenceTool",
    "ToolRegistry",
    "VectorStoreTool",
    "bucket_feature_metrics",
    "guardrail_state_results",
    "normalize_recommendation_item",
    "normalize_risk_item",
    "normalize_run_metrics",
    "normalize_sprint_analysis",
    "sanitize_result_payload",
]


# ============================================================================
# GitHub Data Tools
# ============================================================================


def _owner_repo_from_slug(repo_url: str) -> tuple[str, str]:
    """``owner/repo`` from a GitHub URL or slug (``("", "")`` if it has no owner part)."""
    slug = repo_url.replace("https://github.com/", "").replace("http://github.com/", "")
    parts = [p for p in slug.strip("/").split("/") if p]
    if len(parts) >= 2:
        return parts[0], parts[1].removesuffix(".git")
    return "", ""


class GitHubDataTool:
    """Collect issues, PRs and commits for a repository.

    * A local git checkout (a path containing ``.git``) is read with
      :class:`~sprint_common.ingest.core.local_scraper.LocalScraper`; issues/PRs
      come from the GitHub API only when a token is set, otherwise from commit
      trailers (offline mode).
    * A GitHub slug/URL is fetched with the API
      :class:`~sprint_common.ingest.core.scraper.Scraper` only when
      ``GITHUB_TOKEN``/``GH_TOKEN`` is set. Without a token nothing is fetched:
      a warning explains why and the result is empty (``status: skipped``) so the
      pipeline continues on whatever sprint data the caller supplied.

    One collection per repository is cached for the lifetime of the tool, so
    the three ``fetch_*`` calls share a single scrape.
    """

    def __init__(
        self,
        cache_dir: str | None = None,
        token_provider: Callable[[], str | None] | None = None,
    ):
        self.cache_dir = cache_dir or str(github_cache_dir())
        self._token_provider = token_provider
        self._collected: dict[str, dict[str, Any]] = {}

    def _get_cache_key(self, repo_url: str, data_type: str) -> str:
        """Generate cache key from repo URL and data type."""
        key = f"{repo_url}:{data_type}"
        return hashlib.md5(key.encode()).hexdigest()

    def _token(self) -> str | None:
        if self._token_provider is not None:
            return self._token_provider()
        from sprint_common.ingest.shared import github_token

        return github_token()

    def fetch_issues(
        self,
        repo_url: str,
        state: str = "all",
        cache_ttl_hours: int = 6,
    ) -> dict[str, Any]:
        """Fetch issues for a repository (``cache_hit``/``last_updated`` included)."""
        return self._shape(repo_url, "issues", freshness=True)

    def fetch_pull_requests(
        self,
        repo_url: str,
        state: str = "all",
    ) -> dict[str, Any]:
        """Fetch pull requests."""
        return self._shape(repo_url, "pull_requests")

    def fetch_commits(
        self,
        repo_url: str,
        since: str | None = None,
    ) -> dict[str, Any]:
        """Fetch commit history, optionally only commits created at/after ``since``."""
        result = self._shape(repo_url, "commits")
        if since and result["status"] == "success":
            result["commits"] = [
                c for c in result["commits"] if str(c.get("created_at") or "") >= since
            ]
            result["total_count"] = len(result["commits"])
        return result

    def collect(self, repo_url: str) -> dict[str, Any]:
        """Scrape ``repo_url`` once; returns ``status``, ``issues``, ``pull_requests``, ``commits``."""
        if repo_url not in self._collected:
            self._collected[repo_url] = self._collect(repo_url)
        return self._collected[repo_url]

    def _collect(self, repo_url: str) -> dict[str, Any]:
        try:
            if (Path(repo_url).expanduser() / ".git").exists():
                return self._collect_local(Path(repo_url).expanduser())
            return self._collect_remote(repo_url)
        except Exception as e:
            logger.error(f"GitHub data collection for '{repo_url}' failed: {e}")
            return {"status": "error", "error": str(e), **self._empty()}

    def _collect_local(self, path: Path) -> dict[str, Any]:
        from sprint_common.ingest.core.local_scraper import LocalScraper

        offline = not self._token()
        if offline:
            logger.warning(
                f"No GITHUB_TOKEN/GH_TOKEN: reading {path} offline "
                "(commits from git, issues/PRs from commit trailers only)"
            )
        data = LocalScraper(str(path)).ingest(
            owner="local", repo=path.resolve().name, offline=offline, verbose=False
        )
        if not data:
            return {
                "status": "error",
                "error": f"Local git scrape of {path} failed",
                **self._empty(),
            }
        return self._from_repo_data(data)

    def _collect_remote(self, repo_url: str) -> dict[str, Any]:
        owner, repo = _owner_repo_from_slug(repo_url)
        if not owner:
            message = f"'{repo_url}' is neither a local git checkout nor an owner/repo slug"
            logger.warning(f"GitHub fetch skipped: {message}")
            return {"status": "skipped", "message": message, **self._empty()}
        if not self._token():
            message = (
                f"No GITHUB_TOKEN/GH_TOKEN set: skipping GitHub API fetch for {owner}/{repo}. "
                "The analysis uses only the sprint data supplied with the request "
                "(e.g. agent_cli analyze --sprint-file)."
            )
            logger.warning(message)
            return {"status": "skipped", "message": message, **self._empty()}

        from sprint_common.ingest.core.scraper import Scraper

        data = Scraper().ingest(owner, repo)
        if not data:
            return {
                "status": "error",
                "error": f"GitHub repository {owner}/{repo} is unreachable",
                **self._empty(),
            }
        return self._from_repo_data(data)

    @staticmethod
    def _empty() -> dict[str, list]:
        return {"issues": [], "pull_requests": [], "commits": []}

    @staticmethod
    def _from_repo_data(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "success",
            "issues": list(data.get("issues") or []),
            "pull_requests": list(data.get("prs") or []),
            "commits": list(data.get("commits") or []),
        }

    def _shape(self, repo_url: str, result_key: str, freshness: bool = False) -> dict[str, Any]:
        """Shape one slice of :meth:`collect` as the success / error payload agents expect.

        A skipped fetch (no token) is reported as an empty success so the
        pipeline degrades instead of logging errors.
        """
        collected = self.collect(repo_url)
        if collected["status"] == "error":
            return {"status": "error", result_key: [], "error": collected["error"]}
        payload = self._success(result_key, collected[result_key], freshness)
        if collected["status"] == "skipped":
            payload["skipped"] = collected["message"]
        return payload

    @staticmethod
    def _success(result_key: str, items: list, freshness: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": "success",
            result_key: items,
            "total_count": len(items),
        }
        if freshness:
            payload["cache_hit"] = False
            payload["last_updated"] = datetime.now().isoformat()
        return payload


# ============================================================================
# Feature Extraction Tools
# ============================================================================


def bucket_feature_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Group flat FeatureExtractor metrics into the modality buckets agents expect."""
    return {
        "temporal": {
            "days_span": float(metrics.get("days_span", 0)),
            "issue_age_avg": float(metrics.get("issue_age_avg", 0)),
            "pr_age_avg": float(metrics.get("pr_age_avg", 0)),
        },
        "activity": {
            "total_issues": float(metrics.get("total_issues", 0)),
            "total_prs": float(metrics.get("total_prs", 0)),
            "total_commits": float(metrics.get("total_commits", 0)),
            "closed_issues": float(metrics.get("closed_issues", 0)),
            "merged_prs": float(metrics.get("merged_prs", 0)),
            "issue_resolution_rate": float(metrics.get("issue_resolution_rate", 0)),
            "pr_merge_rate": float(metrics.get("pr_merge_rate", 0)),
            "commit_frequency": float(metrics.get("commit_frequency", 0)),
            "code_changes": float(metrics.get("code_changes", 0)),
        },
        "code": {
            "total_code_changes": float(metrics.get("total_code_changes", 0)),
            "avg_pr_size": float(metrics.get("avg_pr_size", 0)),
            "code_concentration": float(metrics.get("code_concentration", 0)),
            "total_additions": float(metrics.get("total_additions", 0)),
            "total_deletions": float(metrics.get("total_deletions", 0)),
            "files_changed": float(metrics.get("files_changed", 0)),
        },
        "risk": {
            "stalled_issues": float(metrics.get("stalled_issues", 0)),
            "unreviewed_prs": float(metrics.get("unreviewed_prs", 0)),
            "abandoned_prs": float(metrics.get("abandoned_prs", 0)),
            "long_open_issues": float(metrics.get("long_open_issues", 0)),
        },
        "team": {
            "unique_authors": float(metrics.get("unique_authors", 0)),
            "author_participation": float(metrics.get("author_participation", 0)),
        },
        "language": metrics.get("language_breakdown", {}),
    }


class FeatureExtractionTool:
    """Extract and compute sprint metrics from raw GitHub data."""

    def compute_temporal_features(
        self,
        issues: list[dict],
        pull_requests: list[dict],
        sprint_start: str,
        sprint_end: str,
    ) -> dict[str, float]:
        """
        Compute time-based sprint metrics (placeholder zeros; used only as a fallback).

        Returns:
            velocity_gap, daily_closure_rate, required_daily_rate, completion_percentage
        """
        return {
            "completion_percentage": 0.0,
            "velocity_gap": 0.0,
            "daily_closure_rate": 0.0,
            "required_daily_rate": 0.0,
            "pr_merge_rate": 0.0,
        }

    def compute_code_complexity_features(
        self,
        commits: list[dict],
    ) -> dict[str, float]:
        """Analyze code changes for churn, complexity, risk."""
        return {
            "code_churn": 0.0,
            "cyclomatic_complexity": 0.0,
            "dependency_additions": 0,
            "breaking_changes": 0,
        }

    def compute_team_sentiment(
        self,
        comments: list[dict],
    ) -> dict[str, float]:
        """Analyze comment sentiment for team morale."""
        return {
            "avg_sentiment": 0.0,
            "negative_comment_ratio": 0.0,
            "engagement_score": 0.0,
        }

    def extract_all_features(
        self,
        github_data: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Master feature extraction coordinating all sub-feature computations.
        Integrates with sprint_common.data.features.FeatureExtractor.
        """
        try:
            # FeatureExtractor in sprint_common.data.features expects repo_data + sprint payload.
            from sprint_common.data.features import FeatureExtractor

            sprint_data = {
                "issues": github_data.get("issues", []),
                "prs": github_data.get("prs", []),
                "commits": github_data.get("commits", []),
                "commit_diffs": github_data.get("commit_diffs", []),
            }

            extractor = FeatureExtractor(repo_data={"name": "runtime_repo"}, sprint=sprint_data)
            return bucket_feature_metrics(extractor.extract_metrics())
        except ImportError:
            logger.warning("FeatureExtractor not available, computing basic features")
            return self._compute_fallback_features(github_data)
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return self._compute_fallback_features(github_data)

    def _compute_fallback_features(self, github_data: dict[str, Any]) -> dict[str, Any]:
        """Fallback feature computation if main extractor unavailable."""
        issues = github_data.get("issues", [])
        prs = github_data.get("prs", [])
        commits = github_data.get("commits", [])

        return {
            "temporal": self.compute_temporal_features(
                issues,
                prs,
                github_data.get("sprint_start", ""),
                github_data.get("sprint_end", ""),
            ),
            "code": self.compute_code_complexity_features(commits),
            "sentiment": self.compute_team_sentiment([]),
        }


# ============================================================================
# Vector Store Tools (ChromaDB)
# ============================================================================


def _format_similarity_results(results: Any, k: int) -> tuple[list[dict], list[float]]:
    """Turn a ChromaDB query result into (similar_sprints, scores)."""
    similar_sprints: list[dict] = []
    scores: list[float] = []

    if results and results.get("ids") and len(results["ids"]) > 0:
        for sprint_id, distance, metadata in zip(
            results["ids"][0],
            results.get("distances", [[]])[0],
            results.get("metadatas", [[]])[0] if results.get("metadatas") else [{}] * k,
            strict=False,
        ):
            # Convert distance to similarity (cosine: 0=identical, 1=opposite)
            similarity = 1 - distance if distance else 0
            similar_sprints.append(
                {"sprint_id": sprint_id, "similarity_score": similarity, **metadata}
            )
            scores.append(similarity)

    return similar_sprints, scores


class VectorStoreTool:
    """Store and retrieve sprint embeddings for RAG.

    The store (``<project>/chroma_db`` by default) is opened lazily on first
    use, so building a :class:`ToolRegistry` never touches ChromaDB; the agent
    pipeline itself retrieves through ``SprintChromaDB``.
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(chroma_dir())
        self.client: Any = None
        self._collection: Any = None
        self._initialized = False

    @property
    def collection(self) -> Any:
        if not self._initialized:
            self._initialize_db()
        return self._collection

    @collection.setter
    def collection(self, value: Any) -> None:
        self._initialized = True
        self._collection = value

    def _initialize_db(self):
        """Initialize or connect to ChromaDB."""
        self._initialized = True
        try:
            import chromadb

            # Handle stale ONNX model cache (Errno 17: File exists)
            self._fix_onnx_cache()
            self.client = chromadb.PersistentClient(path=self.db_path)
            self.collection = self.client.get_or_create_collection(
                name="sprints", metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"ChromaDB initialized at {self.db_path}")
        except ImportError:
            logger.warning("ChromaDB not available")
            self.client = None
            self.collection = None
        except Exception as e:
            logger.warning(f"ChromaDB init failed: {e}")
            self.client = None
            self.collection = None

    @staticmethod
    def _fix_onnx_cache():
        """Fix stale ONNX model cache that causes [Errno 17]."""
        cache_path = os.path.expanduser("~/.cache/chroma/onnx_models/all-MiniLM-L6-v2")
        if os.path.exists(cache_path) and not os.path.isdir(cache_path):
            # It's a file but should be a directory — remove it
            os.remove(cache_path)
            logger.info("Removed stale ONNX cache file")
        elif os.path.isdir(cache_path):
            # Check if directory is corrupt (empty or missing model)
            contents = os.listdir(cache_path)
            if not contents:
                shutil.rmtree(cache_path)
                logger.info("Removed empty ONNX cache directory")

    def upsert_sprint(
        self,
        sprint_id: str,
        embedding: list[float],
        metadata: dict[str, Any],
        text_content: str,
    ) -> dict[str, Any]:
        """Store sprint embedding with metadata."""
        if not self.collection:
            return {"status": "error", "error": "ChromaDB not initialized"}

        try:
            self.collection.upsert(
                ids=[sprint_id],
                embeddings=[embedding],
                metadatas=[metadata],
                documents=[text_content],
            )
            return {
                "status": "success",
                "sprint_id": sprint_id,
                "stored": True,
            }
        except Exception as e:
            logger.error(f"Upsert failed: {e}")
            return {"status": "error", "error": str(e)}

    def find_similar_sprints(
        self,
        query_embedding: list[float],
        k: int = 5,
    ) -> dict[str, Any]:
        """Retrieve top-k similar sprints by embedding similarity."""
        return self._query(
            {"query_embeddings": [query_embedding], "n_results": k},
            k,
            failure_label="Similarity query failed",
        )

    def find_similar_sprints_by_text(
        self,
        query_text: str,
        k: int = 5,
    ) -> dict[str, Any]:
        """Retrieve top-k similar sprints by text query using ChromaDB's local embeddings."""
        # ChromaDB embeds the query text with its local sentence-transformer model.
        return self._query(
            {"query_texts": [query_text], "n_results": k},
            k,
            failure_label="Text-based similarity query failed",
        )

    def _query(self, query_kwargs: dict[str, Any], k: int, failure_label: str) -> dict[str, Any]:
        if not self.collection:
            return {
                "status": "success",
                "similar_sprints": [],
                "scores": [],
            }

        try:
            results = self.collection.query(**query_kwargs)
            similar_sprints, scores = _format_similarity_results(results, k)
            return {
                "status": "success",
                "similar_sprints": similar_sprints,
                "scores": scores,
            }
        except Exception as e:
            logger.error(f"{failure_label}: {e}")
            return {
                "status": "error",
                "similar_sprints": [],
                "error": str(e),
            }

    def retrieve_intervention_history(
        self,
        risk_type: str,
        k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve successful interventions for a risk type."""
        if not self.collection:
            return []

        try:
            # Query for sprints that had this risk type and were resolved
            results = self.collection.get(
                where={"risk_type": risk_type, "resolved": True},
                limit=k,
            )

            interventions = []
            if results and results.get("ids"):
                for metadata in results.get("metadatas", []):
                    if metadata:
                        interventions.append(
                            {
                                "sprint_id": metadata.get("sprint_id"),
                                "risk_type": metadata.get("risk_type"),
                                "intervention": metadata.get("intervention"),
                                "outcome": metadata.get("outcome"),
                                "impact": metadata.get("impact"),
                            }
                        )

            return interventions
        except Exception as e:
            logger.warning(f"Intervention history retrieval failed: {e}")
            return []


# ============================================================================
# LLM Inference Tools
# ============================================================================


class LLMInferenceTool:
    """Run LLM inference with structured prompting."""

    def __init__(self, ollama_client):
        self.ollama_client = ollama_client

    def predict_completion_probability(
        self,
        features: dict[str, float],
        rag_context: dict | None = None,
        system_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Predict sprint completion using LLM reasoning."""
        prompt = build_completion_prompt(features, rag_context)
        response = self.ollama_client.generate(
            prompt=prompt,
            system_prompt=system_prompt,
        )
        return parse_completion_response(response)

    def analyze_risks(
        self,
        features: dict[str, float],
        rag_context: dict | None = None,
    ) -> dict[str, Any]:
        """Identify and rank risks using LLM."""
        prompt = build_risk_analysis_prompt(features, rag_context)
        response = self.ollama_client.generate(prompt=prompt)
        return parse_risk_response(response)

    def generate_recommendations(
        self,
        risks: list[dict],
        rag_context: dict | None = None,
    ) -> dict[str, Any]:
        """Generate interventions based on risks and precedent."""
        prompt = build_recommendation_prompt(risks, rag_context)
        response = self.ollama_client.generate(prompt=prompt)
        return parse_recommendation_response(response)

    # Backward-compatible method aliases (tests and notebooks call these).
    _build_completion_prompt = staticmethod(build_completion_prompt)
    _build_risk_analysis_prompt = staticmethod(build_risk_analysis_prompt)
    _build_recommendation_prompt = staticmethod(build_recommendation_prompt)
    _parse_completion_response = staticmethod(parse_completion_response)
    _parse_risk_response = staticmethod(parse_risk_response)
    _parse_recommendation_response = staticmethod(parse_recommendation_response)


# ============================================================================
# Tool Registry
# ============================================================================


class ToolRegistry:
    """Central registry of all available tools."""

    def __init__(self, ollama_client):
        self.github_tool = GitHubDataTool()
        self.feature_tool = FeatureExtractionTool()
        self.vector_tool = VectorStoreTool()
        self.llm_tool = LLMInferenceTool(ollama_client)

    def get_tool(self, tool_name: str) -> Any:
        """Get tool by name."""
        tools = {
            "github": self.github_tool,
            "features": self.feature_tool,
            "vectors": self.vector_tool,
            "llm": self.llm_tool,
        }
        return tools.get(tool_name)
