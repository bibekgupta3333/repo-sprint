"""
Detailed agent implementations with full integration to existing pipeline.
Each agent is a production-ready node in the LangGraph orchestration.
"""

import logging
import os
from typing import Any

from sprint_agents.llm_config import SYSTEM_PROMPTS, OllamaClient
from sprint_agents.state import (
    OrchestratorState,
    RAGContext,
    Recommendation,
    RiskItem,
)
from sprint_agents.tools import ToolRegistry

logger = logging.getLogger(__name__)


# Minimum cosine-style similarity (1 - distance) of the top retrieved sprint
# below which agents abstain rather than emit a fluent but unsupported label.
# Required by docs/ethics_reflection.md to prevent the system from producing
# confident at-risk explanations on cold-start or low-evidence inputs.
RAG_MIN_SIMILARITY = float(os.environ.get("CK_RAG_MIN_SIMILARITY", "0.35"))


def evidence_is_sufficient(
    state: OrchestratorState,
    min_similarity: float = RAG_MIN_SIMILARITY,
) -> tuple[bool, float]:
    """Return (sufficient, top_similarity) for the current RAG retrieval.

    Insufficient when no RAG context is attached, no similar sprints were
    retrieved, or the top similarity is below ``min_similarity``.
    """
    rag = getattr(state, "rag_context", None)
    if rag is None:
        return False, 0.0
    sims = rag.similar_sprints or []
    if not sims:
        return False, 0.0
    top = max((float(s.get("similarity", 0) or 0) for s in sims), default=0.0)
    return top >= min_similarity, top


def parse_owner_repo(repositories: list[str]) -> tuple[str, str]:
    """Extract owner/repo from the first repository URL or ``owner/repo`` slug."""
    for r in repositories:
        slug = r.replace("https://github.com/", "").strip("/")
        parts = slug.split("/")
        if len(parts) >= 2:
            return parts[0], parts[1]
    return "", ""


def summarize_similar_sprints(
    similar_sprints: list[dict],
    content_chars: int,
    sprint_id_default: str | None = "",
) -> list[dict[str, Any]]:
    """Compact the top-8 retrieved sprints into prompt-ready detail dicts."""
    return [
        {
            "sprint_id": s.get("sprint_id", sprint_id_default),
            "repo": s.get("repo", ""),
            "similarity": s.get("similarity", 0),
            "risk_score": s.get("risk_score", 0),
            "is_at_risk": s.get("is_at_risk", False),
            "content": (s.get("content") or "")[:content_chars],
        }
        for s in similar_sprints[:8]
    ]


def dedupe_by_title(recommendations: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop recommendations whose normalised title is empty or already seen."""
    deduped: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    for rec in recommendations:
        key = str(rec.get("title", "")).strip().lower()
        if not key or key in seen_titles:
            continue
        seen_titles.add(key)
        deduped.append(rec)
    return deduped


def _priority_from_severity(severity: float) -> str:
    if severity >= 0.75:
        return "high"
    if severity >= 0.45:
        return "medium"
    return "low"


def fallback_recommendation_text(risk_type: str) -> tuple[str, str, str, str]:
    """Return deterministic (title, description, action, impact) for a risk type."""
    if risk_type in {"review_bottleneck", "unreviewed_prs", "abandoned_prs"}:
        return (
            "Unblock review pipeline with SLA and reviewer rotation",
            "Review throughput is constraining completion. Create a rotating reviewer schedule, "
            "set a 24-hour first-response SLA for PRs, and prioritize stale review queues.",
            "Assign one triage owner, tag stale PRs older than 48h, and run a daily merge window "
            "until merge-rate stabilizes above target.",
            "Faster PR cycle time and lower spillover risk into next sprint",
        )
    if risk_type in {"velocity_gap", "completion_risk"}:
        return (
            "Re-baseline scope and protect critical path",
            "Current delivery pace is below required velocity. Prioritize must-ship items, defer low-impact scope, "
            "and isolate critical blockers to recover execution momentum.",
            "Run a same-day re-planning session, mark critical-path issues, and enforce daily progress checks "
            "on top-risk work items.",
            "Higher on-time completion probability and clearer sprint commitments",
        )
    if risk_type in {"stalled_blockers", "dependency_risk", "execution_uncertainty"}:
        return (
            "Escalate blockers and dependency owners",
            "Blocking dependencies are likely to amplify downstream delays. Create explicit dependency ownership "
            "and escalation deadlines for unresolved blockers.",
            "Open blocker tickets with named owners, define fallback paths, and schedule a dependency stand-up "
            "for rapid unblocking.",
            "Reduced propagation risk and fewer schedule shocks",
        )
    readable = risk_type.replace("_", " ")
    return (
        f"Mitigate {readable} with targeted intervention",
        f"Detected {readable} requires targeted mitigation. "
        "Apply owner-based follow-through and measurable checkpoints to prevent escalation.",
        "Assign a mitigation owner, define 2-3 concrete actions, and review impact against sprint KPIs daily.",
        "Improved sprint predictability and reduced risk concentration",
    )


class AgentBase:
    """Shared plumbing for pipeline agents: a per-class logger and abstention logging."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)

    def _log_abstention(self, state: OrchestratorState, tag: str, top_sim: float) -> None:
        state.execution_logs.append(f"[{tag}] abstained (top_similarity={top_sim:.2f})")
        self.logger.info(
            f"  ⊘ Abstained: top retrieval similarity "
            f"{top_sim:.2f} below threshold {RAG_MIN_SIMILARITY:.2f}"
        )


# ============================================================================
# Agent Implementations
# ============================================================================


class DataCollectorAgent(AgentBase):
    """
    Fetches GitHub data with caching and error recovery.
    Integrates with sprint_common's LocalScraper.
    """

    def __init__(self, tool_registry: ToolRegistry):
        super().__init__()
        self.github_tool = tool_registry.github_tool

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Execute data collection for all repositories.

        When the caller already supplied sprint data (issues, PRs or commits —
        e.g. a sprint JSON from the UI or ``agent_cli analyze --sprint-file``)
        nothing is fetched: that data *is* the sprint under analysis, and
        merging the repository's latest activity into it would distort it.
        """
        if state.github_issues or state.github_prs or state.commits:
            state.execution_logs.append(
                f"[data_collector] Using supplied sprint data: {len(state.github_issues)} issues, "
                f"{len(state.github_prs)} PRs, {len(state.commits)} commits"
            )
            self.logger.info("  ✓ Using supplied sprint data; GitHub fetch not needed")
            return state

        self.logger.info(f"Collecting data for {len(state.repositories)} repositories...")

        for repo_url in state.repositories:
            try:
                issues_result = self._collect(
                    state.github_issues, self.github_tool.fetch_issues(repo_url), "issues", "Issues"
                )
                self._collect(
                    state.github_prs,
                    self.github_tool.fetch_pull_requests(repo_url),
                    "pull_requests",
                    "PRs",
                )
                self._collect(
                    state.commits, self.github_tool.fetch_commits(repo_url), "commits", "Commits"
                )
                if issues_result.get("skipped"):
                    state.execution_logs.append(f"[data_collector] {issues_result['skipped']}")

                # Track cache hits
                if issues_result.get("cache_hit"):
                    state.cache_hits += 1
                else:
                    state.cache_misses += 1

            except Exception as e:
                state.errors.append(f"Data collection for {repo_url} failed: {str(e)}")
                self.logger.error(f"Error collecting {repo_url}: {e}")

        # Summary
        state.execution_logs.append(
            f"[data_collector] Collected {len(state.github_issues)} issues, "
            f"{len(state.github_prs)} PRs, {len(state.commits)} commits"
        )

        return state

    def _collect(
        self, target: list, result: dict[str, Any], result_key: str, label: str
    ) -> dict[str, Any]:
        """Extend ``target`` with a successful fetch result, or log the failure."""
        if result["status"] == "success":
            target.extend(result.get(result_key, []))
            self.logger.info(f"  ✓ {label}: {result['total_count']}")
        else:
            self.logger.warning(f"  ✗ {label} fetch failed: {result.get('error')}")
        return result


class FeatureEngineerAgent(AgentBase):
    """
    Computes sprint metrics from raw GitHub data.
    Integrates with sprint_common.data.features.FeatureExtractor.
    """

    def __init__(self, tool_registry: ToolRegistry):
        super().__init__()
        self.feature_tool = tool_registry.feature_tool

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Execute feature engineering."""
        try:
            self.logger.info("Engineering features from raw data...")

            # Aggregate GitHub data
            github_data = {
                "issues": [i.dict() if hasattr(i, "dict") else i for i in state.github_issues],
                "prs": state.github_prs,
                "commits": state.commits,
                "sprint_start": state.milestone_data.get("created_at", ""),
                "sprint_end": state.milestone_data.get("due_on", ""),
            }

            # Extract features using actual pipeline
            features = self.feature_tool.extract_all_features(github_data)
            state.features = features

            # Flatten features for ML models
            state.feature_vector = self._flatten_features(features)

            self.logger.info(f"  ✓ Computed {len(state.feature_vector)} features")
            state.execution_logs.append(
                f"[feature_engineer] Extracted {len(state.feature_vector)} features"
            )

        except Exception as e:
            state.errors.append(f"Feature engineering failed: {str(e)}")
            self.logger.error(f"Feature engineering error: {e}")

        return state

    def _flatten_features(self, features: dict) -> list[float]:
        """Flatten nested feature dict into vector."""
        vector = []
        for category_name in sorted(features.keys()):
            category = features[category_name]
            if isinstance(category, dict):
                for value in sorted(category.values()):
                    if isinstance(value, (int, float)):
                        vector.append(float(value))
        return vector


class EmbeddingAgent(AgentBase):
    """
    Retrieves similar historical sprints from ChromaDB for RAG context.
    Uses SprintChromaDB with local embeddings (all-MiniLM-L6-v2, no Ollama).
    Populates state.rag_context with full documents and citation URLs.
    """

    def __init__(self, tool_registry: ToolRegistry, ollama_client: OllamaClient | None = None):
        super().__init__()
        self.vector_tool = tool_registry.vector_tool
        self._chroma: Any | None = None

    def _get_chroma(self):
        """Lazy-init SprintChromaDB."""
        if self._chroma is None:
            from sprint_common.vectorstore import SprintChromaDB

            self._chroma = SprintChromaDB()
        return self._chroma

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Execute RAG retrieval against ChromaDB sprint collection."""
        try:
            self.logger.info("Retrieving similar sprints from ChromaDB...")
            chroma = self._get_chroma()

            # Determine owner/repo from first repository in state
            owner, repo = self._parse_owner_repo(state)

            # Query ChromaDB with current sprint features
            features = state.features if isinstance(state.features, dict) else None
            rag_result = chroma.query_similar_sprints(
                owner=owner, repo=repo, sprint_id=state.sprint_id, features=features, k=8
            )
            # GitHub slugs are case-insensitive but Chroma's repo filter is not, and
            # ingested sprints store the slug as written in the data (usually lower case).
            if not rag_result.get("similar_sprints") and f"{owner}/{repo}" != (
                f"{owner}/{repo}".lower()
            ):
                rag_result = chroma.query_similar_sprints(
                    owner=owner.lower(),
                    repo=repo.lower(),
                    sprint_id=state.sprint_id,
                    features=features,
                    k=8,
                )

            # Populate state with RAG context
            similar = rag_result.get("similar_sprints", [])
            state.similar_sprint_ids = [
                s.get("sprint_id", "") for s in similar if s.get("sprint_id")
            ]
            state.evidence_citations = rag_result.get("evidence_citations", [])

            state.rag_context = RAGContext(
                similar_sprints=similar,
                evidence_citations=rag_result.get("evidence_citations", []),
            )

            # Store formatted context text for downstream LLM prompt injection
            state.vector_embeddings["rag_context_text"] = [
                float(len(rag_result.get("context_text", "")))
            ]
            # attach the full text as a state field agents can read
            object.__setattr__(state, "_rag_context_text", rag_result.get("context_text", ""))

            self.logger.info(
                f"  ✓ Retrieved {len(similar)} similar sprints, "
                f"{len(state.evidence_citations)} citations"
            )
            state.execution_logs.append(
                f"[embedding_agent] RAG retrieval: {len(similar)} similar sprints, "
                f"{len(state.evidence_citations)} evidence citations"
            )

        except Exception as e:
            state.errors.append(f"Embedding/RAG failed: {str(e)}")
            self.logger.error(f"Embedding error: {e}")

        return state

    @staticmethod
    def _parse_owner_repo(state: OrchestratorState) -> tuple[str, str]:
        """Extract owner/repo from the first repository URL or slug."""
        return parse_owner_repo(state.repositories)


class LLMReasonerAgent(AgentBase):
    """
    Performs deep contextual analysis using Llama with RAG context.
    Predicts sprint completion and health.
    """

    def __init__(self, tool_registry: ToolRegistry, ollama_client: OllamaClient):
        super().__init__()
        self.llm_tool = tool_registry.llm_tool
        self.ollama_client = ollama_client

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Execute LLM reasoning."""
        try:
            self.logger.info("Running LLM analysis...")
            strict_mode = state.eval_mode == "strict"

            # No-evidence abstention: refuse to produce a confident analysis
            # when retrieval similarity is too low to anchor an explanation.
            sufficient, top_sim = evidence_is_sufficient(state)
            if not sufficient:
                state.sprint_analysis = None
                state.analysis_source = "abstained"
                state.llm_reasoning_explanation = (
                    f"Insufficient retrieval evidence "
                    f"(top similarity {top_sim:.2f} < {RAG_MIN_SIMILARITY:.2f}); "
                    f"abstaining instead of emitting an unsupported label."
                )
                self._log_abstention(state, "llm_reasoner", top_sim)
                return state

            # Build rich RAG context from embedded sprint data
            rag_context = self._build_rag_context(state)

            # Provide richer, multi-modal context so sprint analysis is not reduced
            # to a narrow temporal/risk snapshot.
            llm_features = {
                "temporal": state.features.get("temporal", {}),
                "activity": state.features.get("activity", {}),
                "code": state.features.get("code", {}),
                "risk": state.features.get("risk", {}),
                "team": state.features.get("team", {}),
            }

            # Predict completion
            analysis = self.llm_tool.predict_completion_probability(
                features=llm_features,
                rag_context=rag_context,
                system_prompt=SYSTEM_PROMPTS["llm_reasoner"],
            )

            if analysis:
                self._apply_analysis(state, analysis, strict_mode)
            else:
                state.analysis_source = "none"

            completion = (
                state.sprint_analysis.get("completion_probability", 0)
                if state.sprint_analysis
                else 0
            )
            state.execution_logs.append(
                f"[llm_reasoner] Analysis complete: {completion:.0f}% completion"
            )

        except Exception as e:
            state.analysis_source = "error"
            state.errors.append(f"LLM reasoning failed: {str(e)}")
            self.logger.error(f"LLM reasoner error: {e}")

        return state

    def _apply_analysis(
        self, state: OrchestratorState, analysis: dict[str, Any], strict_mode: bool
    ) -> None:
        parse_fallback = str(analysis.get("reasoning", "")).startswith(
            "Could not parse LLM response"
        )
        if strict_mode and parse_fallback:
            state.sprint_analysis = None
            state.analysis_source = "error"
            state.errors.append("LLM analysis parse error in strict mode")
            self.logger.warning("Strict mode: rejected malformed LLM analysis output")
            return

        state.sprint_analysis = analysis
        state.analysis_source = "fallback" if parse_fallback else "llm"
        state.llm_reasoning_explanation = str(analysis.get("reasoning", "") or "")
        self.logger.info(
            f"  ✓ Predicted: {analysis.get('completion_probability', 0):.0f}% "
            f"({analysis.get('health_status', 'unknown')})"
        )

    def _build_rag_context(self, state: OrchestratorState) -> dict:
        """Build rich RAG context dict from embedded sprint data for LLM prompts."""
        rag = state.rag_context
        context: dict[str, Any] = {
            "similar_sprints": state.similar_sprint_ids,
            "feature_vector_length": len(state.feature_vector),
            "dependency_risk_propagation": (
                state.dependency_graph.get("risk_propagation", {})
                if isinstance(state.dependency_graph, dict)
                else {}
            ),
        }

        # Inject full historical sprint context if available from EmbeddingAgent
        if rag:
            context["similar_sprint_details"] = summarize_similar_sprints(
                rag.similar_sprints or [], content_chars=1200, sprint_id_default=""
            )
            context["evidence_citations"] = rag.evidence_citations or []

        context_text = str(getattr(state, "_rag_context_text", "") or "").strip()
        if context_text:
            context["context_text"] = context_text[:4000]

        return context


class RiskAssessorAgent(AgentBase):
    """
    Identifies and quantifies risks using LLM analysis.
    Detects blockers, delays, team issues.
    """

    def __init__(self, tool_registry: ToolRegistry, ollama_client: OllamaClient):
        super().__init__()
        self.llm_tool = tool_registry.llm_tool

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Identify risks."""
        try:
            self.logger.info("Assessing risks...")
            strict_mode = state.eval_mode == "strict"

            # No-evidence abstention: do not invent risks when RAG retrieval
            # produced nothing semantically close to the current sprint.
            sufficient, top_sim = evidence_is_sufficient(state)
            if not sufficient:
                state.risk_source = "abstained"
                self._log_abstention(state, "risk_assessor", top_sim)
                return state

            # Analyze risks using LLM with rich RAG context
            rag_ctx: dict[str, Any] = {"similar_sprints": state.similar_sprint_ids}
            if state.rag_context and state.rag_context.evidence_citations:
                rag_ctx["evidence_citations"] = state.rag_context.evidence_citations
            try:
                risk_result = self.llm_tool.analyze_risks(
                    features=state.features,
                    rag_context=rag_ctx,
                )
            except Exception as llm_error:
                if strict_mode:
                    raise
                # Resilient mode: an unreachable model degrades to rule-based risks.
                self.logger.warning(f"Risk LLM unavailable, using fallback risks: {llm_error}")
                state.errors.append(f"Risk LLM unavailable (fallback used): {llm_error}")
                risk_result = {"risks": [], "error": None}

            if risk_result.get("error"):
                self.logger.warning(f"Risk analysis parsing error: {risk_result['error']}")
                state.errors.append(f"Risk model error: {risk_result['error']}")

            risks_data = self._select_risks(state, risk_result.get("risks", []), strict_mode)
            self._append_risks(state, risks_data, strict_mode)

            if strict_mode and not state.identified_risks:
                state.risk_source = "error"

            self.logger.info(f"  ✓ Identified {len(state.identified_risks)} risks")
            state.execution_logs.append(
                f"[risk_assessor] Identified {len(state.identified_risks)} risks"
            )

        except Exception as e:
            state.risk_source = "error"
            state.errors.append(f"Risk assessment failed: {str(e)}")
            self.logger.error(f"Risk assessor error: {e}")

        return state

    def _select_risks(
        self, state: OrchestratorState, risks_data: list, strict_mode: bool
    ) -> list[dict[str, Any]]:
        """Pick LLM risks, or deterministic fallbacks in resilient mode; sets risk_source."""
        if risks_data:
            state.risk_source = "llm"
            return risks_data
        if strict_mode:
            state.risk_source = "none"
            state.errors.append("Strict mode: no valid LLM risks produced")
            return risks_data
        state.risk_source = "fallback"
        return self._build_fallback_risks(state)

    def _append_risks(self, state: OrchestratorState, risks_data: list, strict_mode: bool) -> None:
        for risk_data in risks_data:
            if isinstance(risk_data, dict):
                try:
                    risk = RiskItem(**risk_data)
                    state.identified_risks.append(risk)
                except Exception as e:
                    self.logger.warning(f"Could not create RiskItem: {e}")
                    if strict_mode:
                        state.errors.append(f"Strict mode risk schema rejection: {str(e)}")

    def _build_fallback_risks(self, state: OrchestratorState) -> list[dict[str, Any]]:
        """Create deterministic risks when LLM yields no valid output."""
        temporal = state.features.get("temporal", {}) if isinstance(state.features, dict) else {}
        risks: list[dict[str, Any]] = []

        completion = (
            state.sprint_analysis.get("completion_probability", 50) if state.sprint_analysis else 50
        )
        velocity_gap = float(temporal.get("velocity_gap", 0.0) or 0.0)
        pr_merge_rate = float(temporal.get("pr_merge_rate", 0.0) or 0.0)

        if completion < 50:
            risks.append(
                {
                    "risk_type": "completion_risk",
                    "severity": 0.8,
                    "description": "Low predicted completion probability indicates sprint delivery risk.",
                    "affected_issues": [],
                }
            )

        if velocity_gap > 0:
            risks.append(
                {
                    "risk_type": "velocity_gap",
                    "severity": min(1.0, 0.5 + velocity_gap),
                    "description": "Current closure pace is below required sprint velocity.",
                    "affected_issues": [],
                }
            )

        if pr_merge_rate < 0.5:
            risks.append(
                {
                    "risk_type": "review_bottleneck",
                    "severity": 0.6,
                    "description": "Pull request merge rate is low, indicating possible review bottlenecks.",
                    "affected_issues": [],
                }
            )

        # Guarantee at least one risk for downstream recommendation logic.
        if not risks:
            risks.append(
                {
                    "risk_type": "execution_uncertainty",
                    "severity": 0.4,
                    "description": "Insufficient stable signals; monitoring risk conservatively.",
                    "affected_issues": [],
                }
            )

        return risks


class RecommenderAgent(AgentBase):
    """
    Generates actionable interventions based on risks and precedent.
    Uses RAG to find similar past sprints and their solutions.
    """

    def __init__(self, tool_registry: ToolRegistry, ollama_client: OllamaClient):
        super().__init__()
        self.llm_tool = tool_registry.llm_tool

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Generate recommendations."""
        try:
            self.logger.info("Generating recommendations...")
            strict_mode = state.eval_mode == "strict"

            # Convert risks to dict for LLM
            risk_dicts = [r.dict() if hasattr(r, "dict") else r for r in state.identified_risks]

            # Generate recommendations with evidence citations
            rag_ctx, evidence_pool = self._build_rag_context(state)

            try:
                recommendation_result = self.llm_tool.generate_recommendations(
                    risks=risk_dicts,
                    rag_context=rag_ctx,
                )
            except Exception as llm_error:
                if strict_mode:
                    raise
                # Resilient mode: an unreachable model degrades to rule-based recommendations.
                self.logger.warning(
                    f"Recommendation LLM unavailable, using fallback recommendations: {llm_error}"
                )
                state.errors.append(f"Recommendation LLM unavailable (fallback used): {llm_error}")
                recommendation_result = {"recommendations": [], "error": None}
            recommendations = recommendation_result.get("recommendations", [])
            if recommendation_result.get("error"):
                state.errors.append(f"Recommendation model error: {recommendation_result['error']}")

            normalized_recommendations: list[dict[str, str]] = [
                self._normalize_recommendation(rec_data, evidence_pool)
                for rec_data in recommendations
                if isinstance(rec_data, dict)
            ]

            if normalized_recommendations:
                state.recommendation_source = "llm"
            elif risk_dicts and not strict_mode:
                # Fallback to deterministic recommendations when LLM output is empty/unparseable.
                normalized_recommendations = self._build_fallback_recommendations(
                    risk_dicts,
                    evidence_pool=evidence_pool,
                    limit=6,
                )
                state.recommendation_source = "fallback"
            else:
                state.recommendation_source = "none"
                if strict_mode:
                    state.errors.append("Strict mode: no valid LLM recommendations produced")

            # Top up with deterministic recommendations when LLM returns too few.
            if not strict_mode and risk_dicts and len(normalized_recommendations) < 3:
                needed = 5 - len(normalized_recommendations)
                normalized_recommendations.extend(
                    self._build_fallback_recommendations(
                        risk_dicts,
                        evidence_pool=evidence_pool,
                        limit=max(needed, 0),
                    )
                )

            self._append_recommendations(
                state, dedupe_by_title(normalized_recommendations)[:7], strict_mode
            )

            if strict_mode and not state.recommendations:
                state.recommendation_source = "error"

            self.logger.info(f"  ✓ Generated {len(state.recommendations)} recommendations")
            state.execution_logs.append(
                f"[recommender] Generated {len(state.recommendations)} recommendations"
            )

        except Exception as e:
            state.recommendation_source = "error"
            state.errors.append(f"Recommendation generation failed: {str(e)}")
            self.logger.error(f"Recommender error: {e}")

        return state

    @staticmethod
    def _build_rag_context(state: OrchestratorState) -> tuple[dict[str, Any], list[str]]:
        """Return (prompt RAG context, evidence URL pool) for recommendation generation."""
        rag_ctx: dict[str, Any] = {"similar_sprints": state.similar_sprint_ids}
        evidence_pool: list[str] = []
        if state.rag_context:
            if state.rag_context.evidence_citations:
                rag_ctx["evidence_citations"] = state.rag_context.evidence_citations
                evidence_pool = list(state.rag_context.evidence_citations)
            # Include similar sprint detail summaries for precedent matching
            if state.rag_context.similar_sprints:
                rag_ctx["similar_sprint_details"] = summarize_similar_sprints(
                    state.rag_context.similar_sprints, content_chars=320, sprint_id_default=None
                )
        rag_ctx["current_analysis"] = state.sprint_analysis or {}
        return rag_ctx, evidence_pool

    def _append_recommendations(
        self, state: OrchestratorState, recommendations: list[dict[str, str]], strict_mode: bool
    ) -> None:
        for rec_data in recommendations:
            if isinstance(rec_data, dict):
                try:
                    rec = Recommendation(**rec_data)
                    state.recommendations.append(rec)
                except Exception as e:
                    self.logger.warning(f"Could not create Recommendation: {e}")
                    if strict_mode:
                        state.errors.append(
                            f"Strict mode recommendation schema rejection: {str(e)}"
                        )

    def _normalize_recommendation(
        self,
        rec_data: dict[str, Any],
        evidence_pool: list[str],
    ) -> dict[str, str]:
        """Normalize recommendation shape and enforce detailed output fields."""
        title = str(rec_data.get("title") or "Mitigate sprint delivery risk").strip()
        priority = str(rec_data.get("priority") or "medium").strip().lower()
        if priority not in {"high", "medium", "low"}:
            priority = "medium"

        description = str(
            rec_data.get("description") or rec_data.get("expected_impact") or title
        ).strip()
        action = str(
            rec_data.get("action") or "Assign an owner, split tasks, and review progress daily."
        ).strip()
        expected_impact = str(
            rec_data.get("expected_impact")
            or "Higher sprint predictability and reduced blocker escalation"
        ).strip()
        evidence_source = str(rec_data.get("evidence_source") or "").strip()

        if len(description) < 90:
            description = (
                f"{description} This recommendation addresses execution risk by reducing delay drivers "
                f"and creating an explicit mitigation loop with measurable checkpoints."
            )

        if not evidence_source:
            evidence_source = evidence_pool[0] if evidence_pool else "historical_precedent"

        return {
            "title": title,
            "description": description,
            "priority": priority,
            "expected_impact": expected_impact,
            "action": action,
            "evidence_source": evidence_source,
        }

    def _build_fallback_recommendations(
        self,
        risks: list[dict],
        evidence_pool: list[str] | None = None,
        limit: int = 5,
    ) -> list[dict[str, str]]:
        """Build deterministic, detailed recommendations from risk patterns."""
        evidence_pool = evidence_pool or []
        output: list[dict[str, str]] = []
        for idx, risk in enumerate(risks[: max(1, limit)]):
            risk_type = str(risk.get("risk_type", "delivery_risk"))
            priority = _priority_from_severity(float(risk.get("severity", 0.5)))

            evidence_source = str(risk.get("evidence", "") or "").strip()
            if not evidence_source:
                evidence_source = (
                    evidence_pool[idx % len(evidence_pool)]
                    if evidence_pool
                    else f"risk_signal:{risk_type}"
                )

            title, description, action, impact = fallback_recommendation_text(risk_type)
            output.append(
                {
                    "title": title,
                    "description": description,
                    "priority": priority,
                    "expected_impact": impact,
                    "action": action,
                    "evidence_source": evidence_source,
                }
            )

            if len(output) >= limit:
                break

        return output


class ExplainerAgent(AgentBase):
    """
    Generates natural language narratives with evidence attribution.
    Synthesizes all agent outputs into readable summary with GitHub citations.
    """

    def execute(self, state: OrchestratorState) -> OrchestratorState:
        """Generate explanation with evidence citations."""
        try:
            self.logger.info("Generating narrative explanation...")

            # Gather evidence from ChromaDB for the current sprint
            self._enrich_evidence(state)

            narrative = self._build_narrative(state)
            state.narrative_explanation = narrative

            self.logger.info("  ✓ Narrative generated")
            state.execution_logs.append("[explainer] Narrative explanation generated")

            # Mark workflow complete
            state.workflow_complete = True

        except Exception as e:
            state.errors.append(f"Explanation generation failed: {str(e)}")
            self.logger.error(f"Explainer error: {e}")

        return state

    def _enrich_evidence(self, state: OrchestratorState) -> None:
        """Fetch sprint evidence (issues/PRs/commits) from ChromaDB for citations."""
        try:
            from sprint_common.vectorstore import SprintChromaDB

            chroma = SprintChromaDB()

            owner, repo = parse_owner_repo(state.repositories)
            if not owner:
                return

            evidence = chroma.get_sprint_evidence(
                owner=owner,
                repo=repo,
                sprint_id=state.sprint_id or "",
            )

            # Collect citation URLs from evidence
            citations: list[str] = list(state.evidence_citations or [])

            def add_citations(found: dict[str, list], issues: int, prs: int, commits: int) -> None:
                for key, limit in (("issues", issues), ("prs", prs), ("commits", commits)):
                    for item in found.get(key, [])[:limit]:
                        clean_url = str(item.get("url", "") or "").strip()
                        if clean_url.startswith("https://") and clean_url not in citations:
                            citations.append(clean_url)

            add_citations(evidence, issues=10, prs=10, commits=8)

            # Expand evidence using similar historical sprints (RAG context).
            rag = state.rag_context
            for similar in (rag.similar_sprints if rag else [])[:5]:
                similar_sid = str(similar.get("sprint_id", "") or "").strip()
                repo_full = str(
                    similar.get("repo", "") or (similar.get("metadata") or {}).get("repo_full", "")
                ).strip()
                if not similar_sid or not repo_full or "/" not in repo_full:
                    continue

                sim_owner, sim_repo = repo_full.split("/", 1)
                sim_evidence = chroma.get_sprint_evidence(
                    owner=sim_owner,
                    repo=sim_repo,
                    sprint_id=similar_sid,
                )
                add_citations(sim_evidence, issues=2, prs=2, commits=1)

            state.evidence_citations = citations[:30]

        except Exception as e:
            self.logger.warning(f"Evidence enrichment skipped: {e}")

    def _build_narrative(self, state: OrchestratorState) -> str:
        """Build a detailed natural language narrative grounded in retrieved evidence."""
        lines = ["# Sprint Intelligence Report", ""]
        self._summary_section(state, lines)
        self._rag_section(state, lines)
        self._risk_section(state, lines)
        self._recommendation_section(state, lines)
        self._evidence_section(state, lines)
        return "\n".join(lines)

    @staticmethod
    def _summary_section(state: OrchestratorState, lines: list[str]) -> None:
        analysis = state.sprint_analysis or {}
        if not analysis:
            return
        lines.append("## Executive Summary")
        completion = float(analysis.get("completion_probability", 0) or 0)
        health = str(analysis.get("health_status", "Unknown"))
        confidence = float(analysis.get("confidence_score", 0) or 0)
        lines.append(f"- **Completion Probability**: {completion:.0f}%")
        lines.append(f"- **Sprint Health**: {health.title()}")
        lines.append(f"- **Model Confidence**: {confidence:.2f}")
        if "health_score" in analysis:
            lines.append(f"- **Composite Health Score**: {analysis.get('health_score', 0):.1f}/100")
        if "dependency_risk_score" in analysis:
            lines.append(
                f"- **Cross-Repo Dependency Risk**: {analysis.get('dependency_risk_score', 0):.1f}/100"
            )
        if analysis.get("key_signals"):
            lines.append("- **Key Signals**:")
            for signal in list(analysis.get("key_signals", []))[:6]:
                lines.append(f"  - {signal}")
        lines.append("")

        reasoning = str(analysis.get("reasoning") or state.llm_reasoning_explanation or "").strip()
        if reasoning:
            lines.append("## Why The Model Reached This Forecast")
            lines.append(reasoning)
            lines.append("")

    @staticmethod
    def _rag_section(state: OrchestratorState, lines: list[str]) -> None:
        rag = state.rag_context
        if not (rag and rag.similar_sprints):
            return
        lines.append("## Historical Pattern Match (RAG)")
        lines.append(
            f"Forecast grounded in **{len(rag.similar_sprints)}** similar historical sprint cases. "
            "Top matches and risk posture:"
        )
        lines.append("")
        for s in rag.similar_sprints[:8]:
            sid = s.get("sprint_id", "unknown")
            repo = s.get("repo", "")
            sim_score = float(s.get("similarity", 0) or 0)
            risk = float(s.get("risk_score", 0) or 0)
            at_risk = bool(s.get("is_at_risk", False))
            lines.append(
                f"- **{sid}** ({repo}) — similarity: {sim_score:.2f}, "
                f"risk score: {risk:.2f}, at-risk: {at_risk}"
            )
        lines.append("")

    @staticmethod
    def _risk_section(state: OrchestratorState, lines: list[str]) -> None:
        if not state.identified_risks:
            return
        lines.append("## Detailed Risk Breakdown")
        for risk in state.identified_risks[:5]:
            risk_dict = risk.dict() if hasattr(risk, "dict") else risk
            severity = float(risk_dict.get("severity", 0) or 0)
            risk_type = risk_dict.get("risk_type", "Unknown")
            lines.append(f"- **{risk_type.title()}** (severity: {severity:.1f}/1.0)")
            if desc := risk_dict.get("description"):
                lines.append(f"  {desc}")
            affected = risk_dict.get("affected_issues", [])
            if affected:
                lines.append(f"  Affected issues: {', '.join(str(i) for i in affected)}")
            if risk_dict.get("evidence"):
                lines.append(f"  Evidence: {risk_dict.get('evidence')}")
        lines.append("")

    @staticmethod
    def _recommendation_section(state: OrchestratorState, lines: list[str]) -> None:
        if not state.recommendations:
            return
        lines.append("## Detailed Recommendations")
        for rec in state.recommendations[:7]:
            rec_dict = rec.dict() if hasattr(rec, "dict") else rec
            title = rec_dict.get("title", "Action")
            priority = rec_dict.get("priority", "medium")
            lines.append(f"- **{title}** [{priority.upper()}]")
            if desc := rec_dict.get("description"):
                lines.append(f"  Why: {desc}")
            if action := rec_dict.get("action"):
                lines.append(f"  Action: {action}")
            if impact := rec_dict.get("expected_impact"):
                lines.append(f"  Expected impact: {impact}")
            if evidence_source := rec_dict.get("evidence_source"):
                lines.append(f"  Evidence source: {evidence_source}")
        lines.append("")

        lines.append("## Immediate 48-Hour Execution Plan")
        prioritized = [r.dict() if hasattr(r, "dict") else r for r in state.recommendations]
        high_then_medium = sorted(
            prioritized,
            key=lambda item: {
                "high": 0,
                "medium": 1,
                "low": 2,
            }.get(str(item.get("priority", "medium")).lower(), 1),
        )
        for idx, rec in enumerate(high_then_medium[:3], 1):
            title = rec.get("title", "Action")
            action = rec.get("action", "Define action owner and timeline")
            lines.append(f"{idx}. **{title}** — {action}")
        lines.append("")

    @staticmethod
    def _evidence_section(state: OrchestratorState, lines: list[str]) -> None:
        rag = state.rag_context
        # Evidence summary fallback
        if not (rag and rag.similar_sprints) and state.similar_sprint_ids:
            lines.append("## Evidence Base")
            lines.append(
                f"Analysis based on {len(state.similar_sprint_ids)} similar historical sprints"
            )
            lines.append("")

        if state.evidence_citations:
            lines.append("## Citations")
            for url in state.evidence_citations[:25]:
                lines.append(f"- {url}")
            lines.append("")
