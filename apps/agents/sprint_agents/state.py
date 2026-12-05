"""
Agent state schema for the deep LLM agent architecture.
Defines OrchestratorState using Pydantic V2 for type-safe state management across LangGraph.
"""

import operator
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# ============================================================================
# Shared Data Models
# ============================================================================


class GitHubIssue(BaseModel):
    """Minimal GitHub issue representation for state."""

    number: int
    title: str
    body: str | None = None
    state: str  # 'open' | 'closed'
    labels: list[str] = Field(default_factory=list)
    created_at: str | None = None
    updated_at: str | None = None


class SprintMetrics(BaseModel):
    """Sprint-level aggregated metrics."""

    sprint_id: str
    completion_percentage: float = 0.0
    velocity_gap: float = 0.0  # Required rate - actual rate
    daily_closure_rate: float = 0.0
    required_daily_rate: float = 0.0
    pr_merge_rate: float = 0.0
    build_success_rate: float = 0.0
    team_sentiment: float = 0.0
    stalled_issues_count: int = 0
    code_churn: float = 0.0
    regression_risk: float = 0.0


class RiskItem(BaseModel):
    """Identified risk with severity and rationale."""

    risk_type: str  # 'velocity_gap', 'stalled_blockers', 'team_burnout', etc.
    severity: float  # 0-1
    description: str
    affected_issues: list[int] = Field(default_factory=list)
    evidence: str | None = None


class Recommendation(BaseModel):
    """Actionable recommendation with supporting context."""

    title: str
    description: str
    priority: str  # 'high' | 'medium' | 'low'
    expected_impact: str  # What will improve (e.g., "velocity", "team_morale")
    action: str
    evidence_source: str | None = None  # e.g., "Similar sprint #42 reduced blocker time by 2 days"


class RAGContext(BaseModel):
    """Retrieved context from vector store for RAG."""

    similar_sprints: list[dict] = Field(
        default_factory=list
    )  # [{sprint_id, similarity_score, metrics}]
    intervention_history: list[dict] = Field(default_factory=list)  # [{recommendation, outcome}]
    evidence_citations: list[str] = Field(default_factory=list)  # GitHub links, issue numbers


# ============================================================================
# Main Orchestrator State (for LangGraph)
# ============================================================================


class OrchestratorState(BaseModel):
    """
    Unified state for the multi-agent orchestration.
    Annotations support reducer functions for streaming/accumulation.
    """

    # ========== Input & Context ==========
    repository_url: str = ""
    repositories: list[str] = Field(default_factory=list)  # GitHub repo URLs
    sprint_id: str | None = None
    milestone_data: dict = Field(default_factory=dict)  # Raw milestone data from GitHub
    eval_mode: Literal["strict", "resilient"] = "resilient"

    # ========== Data Collection (from Data Collector Agent) ==========
    github_issues: list[GitHubIssue] = Field(default_factory=list)
    github_prs: list[dict] = Field(default_factory=list)
    commits: list[dict] = Field(default_factory=list)
    comments: list[dict] = Field(default_factory=list)

    # ========== Features (from Feature Engineering Agent) ==========
    features: dict[str, Any] = Field(
        default_factory=dict
    )  # {temporal, code, sentiment, graph, cicd}
    sprint_metrics: SprintMetrics | None = None
    feature_vector: list[float] = Field(default_factory=list)  # Flattened feature vector

    # ========== RAG Context (from Embedding Agent) ==========
    rag_context: RAGContext | None = None
    similar_sprint_ids: list[str] = Field(default_factory=list)
    vector_embeddings: dict[str, list[float]] = Field(default_factory=dict)

    # ========== Dependency Graph (from Dependency Graph Agent) ==========
    dependency_graph: dict[str, Any] = Field(
        default_factory=dict
    )  # nodes, edges, chains, propagation

    # ========== Synthetic Data (from Synthetic Data Generator Agent) ==========
    processed_data: list[dict] = Field(default_factory=list)  # Real sprint data for validation
    synthetic_sprints: list[dict] = Field(default_factory=list)  # Generated synthetic scenarios
    synthetic_validation: dict[str, Any] = Field(
        default_factory=dict
    )  # KS test results + realism score
    synthetic_embedded_count: int = 0  # Docs embedded in vector store

    # ========== LoRA Training (from LoRA Training Orchestrator Agent) ==========
    lora_performance_tracker: dict[str, Any] = Field(
        default_factory=dict
    )  # project_id → performance metrics
    lora_adapters_active: list[dict] = Field(
        default_factory=list
    )  # Active LoRA adapters with configs
    lora_training_triggered: bool = False  # Did training execute in this run
    lora_metrics: dict[str, Any] = Field(default_factory=dict)  # Training results (F1, loss, time)

    # ========== LLM Analysis (from LLM Reasoner Agent) ==========
    sprint_analysis: dict | None = None  # Parsed LLM result dict
    analysis_source: str | None = None  # llm | fallback | rule | abstained | none | error
    llm_reasoning_explanation: str | None = None

    # ========== Risk Assessment (from Risk Assessor Agent) ==========
    identified_risks: Annotated[list[RiskItem], operator.add] = Field(default_factory=list)
    risk_source: str | None = None  # llm | fallback | rule | abstained | none | error
    risk_summary: str | None = None

    # ========== Recommendations (from Recommender Agent) ==========
    recommendations: Annotated[list[Recommendation], operator.add] = Field(default_factory=list)
    recommendation_source: str | None = None  # llm | fallback | rule | none | error

    # ========== Explanations (from Explainer Agent) ==========
    narrative_explanation: str | None = None
    evidence_citations: list[str] = Field(default_factory=list)

    # ========== Meta / Execution ==========
    current_agent: str = "master_orchestrator"
    execution_timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    execution_logs: Annotated[list[str], operator.add] = Field(default_factory=list)
    errors: Annotated[list[str], operator.add] = Field(default_factory=list)
    run_metrics: dict[str, Any] = Field(default_factory=dict)
    run_metrics_artifact: str | None = None
    cache_hits: int = 0
    cache_misses: int = 0

    # ========== Workflow Control ==========
    workflow_complete: bool = False
    should_continue: bool = True
    next_agent: str | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)
