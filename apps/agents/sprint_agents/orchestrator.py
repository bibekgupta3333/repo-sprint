"""
Master Orchestrator Agent using LangGraph.
Coordinates workflow execution across all specialized agents.
Implements LangChain DeepAgents harness patterns.
"""

import logging
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from sprint_agents.agents import (
    DataCollectorAgent,
    EmbeddingAgent,
    ExplainerAgent,
    FeatureEngineerAgent,
    LLMReasonerAgent,
    RecommenderAgent,
    RiskAssessorAgent,
)
from sprint_agents.dependency_graph_agent import DependencyGraphAgent
from sprint_agents.guardrails import guardrail_state_results, normalize_run_metrics
from sprint_agents.llm_config import OllamaClient, get_ollama_client
from sprint_agents.lora_training_orchestrator_agent import LoRATrainingOrchestratorAgent
from sprint_agents.metrics_logger import (
    build_run_metrics,
    deduplicate_state_collections,
    persist_run_metrics,
)
from sprint_agents.runtime_paths import runs_dir
from sprint_agents.sprint_scoring import score_sprint_health
from sprint_agents.state import OrchestratorState
from sprint_agents.synthetic_data_generator_agent import SyntheticDataGeneratorAgent
from sprint_agents.tools import ToolRegistry

logger = logging.getLogger(__name__)


# ============================================================================
# Master Orchestrator Configuration
# ============================================================================


class OrchestratorConfig:
    """Configuration for the master orchestrator."""

    # Workflow stages
    STAGES = [
        "data_collection",
        "dependency_analysis",
        "feature_engineering",
        "embedding_and_rag",
        "llm_reasoning",
        "sprint_analysis",
        "risk_assessment",
        "recommendations",
        "explanations",
    ]

    # Agent execution order (DAG-based)
    AGENT_SEQUENCE = {
        "data_collector": "→ dependency_graph",
        "dependency_graph": "→ feature_engineer",
        "feature_engineer": "→ synthetic_data_generator",
        "synthetic_data_generator": "→ embedding_agent",
        "embedding_agent": "→ llm_reasoner",
        "llm_reasoner": "→ sprint_analyzer",
        "sprint_analyzer": "→ lora_training_orchestrator",
        "lora_training_orchestrator": "→ risk_assessor",
        "risk_assessor": "→ recommender",
        "recommender": "→ explainer",
        "explainer": "→ END",
    }


# ============================================================================
# Orchestrator Implementation
# ============================================================================


class MasterOrchestrator:
    """
    Main orchestration engine for multi-agent sprint intelligence workflow.
    Uses LangGraph StateGraph with DeepAgents patterns.
    """

    def __init__(
        self,
        ollama_client: OllamaClient | None = None,
        tool_registry: ToolRegistry | None = None,
        artifacts_dir: str | Path | None = None,
    ):
        """Initialize orchestrator with clients and tools.

        ``artifacts_dir`` is where run metrics go (``<artifacts_dir>/runs``); it
        defaults to ``$REPO_SPRINT_ARTIFACTS_DIR`` or ``<project>/artifacts``.
        """
        self.artifacts_dir = artifacts_dir
        self.ollama_client = ollama_client or get_ollama_client()
        self.tool_registry = tool_registry or ToolRegistry(self.ollama_client)
        self.config = OrchestratorConfig()

        # Initialize agent implementations
        self.data_collector = DataCollectorAgent(self.tool_registry)
        self.dependency_graph = DependencyGraphAgent(self.tool_registry)
        self.feature_engineer = FeatureEngineerAgent(self.tool_registry)
        self.synthetic_data_generator = SyntheticDataGeneratorAgent(self.tool_registry)
        self.embedding_agent = EmbeddingAgent(self.tool_registry)  # No Ollama needed for embeddings
        self.llm_reasoner = LLMReasonerAgent(self.tool_registry, self.ollama_client)
        self.lora_training_orchestrator = LoRATrainingOrchestratorAgent(self.tool_registry)
        self.risk_assessor = RiskAssessorAgent(self.tool_registry, self.ollama_client)
        self.recommender = RecommenderAgent(self.tool_registry, self.ollama_client)
        self.explainer = ExplainerAgent()

        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """
        Construct LangGraph StateGraph with all agents as nodes.
        Graph topology corresponds to AGENT_SEQUENCE DAG.
        """
        graph = StateGraph(OrchestratorState)

        # Add agent nodes
        graph.add_node("data_collector", self.data_collector_node)
        graph.add_node("dependency_graph", self.dependency_graph_node)
        graph.add_node("feature_engineer", self.feature_engineer_node)
        graph.add_node("synthetic_data_generator", self.synthetic_data_generator_node)
        graph.add_node("embedding_agent", self.embedding_agent_node)
        graph.add_node("llm_reasoner", self.llm_reasoner_node)
        graph.add_node("sprint_analyzer", self.sprint_analyzer_node)
        graph.add_node("lora_training_orchestrator", self.lora_training_orchestrator_node)
        graph.add_node("risk_assessor", self.risk_assessor_node)
        graph.add_node("recommender", self.recommender_node)
        graph.add_node("explainer", self.explainer_node)

        # Add router nodes for conditional logic
        graph.add_node("router", self.router_node)

        # Set entry point and edges
        graph.set_entry_point("router")

        # Router logic: branch based on input
        graph.add_edge("router", "data_collector")

        # Linear pipeline (for now—can add parallel branches later)
        graph.add_edge("data_collector", "dependency_graph")
        graph.add_edge("dependency_graph", "feature_engineer")
        graph.add_edge("feature_engineer", "synthetic_data_generator")
        graph.add_edge("synthetic_data_generator", "embedding_agent")
        graph.add_edge("embedding_agent", "llm_reasoner")
        graph.add_edge("llm_reasoner", "sprint_analyzer")
        graph.add_edge("sprint_analyzer", "lora_training_orchestrator")
        graph.add_edge("lora_training_orchestrator", "risk_assessor")
        graph.add_edge("risk_assessor", "recommender")
        graph.add_edge("recommender", "explainer")
        graph.add_edge("explainer", END)

        return graph.compile()

    # ========================================================================
    # Router Node
    # ========================================================================

    def router_node(self, state: OrchestratorState) -> OrchestratorState:
        """Entry point router. Validates input and prepares state."""
        logger.info("=== Master Orchestrator Started ===")
        logger.info(f"Input repositories: {state.repositories}")

        # Validation
        if not state.repositories:
            raise ValueError("No repositories provided in input state")

        state.current_agent = "router"
        state.execution_logs.append(
            f"[router] Initialized orchestration at {datetime.now().isoformat()}"
        )
        state.execution_logs.append(f"[router] Processing {len(state.repositories)} repositories")

        return state

    # ========================================================================
    # Agent Nodes (DeepAgents Pattern)
    # ========================================================================

    def data_collector_node(self, state: OrchestratorState) -> OrchestratorState:
        """Data Collector Agent node."""
        return self._run_agent(state, "data_collector", "Data Collector Agent", self.data_collector)

    def dependency_graph_node(self, state: OrchestratorState) -> OrchestratorState:
        """Dependency Graph Agent node (cross-repo analysis)."""
        return self._run_agent(
            state, "dependency_graph", "Dependency Graph Agent", self.dependency_graph
        )

    def feature_engineer_node(self, state: OrchestratorState) -> OrchestratorState:
        """Feature Engineering Agent node."""
        return self._run_agent(
            state, "feature_engineer", "Feature Engineering Agent", self.feature_engineer
        )

    def synthetic_data_generator_node(self, state: OrchestratorState) -> OrchestratorState:
        """Synthetic Data Generator Agent node (cold-start scenarios)."""
        return self._run_agent(
            state,
            "synthetic_data_generator",
            "Synthetic Data Generator Agent",
            self.synthetic_data_generator,
        )

    def embedding_agent_node(self, state: OrchestratorState) -> OrchestratorState:
        """Embedding & RAG Agent node."""
        return self._run_agent(
            state, "embedding_agent", "Embedding & RAG Agent", self.embedding_agent
        )

    def llm_reasoner_node(self, state: OrchestratorState) -> OrchestratorState:
        """LLM Reasoning Agent node."""
        return self._run_agent(state, "llm_reasoner", "LLM Reasoner Agent", self.llm_reasoner)

    def sprint_analyzer_node(self, state: OrchestratorState) -> OrchestratorState:
        """Sprint Analyzer Agent node (metrics aggregation).

        Does not touch ``self`` so it can be called unbound (tests do).
        """
        logger.info("=== Sprint Analyzer Agent Starting ===")
        state.current_agent = "sprint_analyzer"

        try:
            analysis, health_score = score_sprint_health(
                state.sprint_analysis, state.features, state.dependency_graph
            )
            state.sprint_analysis = analysis

            logger.info(f"  ✓ Sprint health score: {health_score:.1f}")
            state.execution_logs.append(
                "[sprint_analyzer] Multi-modal sprint intelligence computed"
            )

        except Exception as e:
            state.errors.append(f"Sprint analysis failed: {str(e)}")
            logger.error(f"Sprint analyzer error: {e}")

        return state

    def lora_training_orchestrator_node(self, state: OrchestratorState) -> OrchestratorState:
        """LoRA Training Orchestrator Agent node (continuous learning)."""
        return self._run_agent(
            state,
            "lora_training_orchestrator",
            "LoRA Training Orchestrator Agent",
            self.lora_training_orchestrator,
        )

    def risk_assessor_node(self, state: OrchestratorState) -> OrchestratorState:
        """Risk Assessment Agent node."""
        return self._run_agent(state, "risk_assessor", "Risk Assessor Agent", self.risk_assessor)

    def recommender_node(self, state: OrchestratorState) -> OrchestratorState:
        """Recommender Agent node."""
        return self._run_agent(state, "recommender", "Recommender Agent", self.recommender)

    def explainer_node(self, state: OrchestratorState) -> OrchestratorState:
        """Explainer Agent node."""
        logger.info("=== Explainer Agent Starting ===")
        state.current_agent = "explainer"
        state = guardrail_state_results(state)
        state = self.explainer.execute(state)
        state.workflow_complete = True
        return state

    def _run_agent(
        self, state: OrchestratorState, name: str, banner: str, agent: Any
    ) -> OrchestratorState:
        """Log the node banner, mark the current agent and delegate to ``agent.execute``."""
        logger.info(f"=== {banner} Starting ===")
        state.current_agent = name
        return agent.execute(state)

    # ========================================================================
    # Workflow Execution
    # ========================================================================

    def invoke(self, input_state: OrchestratorState) -> OrchestratorState:
        """
        Execute the full agent workflow.

        Args:
            input_state: Initial OrchestratorState with repositories

        Returns:
            Final OrchestratorState with all agent outputs
        """
        logger.info("Starting orchestrator invocation...")
        started_at = time.perf_counter()

        final_state = self.graph.invoke(
            input_state.dict(),
            config={"recursion_limit": 50},
        )

        # Convert back to OrchestratorState
        state_obj = OrchestratorState(**final_state)
        finished_at = time.perf_counter()

        # Normalize reducer-accumulated fields to avoid inflated run metrics.
        # Known issue (deliberately not fixed): every node returns the whole state, so the
        # operator.add reducers on execution_logs/errors/identified_risks/recommendations
        # re-append earlier entries at each step. Exact duplicates are removed here, but
        # items that were normalised in between (e.g. by the explainer guardrail) survive.
        state_obj = deduplicate_state_collections(state_obj)
        state_obj = guardrail_state_results(state_obj)

        run_metrics = normalize_run_metrics(build_run_metrics(state_obj, started_at, finished_at))
        # Only pass output_dir when one was configured here: evaluations patch
        # persist_run_metrics with their own output_dir partial.
        if self.artifacts_dir:
            artifact_path = persist_run_metrics(
                run_metrics, output_dir=runs_dir(self.artifacts_dir)
            )
        else:
            artifact_path = persist_run_metrics(run_metrics)
        state_obj.run_metrics = run_metrics
        state_obj.run_metrics_artifact = artifact_path

        return state_obj

    def stream(self, input_state: OrchestratorState) -> Iterator[dict[str, Any]]:
        """
        Stream results from the agent workflow.
        Useful for monitoring and logging.
        """
        logger.info("Starting orchestrator stream...")

        yield from self.graph.stream(
            input_state.dict(),
            config={"recursion_limit": 50},
        )


# ============================================================================
# Factory Functions
# ============================================================================


def create_orchestrator(
    ollama_client: OllamaClient | None = None,
    artifacts_dir: str | Path | None = None,
) -> MasterOrchestrator:
    """Create and initialize master orchestrator."""
    return MasterOrchestrator(ollama_client=ollama_client, artifacts_dir=artifacts_dir)
