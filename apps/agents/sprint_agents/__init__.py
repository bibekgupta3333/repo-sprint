"""
Deep LLM Agent Architecture for Sprint Intelligence.
Multi-agent system using LangChain's DeepAgents harness and LangGraph orchestration.
"""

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
from sprint_agents.llm_config import OllamaClient, get_ollama_client, get_ollama_config
from sprint_agents.lora_training_orchestrator_agent import LoRATrainingOrchestratorAgent
from sprint_agents.orchestrator import MasterOrchestrator, create_orchestrator
from sprint_agents.state import OrchestratorState
from sprint_agents.synthetic_data_generator_agent import SyntheticDataGeneratorAgent
from sprint_agents.tools import ToolRegistry

__version__ = "0.1.0"
__all__ = [
    "MasterOrchestrator",
    "create_orchestrator",
    "OrchestratorState",
    "OllamaClient",
    "get_ollama_client",
    "get_ollama_config",
    "ToolRegistry",
    "DataCollectorAgent",
    "FeatureEngineerAgent",
    "EmbeddingAgent",
    "LLMReasonerAgent",
    "RiskAssessorAgent",
    "RecommenderAgent",
    "ExplainerAgent",
    "DependencyGraphAgent",
    "SyntheticDataGeneratorAgent",
    "LoRATrainingOrchestratorAgent",
]
