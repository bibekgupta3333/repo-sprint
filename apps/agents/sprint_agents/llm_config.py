"""
LLM configuration and client initialization for Ollama integration.
Supports quantized Llama-3 models for laptop-scale deployment.
"""

import json
import logging
import os
import re

import httpx
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen3:0.6b"
DEFAULT_TEMPERATURE = 0.7

# qwen3 (and other "thinking" models) may inline their chain of thought as
# <think>...</think>; an unterminated block means the reply was cut mid-thought.
_THINK_BLOCK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks so only the answer remains."""
    if not text or "<think>" not in text.lower():
        return text or ""
    return _THINK_BLOCK.sub("", text).strip()


def missing_model_message(model: str, available: list[str]) -> str:
    """Actionable error text for a model that is not installed in Ollama."""
    installed = ", ".join(available) if available else "none"
    return (
        f"Ollama model '{model}' is not installed (installed: {installed}). "
        f"Run: ollama pull {model}  (or set OLLAMA_MODEL to an installed model)"
    )


class OllamaConfig(BaseModel):
    """Configuration for Ollama local LLM."""

    base_url: str = Field(default="http://localhost:11434", description="Ollama API base URL")
    model_name: str = Field(
        default=DEFAULT_MODEL,
        description="Model identifier in Ollama (must match an installed Ollama model)",
    )
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)
    seed: int | None = Field(default=None, description="Sampling seed (None = random)")
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=1)
    max_tokens: int = Field(default=1024, ge=1)
    timeout_seconds: int = Field(default=120)
    num_ctx: int = Field(default=4096, description="Context window size")
    num_gpu: int = Field(default=0, description="Number of GPU layers (0=CPU only)")
    json_format: bool = Field(
        default=True,
        description="Ask Ollama to constrain replies to valid JSON (format='json'); "
        "every agent prompt expects JSON back",
    )
    think: bool | None = Field(
        default=False,
        description="Ollama 'think' flag: False disables qwen3-style reasoning output "
        "(faster, no <think> blocks); None omits the flag",
    )

    model_config = ConfigDict(extra="forbid")


class OllamaClient:
    """Lightweight Ollama client for local LLM inference.

    Construction never fails when Ollama is down: the connection check only logs a
    warning and sets ``_ollama_available = False``; ``generate``/``embed`` then
    raise ``RuntimeError``, which the agents turn into fallbacks or errors.
    ``available_models`` lists the installed models when the server answered.
    """

    def __init__(
        self,
        config: OllamaConfig | None = None,
        http_client: httpx.Client | None = None,
    ):
        """Initialize Ollama client with configuration (``http_client`` is injectable for tests)."""
        self.config = config or OllamaConfig()
        self.base_url = self.config.base_url.rstrip("/")
        self.client = http_client or httpx.Client(timeout=self.config.timeout_seconds)
        self._ollama_available = False
        self.available_models: list[str] = []
        self._verify_connection()

    def _verify_connection(self) -> bool:
        """Verify Ollama server is running and the configured model is available."""
        try:
            response = self.client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            # Check that the configured model is installed
            tags_data = response.json()
            available_models = [m.get("name", "") for m in tags_data.get("models", [])]
            self.available_models = available_models
            self._ollama_available = True
            if self.config.model_name not in available_models:
                logger.warning(missing_model_message(self.config.model_name, available_models))
            else:
                logger.info(f"Ollama connected: model '{self.config.model_name}' available")
            return True
        except Exception as e:
            logger.warning(
                f"Cannot connect to Ollama at {self.base_url}. "
                f"LLM-dependent agents will gracefully degrade. Error: {e}"
            )
            self._ollama_available = False
            return False

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """
        Generate text using Ollama.

        Args:
            prompt: User input prompt
            system_prompt: Optional system instruction
            temperature: Optional override for temperature

        Returns:
            Generated text response with any ``<think>`` blocks removed
        """
        temp = temperature if temperature is not None else self.config.temperature

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        options: dict = {
            "temperature": temp,
            "top_p": self.config.top_p,
            "top_k": self.config.top_k,
            "num_ctx": self.config.num_ctx,
            "num_gpu": self.config.num_gpu,
            # Cap reply length so a runaway generation cannot hit the HTTP timeout.
            "num_predict": self.config.max_tokens,
        }
        if self.config.seed is not None:
            options["seed"] = self.config.seed
        payload: dict = {
            "model": self.config.model_name,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if self.config.json_format:
            payload["format"] = "json"
        if self.config.think is not None:
            payload["think"] = self.config.think

        try:
            response = self.client.post(f"{self.base_url}/api/chat", json=payload)
            if response.status_code == 404 and "not found" in response.text.lower():
                raise RuntimeError(
                    "Ollama API error: "
                    + missing_model_message(self.config.model_name, self.available_models)
                )
            response.raise_for_status()
            result = response.json()
            return strip_think_blocks(result.get("message", {}).get("content", ""))
        except httpx.HTTPError as e:
            raise RuntimeError(f"Ollama API error: {e}") from e
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Failed to parse Ollama response: {e}") from e

    def embed(self, text: str) -> list[float]:
        """
        Generate embeddings using Ollama.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        payload = {
            "model": self.config.model_name,
            "prompt": text,
        }

        try:
            response = self.client.post(f"{self.base_url}/api/embed", json=payload)
            response.raise_for_status()
            result = response.json()
            return result.get("embedding", [])
        except Exception as e:
            raise RuntimeError(f"Embedding generation failed: {e}") from e

    def close(self) -> None:
        """Close HTTP client."""
        self.client.close()


# ============================================================================
# LLM Configuration Factory
# ============================================================================


def _env_number(name: str, default: str, cast: type) -> int | float:
    raw = os.getenv(name, "").strip() or default
    try:
        return cast(raw)
    except ValueError as e:
        raise ValueError(f"{name}={raw!r} is not a valid {cast.__name__}") from e


def get_ollama_config() -> OllamaConfig:
    """
    Load Ollama config from environment variables.

    ``OLLAMA_BASE_URL``, ``OLLAMA_MODEL`` (default ``qwen3:0.6b``),
    ``OLLAMA_TEMPERATURE`` (default 0.7), ``OLLAMA_SEED`` (default: none),
    ``OLLAMA_MAX_TOKENS`` and ``OLLAMA_NUM_CTX``. Empty values mean "default".
    """
    seed_raw = os.getenv("OLLAMA_SEED", "").strip()
    return OllamaConfig(
        base_url=os.getenv("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434",
        model_name=os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_MODEL,
        temperature=_env_number("OLLAMA_TEMPERATURE", str(DEFAULT_TEMPERATURE), float),
        seed=_env_number("OLLAMA_SEED", seed_raw, int) if seed_raw else None,
        max_tokens=_env_number("OLLAMA_MAX_TOKENS", "1024", int),
        num_ctx=_env_number("OLLAMA_NUM_CTX", "4096", int),
    )


def get_ollama_client() -> OllamaClient:
    """Create an Ollama client from environment config (a new instance on every call)."""
    config = get_ollama_config()
    return OllamaClient(config)


# ============================================================================
# System Prompts for Specialized Agents
# ============================================================================

SYSTEM_PROMPTS = {
    "data_collector": """You are a Data Collector Agent for sprint intelligence.
Your role is to gather and organize GitHub data (issues, PRs, commits) for sprint analysis.
Be methodical, handle errors gracefully, and cache responses to minimize API calls.
Format all responses as structured JSON when possible.""",
    "feature_engineer": """You are a Feature Engineering Agent specializing in sprint metrics.
Extract patterns from raw GitHub data: velocity gaps, blocker detection, team sentiment, code churn.
Normalize and validate all metrics. Flag anomalies for manual review.
Return numeric features as JSON objects with clear field names.""",
    "llm_reasoner": """You are an LLM Reasoning Agent for sprint completion prediction.
Analyze sprint metrics, similar historical sprints (RAG context), and risk indicators.
Provide structured JSON output with completion probability, health status, and analysis.
Base all predictions on concrete evidence from the data.""",
    "risk_assessor": """You are a Risk Assessment Agent for sprint blockers and delays.
Identify specific risks (stalled issues, velocity gaps, team burnout, build failures).
Score each risk by severity and likelihood. Cite specific issue numbers and metrics.
Return a prioritized list of risks in JSON format.""",
    "recommender": """You are a Recommendation Agent for sprint interventions.
Generate detailed, actionable recommendations based on identified risks and historical precedent.
Reference similar past sprints and cite concrete evidence URLs or sprint IDs.
Each recommendation must include why-now rationale, execution steps, and expected KPI impact.
Prioritize by expected impact and feasibility.""",
    "explainer": """You are an Explainer Agent for sprint intelligence insights.
Translate technical metrics and predictions into clear narratives for project managers.
Always cite evidence: specific issue numbers, PRs, commits, metrics, and historical comparisons.
Explain not just what was predicted, but why the model reached that forecast and what actions matter most next.
Write structured summaries with explicit sections and concrete references.""",
}
