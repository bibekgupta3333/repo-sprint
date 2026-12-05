"""
Main entry point for sprint intelligence deep agent system.
Supports CLI and API modes with LangChain DeepAgents orchestration.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from sprint_agents.llm_config import get_ollama_client, get_ollama_config
from sprint_agents.orchestrator import create_orchestrator
from sprint_agents.state import OrchestratorState
from sprint_agents.tools import sanitize_result_payload
from sprint_eval.harness import run_research_harness

logger = logging.getLogger(__name__)

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


# ============================================================================
# CLI Interface
# ============================================================================


def run_sprint_analysis(
    repository_urls: list[str],
    sprint_id: str | None = None,
    milestone_data: dict | None = None,
    output_file: str | None = None,
) -> dict:
    """
    Run complete sprint intelligence analysis on specified repositories.

    Args:
        repository_urls: List of GitHub repository URLs (e.g., ["owner/repo"])
        sprint_id: Optional sprint/milestone identifier
        milestone_data: Optional milestone metadata from GitHub API
        output_file: Optional path to save results JSON

    Returns:
        Dictionary with analysis results
    """
    logger.info("=" * 80)
    logger.info("SPRINT INTELLIGENCE ANALYSIS")
    logger.info("=" * 80)
    logger.info(f"Repositories: {repository_urls}")
    logger.info(f"Sprint ID: {sprint_id or 'Not specified'}")

    # Initialize state
    state = OrchestratorState(
        repositories=repository_urls,
        sprint_id=sprint_id,
        milestone_data=milestone_data or {},
    )

    try:
        # Create and run orchestrator
        logger.info("\nInitializing orchestrator...")
        orchestrator = create_orchestrator()

        logger.info("Executing agent workflow...")
        final_state = orchestrator.invoke(state)

        # Prepare results
        analysis_dict = final_state.sprint_analysis or {}
        results = {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "sprint_id": final_state.sprint_id,
            "repositories": final_state.repositories,
            "analysis": {
                "completion_probability": analysis_dict.get("completion_probability"),
                "health_status": analysis_dict.get("health_status"),
                "risks_count": len(final_state.identified_risks),
                "recommendations_count": len(final_state.recommendations),
            },
            "narrative": final_state.narrative_explanation,
            "run_metrics": final_state.run_metrics,
            "run_metrics_artifact": final_state.run_metrics_artifact,
            "risks": [r.dict() if hasattr(r, "dict") else r for r in final_state.identified_risks],
            "recommendations": [
                r.dict() if hasattr(r, "dict") else r for r in final_state.recommendations
            ],
            "execution_logs": final_state.execution_logs,
            "errors": final_state.errors,
        }
        results = sanitize_result_payload(results)

        # Save output if requested
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"\nResults saved to {output_file}")

        logger.info("\n" + "=" * 80)
        logger.info("ANALYSIS COMPLETE")
        logger.info("=" * 80)
        logger.info(f"Completion Probability: {results['analysis']['completion_probability']:.1f}%")
        logger.info(f"Health Status: {results['analysis']['health_status']}")
        logger.info(f"Risks Identified: {results['analysis']['risks_count']}")
        logger.info(f"Recommendations: {results['analysis']['recommendations_count']}")
        logger.info(f"Run metrics artifact: {results.get('run_metrics_artifact')}")

        return results

    except Exception as e:
        logger.error(f"\nAnalysis failed: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "timestamp": datetime.now().isoformat(),
            "error": str(e),
        }


# ============================================================================
# CLI Commands
# ============================================================================


class AnalyzeCommand:
    """``analyze``: run the full agent workflow on one or more repositories."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Sprint Intelligence Analysis")
        parser.add_argument(
            "repositories",
            nargs="+",
            help="GitHub repository URLs (e.g., owner/repo)",
        )
        parser.add_argument(
            "-s",
            "--sprint-id",
            help="Sprint or milestone identifier",
        )
        parser.add_argument(
            "-o",
            "--output",
            help="Output file for results (JSON)",
        )
        parser.add_argument(
            "--config-only",
            action="store_true",
            help="Show configuration and exit",
        )
        return parser

    def run(self, args: argparse.Namespace) -> int:
        if args.config_only:
            self._print_config()
            return 0

        results = run_sprint_analysis(
            repository_urls=args.repositories,
            sprint_id=args.sprint_id,
            output_file=args.output,
        )
        self._print_summary(results)
        return 0

    @staticmethod
    def _print_config() -> None:
        print("\n" + "=" * 80)
        print("CONFIGURATION")
        print("=" * 80)
        config = get_ollama_config()
        print(f"Ollama Base URL: {config.base_url}")
        print(f"Model: {config.model_name}")
        print(f"Temperature: {config.temperature}")
        print(f"Max Context: {config.num_ctx}")
        print(f"GPU Layers: {config.num_gpu}")

    @staticmethod
    def _print_summary(results: dict) -> None:
        if results["status"] != "success":
            print(f"Error: {results.get('error', 'Unknown error')}")
            return
        analysis = results.get("analysis", {})
        print("\nSummary:")
        print(f"  Completion: {analysis.get('completion_probability', 'N/A')}%")
        print(f"  Status: {analysis.get('health_status', 'N/A')}")
        print(f"  Risks: {analysis.get('risks_count', 0)}")
        print(f"  Recommendations: {analysis.get('recommendations_count', 0)}")

        narrative = results.get("narrative", "")
        if narrative:
            print(f"\nNarrative:\n{narrative}")


class HealthCheckCommand:
    """``health-check``: verify the Ollama connection and core dependencies."""

    DEPENDENCIES = (("langgraph", "LangGraph"), ("chromadb", "ChromaDB"), ("pydantic", "Pydantic"))

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        return argparse.ArgumentParser(description="Check system health")

    def run(self, args: argparse.Namespace) -> int:
        print("\n" + "=" * 80)
        print("SPRINT INTELLIGENCE SYSTEM HEALTH CHECK")
        print("=" * 80)
        self._check_ollama()
        for module, label in self.DEPENDENCIES:
            self._check_import(module, label)
        print("\n" + "=" * 80)
        return 0

    @staticmethod
    def _check_ollama() -> None:
        try:
            config = get_ollama_config()
            client = get_ollama_client()
            client.close()
            print("✓ Ollama connection: OK")
            print(f"  Model: {config.model_name}")
            print(f"  Endpoint: {config.base_url}")
        except Exception as e:
            print("✗ Ollama connection: FAILED")
            print(f"  Error: {e}")

    @staticmethod
    def _check_import(module: str, label: str) -> None:
        try:
            __import__(module)
            print(f"✓ {label}: OK")
        except ImportError:
            print(f"✗ {label}: NOT INSTALLED")


class ResearchHarnessCommand:
    """``research-harness``: run the objective-level research harness."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Run objective-level research harness")
        parser.add_argument(
            "-o",
            "--output",
            default="artifacts/research/research_harness.json",
            help="Output path for harness artifact JSON",
        )
        parser.add_argument(
            "--claim-output",
            default="artifacts/research/research_claim_report.json",
            help="Output path for strict-only claim report JSON",
        )
        return parser

    def run(self, args: argparse.Namespace) -> int:
        result = run_research_harness(args.output, args.claim_output)
        print("\nResearch Harness Summary")
        print(f"  Mode: {result.get('mode')}")
        print(f"  Status: {result.get('status')}")
        print(f"  Passed: {result.get('passed_objectives')}/{result.get('total_objectives')}")
        print(f"  Claim Ready: {result.get('claim_ready')}")
        print(f"  Artifact: {result.get('artifact_path')}")
        print(f"  Claim Artifact: {result.get('claim_artifact_path')}")

        failed_gates = [g for g in result.get("acceptance_gates", []) if not g.get("passed")]
        if failed_gates:
            print("  Failed Gates:")
            for gate in failed_gates:
                print(f"    - {gate.get('name')}")
        return 0


# ============================================================================
# Main & Entry Point
# ============================================================================

COMMANDS = {
    "analyze": AnalyzeCommand,
    "health-check": HealthCheckCommand,
    "research-harness": ResearchHarnessCommand,
}

USAGE = """Usage: python -m sprint_cli.agent_cli [command] [args...]

Commands:
  analyze [repos...]    Analyze repository sprint
  health-check          Check system health
  research-harness      Run objective-level research validation

Example:
  python -m sprint_cli.agent_cli analyze owner/repo"""


def main(argv: list[str] | None = None) -> int:
    """Subcommand dispatcher: ``analyze``, ``health-check``, ``research-harness``.

    No arguments prints usage and returns 1; ``-h``/``--help`` prints usage and returns 0.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(USAGE)
        return 1
    if argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0

    command_cls = COMMANDS.get(argv[0])
    if command_cls is None:
        print(f"Unknown command: {argv[0]}")
        return 1

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    command = command_cls()
    # health-check never took arguments; extra ones were silently ignored.
    rest = [] if argv[0] == "health-check" else argv[1:]
    return command.run(command.build_parser().parse_args(rest))


if __name__ == "__main__":
    raise SystemExit(main())
