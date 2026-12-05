"""Umbrella entry point: ``python -m sprint_cli <command> [args...]``.

Each command is also runnable on its own as ``python -m sprint_cli.<module>``.
"""

from __future__ import annotations

import importlib
import sys

# command name -> module under sprint_cli (each exposes ``main(argv) -> int``)
COMMANDS: dict[str, str] = {
    "ingest": "ingest",
    "ingest-local": "ingest_local",
    "ingest-batch": "ingest_batch_repos",
    "org-pipeline": "run_org_pipeline",
    "prepare-training": "prepare_training_data",
    "analyze-data": "analyze_data",
    "process-data": "process_data",
    "agent": "agent_cli",
    "check-ollama": "check_ollama",
}


def usage() -> str:
    """Return the umbrella help text."""
    lines = ["Usage: python -m sprint_cli <command> [args...]", "", "Commands:"]
    lines += [f"  {name:<18} python -m sprint_cli.{module}" for name, module in COMMANDS.items()]
    lines += ["", "Run `python -m sprint_cli <command> --help` for command options."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Dispatch to ``sprint_cli.<module>.main`` for the requested command."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return 0 if argv else 1

    name, rest = argv[0], argv[1:]
    # Accept module names too, e.g. ``run_org_pipeline``.
    module = COMMANDS.get(name) or (name if name in COMMANDS.values() else None)
    if module is None:
        print(f"Unknown command: {name}\n")
        print(usage())
        return 2

    sys.argv[0] = f"python -m sprint_cli {name}"  # nicer argparse ``prog`` in help text
    return importlib.import_module(f"sprint_cli.{module}").main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
