"""Analyze downloaded GitHub repository data."""

from __future__ import annotations

import argparse
from pathlib import Path

from sprint_common.ingest.core import Analyzer
from sprint_common.paths import DATA_DIR

USAGE = """
Usage: python -m sprint_cli.analyze_data [options]

Description:
  Analyze downloaded GitHub repository data and show statistics

Options:
  --help          Show this help message and exit
  --dir DIR       Data directory (default: data/raw)

Output:
  Console output with statistics for each repository

Example:
  python -m sprint_cli.analyze_data
  python -m sprint_cli.analyze_data --dir data/raw
    """


class RepoDataAnalyzer:
    """Run :class:`Analyzer` over every raw ``*.json`` file in a directory."""

    def __init__(self, data_dir: str = str(DATA_DIR / "raw"), analyzer_cls=Analyzer) -> None:
        self.data_dir = data_dir
        self._analyzer_cls = analyzer_cls

    def run(self) -> None:
        json_files = sorted(Path(self.data_dir).glob("*.json"))
        if not json_files:
            print(f"No JSON files found in {self.data_dir}")
            return

        for json_file in json_files:
            try:
                self._analyzer_cls(str(json_file)).analyze()
            except Exception as e:
                print(f"Error analyzing {json_file}: {e}")


def analyze_all_repos(data_dir: str = str(DATA_DIR / "raw")) -> None:
    """Analyze all repositories in data directory."""
    RepoDataAnalyzer(data_dir).run()


def show_usage() -> None:
    """Show usage information."""
    print(USAGE)


class AnalyzeDataCommand:
    """``analyze_data``: print statistics for downloaded repository data."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--help", action="store_true", help="Show help message")
        parser.add_argument("--dir", type=str, default=str(DATA_DIR / "raw"), help="Data directory")
        return parser

    def run(self, args: argparse.Namespace) -> int:
        if args.help:
            show_usage()
        else:
            analyze_all_repos(args.dir)
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.analyze_data``."""
    command = AnalyzeDataCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
