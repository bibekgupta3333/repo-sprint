"""Process downloaded data and extract features for agents."""

from __future__ import annotations

import argparse
from pathlib import Path

from sprint_common.ingest.core import Processor
from sprint_common.paths import DATA_DIR

USAGE = """
Usage: python -m sprint_cli.process_data [options]

Description:
  Extract features from raw repository data for agent analysis

Options:
  --help           Show this help message and exit
  --input DIR      Input directory with raw data (default: data/raw)
  --output DIR     Output directory for processed data (default: data/processed)

Output:
  JSON files with extracted features:
    - Issue features (state, days open, labels)
    - PR features (additions, deletions, state)
    - Activity timeline
    - Contributor statistics

Example:
  python -m sprint_cli.process_data
  python -m sprint_cli.process_data --input data/raw --output data/processed
    """


class RepoDataProcessor:
    """Run :class:`Processor` over every raw ``*.json`` file and save the results."""

    def __init__(
        self,
        data_dir: str = str(DATA_DIR / "raw"),
        output_dir: str = str(DATA_DIR / "processed"),
        processor_cls=Processor,
    ) -> None:
        self.data_dir = data_dir
        self.output_dir = output_dir
        self._processor_cls = processor_cls

    def run(self) -> None:
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        json_files = sorted(Path(self.data_dir).glob("*.json"))
        if not json_files:
            print(f"No JSON files found in {self.data_dir}")
            return

        print(f"\nProcessing {len(json_files)} file(s)...\n")
        for json_file in json_files:
            try:
                processor = self._processor_cls(str(json_file))
                processed = processor.process()
                self._processor_cls.save(processed, self.output_dir)
                print(f"  ✓ {processor.repo_name}")
            except Exception as e:
                print(f"  ✗ Error: {json_file.name}: {e}")

        print()


def process_all_repos(
    data_dir: str = str(DATA_DIR / "raw"), output_dir: str = str(DATA_DIR / "processed")
) -> None:
    """Process all repositories and extract features."""
    RepoDataProcessor(data_dir, output_dir).run()


def show_usage() -> None:
    """Show usage information."""
    print(USAGE)


class ProcessDataCommand:
    """``process_data``: extract agent features from raw repository data."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--help", action="store_true", help="Show help message")
        parser.add_argument(
            "--input", type=str, default=str(DATA_DIR / "raw"), help="Input directory"
        )
        parser.add_argument(
            "--output", type=str, default=str(DATA_DIR / "processed"), help="Output directory"
        )
        return parser

    def run(self, args: argparse.Namespace) -> int:
        if args.help:
            show_usage()
        else:
            process_all_repos(args.input, args.output)
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.process_data``."""
    command = ProcessDataCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
