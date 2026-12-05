#!/usr/bin/env python3
"""Test Ollama API endpoints to find which one works."""

from __future__ import annotations

import argparse

import httpx

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:0.6b"


class OllamaHealthCheck:
    """Probe ``/api/chat`` and ``/api/generate`` on an Ollama server and print the result.

    ``http_post`` is injectable so the check can be exercised without a server.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        http_post=httpx.post,
        timeout: float = 10,
    ) -> None:
        self.base_url = base_url
        self.model = model
        self._post = http_post
        self.timeout = timeout

    def run(self) -> None:
        self.check_chat()
        self.check_generate()

    def check_chat(self) -> None:
        print("\nTesting /api/chat endpoint...")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        }
        try:
            response = self._post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            print(f"✓ /api/chat: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"  Response: {result.get('message', {}).get('content', '')[:100]}")
            else:
                print(f"  Error: {response.text[:200]}")
        except Exception as e:
            print(f"✗ /api/chat failed: {e}")

    def check_generate(self) -> None:
        # Older API
        print("\nTesting /api/generate endpoint...")
        payload = {"model": self.model, "prompt": "Hello", "stream": False}
        try:
            response = self._post(
                f"{self.base_url}/api/generate", json=payload, timeout=self.timeout
            )
            print(f"✓ /api/generate: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"  Response: {result.get('response', '')[:100]}")
        except Exception as e:
            print(f"✗ /api/generate failed: {e}")


class CheckOllamaCommand:
    """``check_ollama``: CLI health check for a local Ollama server."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Ollama server URL")
        parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name to probe")
        return parser

    def run(self, args: argparse.Namespace) -> int:
        OllamaHealthCheck(base_url=args.base_url, model=args.model).run()
        return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.check_ollama``."""
    command = CheckOllamaCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
