#!/usr/bin/env python3
"""Check that a local Ollama server is up, the configured model is installed, and it answers."""

from __future__ import annotations

import argparse
import os

import httpx

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:0.6b"
# The first request after a model is (re)loaded can take tens of seconds on CPU.
DEFAULT_TIMEOUT = 120.0


class OllamaHealthCheck:
    """Probe ``/api/tags``, ``/api/chat`` and ``/api/generate`` and print the result.

    ``http_post``/``http_get`` are injectable so the check can be exercised without a server.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        http_post=httpx.post,
        timeout: float = DEFAULT_TIMEOUT,
        http_get=httpx.get,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._post = http_post
        self._get = http_get
        self.timeout = timeout

    def run(self) -> bool:
        """Probe both generation endpoints; True when ``/api/chat`` answered 200."""
        chat_ok = self.check_chat()
        self.check_generate()
        return chat_ok

    def check_models(self) -> bool:
        """List installed models; False (with a ``ollama pull`` hint) if ``model`` is missing."""
        print(f"Checking Ollama at {self.base_url} for model '{self.model}'...")
        try:
            response = self._get(f"{self.base_url}/api/tags", timeout=self.timeout)
            response.raise_for_status()
            installed = [m.get("name", "") for m in response.json().get("models", [])]
        except Exception as e:
            print(f"✗ Ollama server not reachable at {self.base_url}: {e}")
            print("  Start it with: ollama serve")
            return False

        print(f"  Installed models: {', '.join(installed) if installed else 'none'}")
        if self.model not in installed:
            print(f"✗ Model '{self.model}' is not installed.")
            print(f"  Run: ollama pull {self.model}")
            print("  (or set OLLAMA_MODEL / --model to one of the installed models)")
            return False
        print(f"✓ Model '{self.model}' is installed")
        return True

    def check_chat(self) -> bool:
        print("\nTesting /api/chat endpoint...")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
            "think": False,
        }
        try:
            response = self._post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            print(f"✓ /api/chat: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"  Response: {result.get('message', {}).get('content', '')[:100]}")
                return True
            print(f"  Error: {response.text[:200]}")
        except Exception as e:
            print(f"✗ /api/chat failed: {e}")
        return False

    def check_generate(self) -> bool:
        # Older API
        print("\nTesting /api/generate endpoint...")
        payload = {"model": self.model, "prompt": "Hello", "stream": False, "think": False}
        try:
            response = self._post(
                f"{self.base_url}/api/generate", json=payload, timeout=self.timeout
            )
            print(f"✓ /api/generate: {response.status_code}")
            if response.status_code == 200:
                result = response.json()
                print(f"  Response: {result.get('response', '')[:100]}")
                return True
        except Exception as e:
            print(f"✗ /api/generate failed: {e}")
        return False


class CheckOllamaCommand:
    """``check_ollama``: CLI health check for a local Ollama server (exit 1 on failure)."""

    @staticmethod
    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "--base-url",
            default=os.getenv("OLLAMA_BASE_URL") or DEFAULT_BASE_URL,
            help="Ollama server URL (default: $OLLAMA_BASE_URL or %(default)s)",
        )
        parser.add_argument(
            "--model",
            default=os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL,
            help="Model name to probe (default: $OLLAMA_MODEL or %(default)s)",
        )
        parser.add_argument(
            "--timeout", type=float, default=DEFAULT_TIMEOUT, help="Per-request timeout (s)"
        )
        return parser

    def run(self, args: argparse.Namespace) -> int:
        check = OllamaHealthCheck(base_url=args.base_url, model=args.model, timeout=args.timeout)
        if not check.check_models():
            return 1
        return 0 if check.run() else 1


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m sprint_cli.check_ollama``."""
    command = CheckOllamaCommand()
    return command.run(command.build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
