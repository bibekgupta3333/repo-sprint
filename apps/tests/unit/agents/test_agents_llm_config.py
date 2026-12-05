"""OllamaClient tests. All HTTP goes through httpx.MockTransport; Ollama is never called."""

from __future__ import annotations

import json

import httpx
import pytest

from sprint_agents import llm_config
from sprint_agents.llm_config import (
    SYSTEM_PROMPTS,
    OllamaClient,
    OllamaConfig,
    get_ollama_client,
    get_ollama_config,
    strip_think_blocks,
)

_REAL_CLIENT = httpx.Client


@pytest.fixture
def mock_http(monkeypatch):
    """Route every httpx.Client created by llm_config through a recording handler."""
    requests: list[httpx.Request] = []
    routes: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        route = routes.get(request.url.path)
        if isinstance(route, Exception):
            raise route
        if callable(route):
            return route(request)
        if route is None:
            return httpx.Response(404, json={"error": "not found"})
        return httpx.Response(200, json=route)

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return _REAL_CLIENT(*args, **kwargs)

    monkeypatch.setattr(llm_config.httpx, "Client", client_factory)
    return requests, routes


def test_generate_posts_chat_payload_and_returns_content(mock_http):
    requests, routes = mock_http
    routes["/api/tags"] = {"models": [{"name": "qwen3:0.6b"}]}
    routes["/api/chat"] = {"message": {"content": "hello"}}

    client = OllamaClient(OllamaConfig(base_url="http://ollama.test/"))
    assert client.base_url == "http://ollama.test"
    assert client.generate("prompt text", system_prompt="sys", temperature=0.1) == "hello"

    chat = requests[-1]
    assert chat.method == "POST" and chat.url.path == "/api/chat"
    assert json.loads(chat.content) == {
        "model": "qwen3:0.6b",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "prompt text"},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "top_k": 40,
            "num_ctx": 4096,
            "num_gpu": 0,
            "num_predict": 1024,
        },
        "format": "json",
        "think": False,
    }


def test_generate_without_system_prompt_uses_config_temperature(mock_http):
    requests, routes = mock_http
    routes["/api/tags"] = {"models": []}
    routes["/api/chat"] = {"message": {}}

    client = OllamaClient(OllamaConfig(base_url="http://ollama.test", temperature=0.3))
    assert client.generate("p") == ""
    body = json.loads(requests[-1].content)
    assert body["messages"] == [{"role": "user", "content": "p"}]
    assert body["options"]["temperature"] == 0.3


def test_unreachable_server_degrades_and_generate_raises_runtime_error(mock_http):
    _, routes = mock_http
    routes["/api/tags"] = httpx.ConnectError("refused")
    routes["/api/chat"] = httpx.ConnectError("refused")

    client = OllamaClient(OllamaConfig(base_url="http://ollama.test"))
    assert client._ollama_available is False
    with pytest.raises(RuntimeError, match="Ollama API error"):
        client.generate("p")
    client.close()


def test_http_error_status_becomes_runtime_error(mock_http):
    _, routes = mock_http
    routes["/api/tags"] = {"models": []}
    routes["/api/chat"] = lambda request: httpx.Response(500, json={})

    client = OllamaClient(OllamaConfig(base_url="http://ollama.test"))
    with pytest.raises(RuntimeError, match="Ollama API error"):
        client.generate("p")


def test_embed_posts_prompt_and_wraps_errors(mock_http):
    requests, routes = mock_http
    routes["/api/tags"] = {"models": []}
    routes["/api/embed"] = {"embedding": [0.1, 0.2]}

    client = OllamaClient(OllamaConfig(base_url="http://ollama.test"))
    assert client.embed("text") == [0.1, 0.2]
    assert json.loads(requests[-1].content) == {"model": "qwen3:0.6b", "prompt": "text"}

    routes["/api/embed"] = lambda request: httpx.Response(500)
    with pytest.raises(RuntimeError, match="Embedding generation failed"):
        client.embed("text")


def test_get_ollama_config_reads_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://h:1")
    monkeypatch.setenv("OLLAMA_MODEL", "m")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.2")
    monkeypatch.setenv("OLLAMA_MAX_TOKENS", "64")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
    config = get_ollama_config()
    assert (config.base_url, config.model_name, config.temperature) == ("http://h:1", "m", 0.2)
    assert (config.max_tokens, config.num_ctx, config.timeout_seconds) == (64, 2048, 120)


def test_get_ollama_config_defaults(monkeypatch):
    for name in [
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "OLLAMA_TEMPERATURE",
        "OLLAMA_MAX_TOKENS",
        "OLLAMA_SEED",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    assert get_ollama_config() == OllamaConfig()


def test_get_ollama_client_uses_env_config(mock_http, monkeypatch):
    _, routes = mock_http
    routes["/api/tags"] = {"models": []}
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://env.test")
    client = get_ollama_client()
    assert isinstance(client, OllamaClient)
    assert client.base_url == "http://env.test"


def test_config_forbids_unknown_fields():
    with pytest.raises(ValueError):
        OllamaConfig(unknown=1)


def test_system_prompts_keys_are_stable():
    assert sorted(SYSTEM_PROMPTS) == [
        "data_collector",
        "explainer",
        "feature_engineer",
        "llm_reasoner",
        "recommender",
        "risk_assessor",
    ]
    assert SYSTEM_PROMPTS["llm_reasoner"].startswith("You are an LLM Reasoning Agent")


def test_injected_http_client_is_used():
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path == "/api/chat":
            return httpx.Response(200, json={"message": {"content": "ok"}})
        return httpx.Response(200, json={"models": []})

    http = _REAL_CLIENT(transport=httpx.MockTransport(handler))
    client = OllamaClient(OllamaConfig(base_url="http://x.test"), http_client=http)
    assert client.client is http
    assert client.generate("p") == "ok"
    assert seen == ["/api/tags", "/api/chat"]


def test_get_ollama_config_seed_and_empty_values(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "")
    monkeypatch.setenv("OLLAMA_SEED", "7")
    config = get_ollama_config()
    assert (config.model_name, config.temperature, config.seed) == ("qwen3:0.6b", 0.7, 7)
    monkeypatch.delenv("OLLAMA_SEED")
    assert get_ollama_config().seed is None
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "warm")
    with pytest.raises(ValueError, match="OLLAMA_TEMPERATURE='warm' is not a valid float"):
        get_ollama_config()


def test_seed_is_sent_and_format_think_can_be_disabled(mock_http):
    requests, routes = mock_http
    routes["/api/tags"] = {"models": [{"name": "qwen3:0.6b"}]}
    routes["/api/chat"] = {"message": {"content": "{}"}}
    client = OllamaClient(
        OllamaConfig(base_url="http://ollama.test", seed=3, json_format=False, think=None)
    )
    client.generate("p")
    body = json.loads(requests[-1].content)
    assert body["options"]["seed"] == 3
    assert "format" not in body and "think" not in body


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('<think>{"a": 1} hmm</think>\n{"b": 2}', '{"b": 2}'),
        ("<THINK>still thinking {", ""),
        ('{"plain": true}', '{"plain": true}'),
        ("", ""),
    ],
)
def test_strip_think_blocks(raw, expected):
    assert strip_think_blocks(raw) == expected


def test_generate_strips_think_blocks(mock_http):
    _, routes = mock_http
    routes["/api/tags"] = {"models": [{"name": "qwen3:0.6b"}]}
    routes["/api/chat"] = {"message": {"content": '<think>{"x": 0}</think>{"ok": 1}'}}
    client = OllamaClient(OllamaConfig(base_url="http://ollama.test"))
    assert client.generate("p") == '{"ok": 1}'


def test_missing_model_error_lists_installed_models_and_pull_hint(mock_http):
    _, routes = mock_http
    routes["/api/tags"] = {"models": [{"name": "gemma3:1b"}]}
    routes["/api/chat"] = lambda request: httpx.Response(
        404, json={"error": "model 'qwen3:0.6b' not found"}
    )
    client = OllamaClient(OllamaConfig(base_url="http://ollama.test"))
    assert client._ollama_available is True
    assert client.available_models == ["gemma3:1b"]
    with pytest.raises(RuntimeError, match=r"installed: gemma3:1b.*ollama pull qwen3:0.6b"):
        client.generate("p")
