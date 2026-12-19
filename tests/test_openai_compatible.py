"""
An OpenAI-compatible server is the only thing a tool may require.

The default backend speaks ``/v1/chat/completions``, so llama.cpp, vLLM,
LM Studio, SGLang, TGI, Ollama under ``/v1`` and the cloud providers all serve
the suite. These tests pin what that promise needs: text, images, streaming,
embeddings, a server that refuses a field, a model that answers in typed
parts, a local server priced at zero, and the ``server`` helpers tools build
their calls with. Every request is mocked.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from best_engine_ai_helper import config as _config
from best_engine_ai_helper import llm as _llm
from best_engine_ai_helper import observe as _observe
from best_engine_ai_helper import server as _server

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 16


@pytest.fixture(autouse=True)
def _openai_route(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Only BEST_LLM_BACKEND=openai is set; every other setting is a default."""
    for var in (
        "BEST_LLM_BACKEND",
        "SPREZZATURE_LLM_BACKEND",
        "BEST_LLM_BASE_URL",
        "SPREZZATURE_LLM_BASE_URL",
        "OLLAMA_URL",
        "BEST_LLM_API_KEY",
        "SPREZZATURE_LLM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(_config, "load_config", lambda: {})
    monkeypatch.setenv("BEST_LLM_BACKEND", "openai")


def _answer(status: int, body: dict[str, Any] | None = None, text: str = "") -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.text = text
    r.json.return_value = body or {}
    if status >= 400:
        r.raise_for_status.side_effect = requests.HTTPError(f"{status}")
    else:
        r.raise_for_status.return_value = None
    return r


def test_the_default_backend_stays_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BEST_LLM_BACKEND")
    assert _config.backend() == "ollama"
    # An OpenAI-compatible server is opt-in, through BEST_LLM_BACKEND=openai.
    assert _config.base_url() == "http://localhost:11434"


def test_ollama_url_is_read_as_the_last_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_URL", "http://box:11434")
    assert _config.base_url() == "http://box:11434"
    monkeypatch.setenv("BEST_LLM_BASE_URL", "http://localhost:8080")
    assert _config.base_url() == "http://localhost:8080"


def test_text_and_images_go_to_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[dict[str, Any]] = []

    def post(url: str, json: Any = None, headers: Any = None, timeout: Any = None) -> MagicMock:
        sent.append({"url": url, "json": json, "headers": headers})
        return _answer(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setenv("BEST_LLM_API_KEY", "k")
    assert _llm.chat("hello", model="m") == "ok"
    assert _llm.chat("look", images=[_JPEG, _PNG], model="m") == "ok"

    assert sent[0]["url"] == "http://localhost:11434/v1/chat/completions"
    assert sent[0]["headers"]["Authorization"] == "Bearer k"
    parts = sent[1]["json"]["messages"][-1]["content"]
    # Each image carries its real type; a strict server rejects a mislabel.
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert parts[2]["image_url"]["url"].startswith("data:image/png;base64,")


def test_a_refused_field_is_dropped_one_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mistral 5 Nano takes temperature 1.0 only; some servers know no json_schema."""
    payloads: list[dict[str, Any]] = []
    replies = [
        _answer(400, text="temperature must be 1.0 for this model"),
        _answer(400, text="unknown response_format type json_schema"),
        _answer(200, {"choices": [{"message": {"content": '{"a": 1}'}}]}),
    ]

    def post(url: str, json: Any = None, headers: Any = None, timeout: Any = None) -> MagicMock:
        payloads.append(dict(json))
        return replies.pop(0)

    monkeypatch.setattr(requests, "post", post)
    out = _llm.chat("x", model="m", json_schema={"type": "object"})
    assert out == {"a": 1}
    assert "temperature" in payloads[0] and "temperature" not in payloads[1]
    assert payloads[1]["response_format"]["type"] == "json_schema"
    assert payloads[2]["response_format"] == {"type": "json_object"}


def test_typed_parts_keep_the_answer_and_drop_the_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Bonjour"}]
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _answer(200, {"choices": [{"message": {"content": content}}]}),
    )
    assert _llm.chat("x", model="m") == "Bonjour"


class _SSE:
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self.status_code = 200
        self.text = ""
        self.closed = False

    def raise_for_status(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    def iter_lines(self, decode_unicode: bool = True) -> Any:
        yield from self._lines


def test_streaming_reads_server_sent_events(monkeypatch: pytest.MonkeyPatch) -> None:
    def chunk(text: str) -> str:
        return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]})

    lines = [
        ": keep-alive",
        chunk("Bon"),
        chunk("jour"),
        "data: "
        + json.dumps({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}}),
        "data: [DONE]",
    ]
    captured: dict[str, Any] = {}

    def post(
        url: str, json: Any = None, headers: Any = None, timeout: Any = None, stream: Any = None
    ) -> _SSE:
        captured.update(url=url, json=json)
        return _SSE(lines)

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(requests, "post", post)
    _llm.add_observer(events.append)
    try:
        assert list(_llm.chat_stream("salut", model="m", safety=False)) == ["Bon", "jour"]
    finally:
        _llm.clear_observers()
    assert captured["url"].endswith("/v1/chat/completions") and captured["json"]["stream"] is True
    assert events[-1]["ok"] is True and events[-1]["out_tokens"] == 2


def test_embeddings_use_v1_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def post(url: str, json: Any = None, headers: Any = None, timeout: Any = None) -> MagicMock:
        sent.update(url=url, json=json)
        return _answer(200, {"data": [{"embedding": [0.5, 1]}]})

    monkeypatch.setattr(requests, "post", post)
    assert _llm.embed("hi", model="bge-m3") == [0.5, 1.0]
    assert sent["url"].endswith("/v1/embeddings") and sent["json"]["input"] == "hi"


def test_a_local_server_costs_nothing_whatever_its_wire_format() -> None:
    event = {"backend": "openai", "model": "gpt-4o", "local": True, "in_chars": 4, "out_chars": 4}
    assert _observe.estimate_cost_usd(event) == 0.0


def test_server_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, headers=None, timeout=None: _answer(200, {"data": [{"id": "mistral-5-nano"}]}),
    )
    served = _server.served_models("http://localhost:8080")
    assert served == ["mistral-5-nano"]
    # One model held: the server's choice wins over a default tag.
    assert _server.pick_model("qwen3-vl:8b", served) == "mistral-5-nano"

    def down(url: str, headers: Any = None, timeout: Any = None) -> MagicMock:
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "get", down)
    assert _server.served_models("http://localhost:8080") is None

    e = _server.engine(text="t", vision="v", base_url="http://localhost:8080/")
    assert e == {
        "backend": "openai",
        "base_url": "http://localhost:8080",
        "llm": {"model": "t"},
        "vlm": {"model": "v"},
    }
