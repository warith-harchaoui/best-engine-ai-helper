"""
Tests for best_engine_ai_helper.llm.

Every backend call is mocked (requests.post or a fake LangChain class), so no
Ollama or OpenAI server is needed. Each test below is a functional grouping —
multiple related scenarios asserted sequentially in one function — rather
than one test per narrow variation, so the suite stays small while still
exercising every payload shape, error path, and optional-dependency
degradation the module supports.
"""

from __future__ import annotations

import json
import sys
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests

from best_engine_ai_helper import llm as _llm


@pytest.fixture(autouse=True)
def _ollama_unless_a_test_says_otherwise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most tests here exercise Ollama's own protocol, the default backend.

    Pinned through the legacy variable, the lowest env precedence, so a
    backend set on the developer's machine (config.json included) never
    leaks in, while a test that picks a backend with either spelling wins.
    """
    monkeypatch.delenv("BEST_LLM_BACKEND", raising=False)
    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "ollama")


def _resp(json_value: dict[str, Any]) -> MagicMock:
    r = MagicMock()
    r.json.return_value = json_value
    r.raise_for_status.return_value = None
    return r


def test_chat_local_transports_payloads_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ollama: plain prompt, then images without an explicit model select the
    # vision model, with json_schema passed through as Ollama's grammar `format`.
    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "ollama")
    monkeypatch.setenv("SPREZZATURE_LLM_TEXT", "qwen3:8b")
    monkeypatch.setenv("SPREZZATURE_LLM_VISION", "qwen3-vl:72b")

    with patch("requests.post", return_value=_resp({"response": "hello"})) as post:
        assert _llm.chat("say hello", system="be brief") == "hello"
    url, payload = post.call_args[0][0], post.call_args[1]["json"]
    assert "/api/generate" in url
    assert payload["model"] == "qwen3:8b" and payload["prompt"] == "say hello"
    assert payload["stream"] is False and payload["system"] == "be brief"

    schema = {"type": "object", "properties": {"k": {"type": "integer"}}}
    with patch("requests.post", return_value=_resp({"response": '{"k": 1}'})) as post2:
        assert _llm.chat("describe", images=[b"\x89PNG"], json_schema=schema) == {"k": 1}
    p2 = post2.call_args[1]["json"]
    assert p2["model"] == "qwen3-vl:72b" and p2["format"] == schema

    # JSON mode but the model returns non-JSON -> raw string, not a crash.
    with patch("requests.post", return_value=_resp({"response": "not json"})):
        assert _llm.chat("x", json_schema={"type": "object"}) == "not json"
    # A transport failure is translated to RuntimeError.
    with patch("requests.post", side_effect=requests.ConnectionError("no server")):
        with pytest.raises(RuntimeError):
            _llm.chat("x")
    # An unknown backend is a configuration error.
    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "bogus")
    with pytest.raises(ValueError, match="Unknown"):
        _llm.chat("x")

    # OpenAI-compatible: plain prompt, then images become data-URI content
    # parts and json_schema becomes a structured response_format.
    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "openai")
    resp = _resp({"choices": [{"message": {"content": "hi"}}]})
    with patch("requests.post", return_value=resp) as post3:
        assert _llm.chat("hi there") == "hi"
    assert "/v1/chat/completions" in post3.call_args[0][0]

    with patch("requests.post", return_value=resp) as post4:
        _llm.chat("describe", images=[b"\x89PNG"], json_schema={"type": "object"})
    p4 = post4.call_args[1]["json"]
    user = next(m for m in p4["messages"] if m["role"] == "user")
    part = next(p for p in user["content"] if p.get("type") == "image_url")
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    assert p4["response_format"]["type"] == "json_schema"

    # Auth header from SPREZZATURE_LLM_API_KEY, malformed response ->
    # RuntimeError, and a transport timeout -> RuntimeError too.
    monkeypatch.setenv("SPREZZATURE_LLM_API_KEY", "secret")
    captured: dict[str, Any] = {}

    def _capture(*a: Any, **k: Any) -> MagicMock:
        captured.update(k)
        return _resp({"choices": []})  # malformed: no message -> RuntimeError

    with patch("requests.post", _capture):
        with pytest.raises(RuntimeError):
            _llm.chat("x")
    assert captured["headers"]["Authorization"] == "Bearer secret"
    with patch("requests.post", side_effect=requests.Timeout("slow")):
        with pytest.raises(RuntimeError):
            _llm.chat("x")


def test_chat_langchain_backend_observers_and_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "langchain")
    monkeypatch.delenv("SPREZZATURE_LLM_BASE_URL", raising=False)  # default -> :11434 -> ChatOllama

    class _FakeOllamaLLM:
        def __init__(self, **kw: Any) -> None: ...
        def invoke(self, msgs: Any) -> Any:
            return type("Msg", (), {"content": "hi from langchain"})()

    # langchain_ollama / langchain_openai are optional extras not installed
    # here; inject stubs so both URL branches are covered without the real
    # packages.
    fake_ollama_module = ModuleType("langchain_ollama")
    fake_ollama_module.ChatOllama = _FakeOllamaLLM  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_ollama_module)
    assert _llm.chat("hello", system="sys") == "hi from langchain"

    monkeypatch.setenv("SPREZZATURE_LLM_BASE_URL", "http://remote-host:9000")  # -> ChatOpenAI

    class _FakeOpenAI:
        def __init__(self, **kw: Any) -> None: ...
        def invoke(self, msgs: Any) -> Any:
            return type("Msg", (), {"content": '{"ok": true}'})()

    fake_openai_module = ModuleType("langchain_openai")
    fake_openai_module.ChatOpenAI = _FakeOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_openai_module)
    # json_schema on langchain is a portable system-prompt hint; the JSON parses.
    assert _llm.chat("q", json_schema={"type": "object"}) == {"ok": True}
    # Images aren't uniform across langchain backends -> a clear RuntimeError.
    with pytest.raises(RuntimeError, match="Images"):
        _llm.chat("q", images=[b"\x89PNG"])

    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "ollama")
    events: list[dict[str, Any]] = []
    _llm.add_observer(events.append)
    try:
        with patch("requests.post", return_value=_resp({"response": "hi"})):
            _llm.chat("say hi", model="qwen3:8b")
        assert len(events) == 1
        ok_event = events[0]
        assert ok_event["ok"] is True and ok_event["error"] is None
        assert ok_event["backend"] == "ollama" and ok_event["model"] == "qwen3:8b"
        assert ok_event["kind"] == "llm" and ok_event["in_chars"] == len("say hi")
        assert ok_event["out_chars"] == len("hi") and ok_event["latency_ms"] >= 0

        with patch("requests.post", side_effect=requests.ConnectionError("down")):
            with pytest.raises(RuntimeError):
                _llm.chat("x", images=[b"png"])
        assert len(events) == 2
        fail_event = events[1]
        assert fail_event["ok"] is False and "down" in fail_event["error"]
        assert fail_event["kind"] == "vlm" and fail_event["out_chars"] == 0

        # A raising observer must not break the caller.
        _llm.add_observer(lambda e: (_ for _ in ()).throw(RuntimeError("boom")))
        with patch("requests.post", return_value=_resp({"response": "ok"})):
            assert _llm.chat("y") == "ok"
    finally:
        _llm.clear_observers()

    # Embeddings: happy path, missing field -> RuntimeError, unsupported backend.
    with patch("requests.post", return_value=_resp({"embedding": [0.1, 0.2]})):
        assert _llm.embed("hi") == [0.1, 0.2]
    with patch("requests.post", return_value=_resp({})):
        with pytest.raises(RuntimeError):
            _llm.embed("hi")
    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "anthropic")
    with pytest.raises(NotImplementedError):
        _llm.embed("hi")


def test_shape_schema_for_ollama() -> None:
    # A discriminated union of $ref branches is inlined and flattened into one
    # tagged object (Ollama's grammar can't build a oneOf of refs).
    schema = {
        "$defs": {
            "SetTitle": {
                "type": "object",
                "properties": {"op": {"const": "set_title"}, "title": {"type": "string"}},
                "required": ["op", "title"],
            },
            "SortRows": {
                "type": "object",
                "properties": {"op": {"const": "sort_rows"}, "ascending": {"type": "boolean"}},
                "required": ["op", "ascending"],
            },
        },
        "type": "object",
        "properties": {
            "ops": {
                "type": "array",
                "items": {
                    "oneOf": [{"$ref": "#/$defs/SetTitle"}, {"$ref": "#/$defs/SortRows"}],
                    "discriminator": {"propertyName": "op"},
                },
            }
        },
        "required": ["ops"],
    }
    items = _llm._shape_schema_for_ollama(schema)["properties"]["ops"]["items"]
    assert "$defs" not in _llm._shape_schema_for_ollama(schema)
    assert set(items["properties"]) == {"op", "title", "ascending"}
    assert set(items["properties"]["op"]["enum"]) == {"set_title", "sort_rows"}
    assert "op" in items["required"] and "discriminator" not in items

    # A plain schema is essentially unchanged; a nullable union keeps its
    # concrete branch rather than being flattened away.
    plain = _llm._shape_schema_for_ollama(
        {
            "type": "object",
            "properties": {"goal": {"type": "string", "enum": ["a", "b"]}},
            "required": ["goal"],
        }
    )
    assert plain["properties"]["goal"]["enum"] == ["a", "b"] and plain["required"] == ["goal"]
    nullable = _llm._shape_schema_for_ollama(
        {
            "type": "object",
            "properties": {"note": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        }
    )
    assert nullable["properties"]["note"]["type"] == "string"

    # A dangling/cyclic $ref degrades to a permissive stub rather than crashing.
    cyclic = _llm._shape_schema_for_ollama(
        {"type": "object", "properties": {"self": {"$ref": "#/$defs/Missing"}}}
    )
    assert cyclic["properties"]["self"] == {"type": "object"}


def test_cloud_transports_anthropic_gemini_mistral(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    # Anthropic: payload shape + usage extraction, images as base64 source
    # parts, and a malformed response raising a clear RuntimeError.
    resp = _resp(
        {
            "content": [{"type": "text", "text": "bonjour"}],
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
    )
    with patch("requests.post", return_value=resp) as post:
        text, usage = _llm._chat_anthropic(
            "salut",
            system="Be brief",
            images=None,
            json_schema=None,
            model="claude-3-5-sonnet-20241022",
            temperature=0.2,
            api_key="sk-ant-test",
        )
    assert text == "bonjour" and usage == {"in_tokens": 12, "out_tokens": 3}
    url, kw = post.call_args[0][0], post.call_args[1]
    assert url == "https://api.anthropic.com/v1/messages"
    assert kw["headers"]["x-api-key"] == "sk-ant-test"
    assert kw["headers"]["anthropic-version"]
    assert kw["json"]["system"] == "Be brief"
    assert kw["json"]["messages"][0]["content"] == "salut"

    with patch("requests.post", return_value=resp) as post_img:
        _llm._chat_anthropic(
            "describe",
            system=None,
            images=[b"\xff\xd8fakejpeg"],
            json_schema=None,
            model="claude-3-5-sonnet-20241022",
            temperature=0.2,
            api_key="k",
        )
    content = post_img.call_args[1]["json"]["messages"][0]["content"]
    assert content[0]["type"] == "text" and content[1]["source"]["media_type"] == "image/jpeg"

    with patch("requests.post", return_value=_resp({"content": []})):
        with pytest.raises(RuntimeError, match="Malformed Anthropic"):
            _llm._chat_anthropic(
                "x",
                system=None,
                images=None,
                json_schema=None,
                model="claude-3-5-sonnet-20241022",
                temperature=0.2,
                api_key="k",
            )

    # Gemini: payload shape + usage extraction (including $defs/title stripped
    # from the schema it receives), and a malformed response.
    gresp = _resp(
        {
            "candidates": [{"content": {"parts": [{"text": "hola"}]}}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 4},
        }
    )
    gschema = {"type": "object", "properties": {"k": {"type": "string"}}, "$defs": {}, "title": "X"}
    with patch("requests.post", return_value=gresp) as gpost:
        gtext, gusage = _llm._chat_gemini(
            "hi",
            system="persona",
            images=[b"png"],
            json_schema=gschema,
            model="gemini-1.5-pro",
            temperature=0.2,
            api_key="g-key",
        )
    assert gtext == "hola" and gusage == {"in_tokens": 7, "out_tokens": 4}
    gurl, gkw = gpost.call_args[0][0], gpost.call_args[1]
    assert gurl == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-pro:generateContent"
    )
    assert gkw["params"] == {"key": "g-key"}
    assert gkw["json"]["systemInstruction"]["parts"][0]["text"] == "persona"
    gparts = gkw["json"]["contents"][0]["parts"]
    assert gparts[0]["text"] == "hi" and "inlineData" in gparts[1]
    resp_schema = gkw["json"]["generationConfig"]["responseSchema"]
    assert "$defs" not in resp_schema and "title" not in resp_schema

    with patch("requests.post", return_value=_resp({"candidates": []})):
        with pytest.raises(RuntimeError, match="Malformed Gemini"):
            _llm._chat_gemini(
                "x",
                system=None,
                images=None,
                json_schema=None,
                model="gemini-1.5-pro",
                temperature=0.2,
                api_key="k",
            )

    # Mistral speaks the OpenAI Chat Completions wire format, so it never
    # needs its own transport function -- only membership in
    # _OPENAI_COMPATIBLE, routed end to end through chat(engine=...).
    assert "mistral" in _llm._OPENAI_COMPATIBLE
    mresp = _resp(
        {
            "choices": [{"message": {"content": "bonjour"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        }
    )
    eng = {
        "backend": "mistral",
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "llm": {"model": "mistral-large-latest", "cloud": True},
    }
    # Isolated cwd: a real settings.yaml (this project's own, for live testing)
    # must never leak into a test asserting on the ENV VAR path specifically.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MISTRAL_API_KEY", "mistral-secret")
    with patch("requests.post", return_value=mresp) as mpost:
        out = _llm.chat("salut", engine=eng, kind="llm")
    assert out == "bonjour"
    murl, mkw = mpost.call_args[0][0], mpost.call_args[1]
    assert murl == "https://api.mistral.ai/v1/chat/completions"
    assert mkw["headers"]["Authorization"] == "Bearer mistral-secret"
    assert mkw["json"]["model"] == "mistral-large-latest"


def test_cloud_api_key_retry_cache_pseudonymize_and_safety_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    # os_helper.get_config's own precedence: settings.yaml in the CURRENT
    # directory wins over a plain env var.
    settings_dir = tmp_path / "with_settings"
    settings_dir.mkdir()
    (settings_dir / "settings.yaml").write_text("MY_KEY_ENV: from-settings-yaml\n")
    monkeypatch.chdir(settings_dir)
    monkeypatch.setenv("MY_KEY_ENV", "from-env")
    assert _llm._cloud_api_key({"api_key_env": "MY_KEY_ENV"}) == "from-settings-yaml"

    # settings.yaml.example ships every key as "" ("empty means cloud stays
    # off"): a present-but-empty value must resolve to "", not fall through to
    # a possibly-set env var -- the file's explicit "off" wins.
    empty_dir = tmp_path / "empty_settings"
    empty_dir.mkdir()
    (empty_dir / "settings.yaml").write_text('MY_KEY_ENV: ""\n')
    monkeypatch.chdir(empty_dir)
    assert _llm._cloud_api_key({"api_key_env": "MY_KEY_ENV"}) == ""

    # No settings.yaml in cwd -> plain env var wins.
    no_settings_dir = tmp_path / "no_settings"
    no_settings_dir.mkdir()
    monkeypatch.chdir(no_settings_dir)
    assert _llm._cloud_api_key({"api_key_env": "MY_KEY_ENV"}) == "from-env"

    # No env var either -> falls back to the OS keychain via keyring, when
    # installed.
    monkeypatch.delenv("MY_KEY_ENV", raising=False)
    fake_keyring = ModuleType("keyring")
    fake_keyring.get_password = lambda service, key: "from-keyring"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)
    assert _llm._cloud_api_key({"api_key_env": "MY_KEY_ENV"}) == "from-keyring"

    # Nothing configured anywhere, and keyring absent -> empty string, never
    # a crash, for a missing api_key_env, a None engine, or an empty dict too.
    monkeypatch.setitem(sys.modules, "keyring", None)  # simulate not installed
    assert _llm._cloud_api_key({"api_key_env": "MY_KEY_ENV"}) == ""
    assert _llm._cloud_api_key(None) == ""
    assert _llm._cloud_api_key({}) == ""

    attempts = {"n": 0}

    def _flaky(*a: Any, **kw: Any) -> MagicMock:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise requests.ConnectionError("flaky")
        return _resp({"response": "ok"})

    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "ollama")
    with patch("requests.post", side_effect=_flaky):
        out = _llm.chat("hi", model="qwen3:8b", retries=3)
    assert out == "ok" and attempts["n"] == 3

    calls = {"n": 0}

    class _FakeWallet:
        def call(self, key: str, payload: dict, fn: Any) -> tuple[Any, bool]:
            calls["n"] += 1
            return fn(), False  # never actually cached in this fake

    fake_wallet_helper = ModuleType("wallet_helper")
    fake_wallet_helper.default_wallet = lambda: _FakeWallet()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wallet_helper", fake_wallet_helper)

    eng = {"backend": "ollama", "base_url": "http://localhost:11434", "llm": {"model": "qwen3:8b"}}
    with patch("requests.post", return_value=_resp({"response": "cached-path"})):
        out = _llm.chat("hi", engine=eng, kind="llm", cache=True)
    assert out == "cached-path" and calls["n"] == 1

    monkeypatch.setitem(sys.modules, "wallet_helper", None)  # simulate not installed
    with patch("requests.post", return_value=_resp({"response": "uncached"})):
        out = _llm.chat("hi", engine=eng, kind="llm", cache=True)
    assert out == "uncached"

    from best_engine_ai_helper import privacy

    def _fake_pseudonymize(text: str, engine: Any, **kw: Any) -> tuple[str, dict[str, str]]:
        return text.replace("Marie", "Claudine"), {"Claudine": "Marie"}

    monkeypatch.setattr(privacy, "pseudonymize", _fake_pseudonymize)
    monkeypatch.setattr(privacy, "restore", lambda text, mapping: text.replace("Claudine", "Marie"))

    captured: dict[str, Any] = {}

    def _fake_openai(prompt: str, **kw: Any) -> tuple[str, dict[str, Any]]:
        captured["prompt"] = prompt
        return "Bonjour Claudine", {"in_tokens": None, "out_tokens": None}

    monkeypatch.setattr(_llm, "_chat_openai", _fake_openai)
    eng = {
        "backend": "openai",
        "base_url": "https://api.openai.com/v1",
        "llm": {"model": "gpt-4o", "cloud": True},
        "fallback": {
            "backend": "ollama",
            "base_url": "http://localhost:11434",
            "llm": {"model": "qwen3:8b"},
        },
    }
    out = _llm.chat("Bonjour Marie", engine=eng, kind="llm", pseudonymize=True, safety=False)
    assert captured["prompt"] == "Bonjour Claudine"  # the CLOUD call saw the scrubbed prompt
    assert out == "Bonjour Marie"  # the caller sees the restored response

    # No local fallback to scrub with -> warns, sends unscrubbed, no crash.
    monkeypatch.setattr(_llm, "_chat_openai", lambda prompt, **kw: (prompt, {}))
    eng_no_fallback = {
        "backend": "openai",
        "base_url": "https://api.openai.com/v1",
        "llm": {"model": "gpt-4o", "cloud": True},
    }
    out2 = _llm.chat("hi", engine=eng_no_fallback, kind="llm", pseudonymize=True, safety=False)
    assert out2 == "hi"

    # NSFW/policy scanning is a content-policy concern independent of who is
    # billed -- on by default for every engine, not just cloud ones.
    from best_engine_ai_helper import safety

    calls: list[str] = []

    def _fake_check_text(text: str, *, direction: str, **kw: Any) -> dict[str, Any]:
        calls.append(direction)
        return {"text": text}

    monkeypatch.setattr(safety, "check_text", _fake_check_text)
    monkeypatch.setattr(_llm, "_chat_openai", lambda prompt, **kw: ("ok", {}))
    cloud_eng = {
        "backend": "openai",
        "base_url": "https://api.openai.com/v1",
        "llm": {"model": "gpt-4o", "cloud": True},
    }
    _llm.chat("hi", engine=cloud_eng, kind="llm")
    assert calls == ["outbound", "inbound"]  # scanned both ways, no explicit safety= needed

    calls.clear()
    monkeypatch.setattr(_llm, "_chat_ollama", lambda prompt, **kw: ("ok", {}))
    local_eng = {
        "backend": "ollama",
        "base_url": "http://localhost:11434",
        "llm": {"model": "qwen3:8b"},
    }
    _llm.chat("hi", engine=local_eng, kind="llm")
    assert calls == ["outbound", "inbound"]  # local engine: scanned too, same default

    calls.clear()
    _llm.chat("hi", engine=local_eng, kind="llm", safety=False)
    assert calls == []  # explicit opt-out still works

    # A block-action violation propagates as SafetyViolation, not swallowed.
    def _blocking_check(text: str, *, direction: str, **kw: Any) -> dict[str, Any]:
        raise safety.SafetyViolation(direction, "text", 0.99, "toxicity")

    monkeypatch.setattr(safety, "check_text", _blocking_check)
    with pytest.raises(safety.SafetyViolation):
        _llm.chat("hi", engine=local_eng, kind="llm", safety=True)


# ── Streaming, and what it changes ─────────────────────────────────────────


class _FakeStream:
    """A requests-like response that yields Ollama's NDJSON, line by line.

    Records whether it was closed: a streamed response holds its socket until
    the body is consumed or closed, so "was this released" is a property worth
    asserting rather than assuming.
    """

    def __init__(self, pieces, *, done_last=True, final_fields=None):
        self._lines = [json.dumps({"response": piece, "done": False}) for piece in pieces]
        if done_last:
            last = {"response": "", "done": True}
            last.update(final_fields or {})
            self._lines.append(json.dumps(last))
        self.sent = None
        self.closed = False

    def raise_for_status(self):
        return None

    def close(self):
        self.closed = True

    def iter_lines(self, decode_unicode=True):
        yield from self._lines


def test_chat_stream_yields_each_piece_as_it_arrives(monkeypatch):
    """The point of the whole function: text before the answer is finished.

    Measured on a warm local stack, this is the difference between a first
    sentence at 1.0 s and a whole answer at several seconds — which is the
    entire conversational latency budget.
    """
    import requests

    from best_engine_ai_helper import llm

    captured = {}

    def fake_post(url, json=None, headers=None, timeout=None, stream=None):
        captured["url"] = url
        captured["payload"] = json
        captured["stream"] = stream
        return _FakeStream(["Bon", "jour", " !"])

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setitem(__import__("os").environ, "BEST_LLM_TEXT", "gemma3:12b")

    pieces = list(llm.chat_stream("salut", safety=False))

    assert pieces == ["Bon", "jour", " !"]
    assert captured["payload"]["stream"] is True, "a stream that is not streamed"
    assert captured["stream"] is True, "the HTTP response must be streamed too"
    assert captured["url"].endswith("/api/generate")


def test_chat_stream_stops_at_done(monkeypatch):
    """Ollama keeps the connection open; `done` is the only end marker."""
    import requests

    from best_engine_ai_helper import llm

    def fake_post(url, json=None, headers=None, timeout=None, stream=None):
        return _FakeStream(["un", "deux"])

    monkeypatch.setattr(requests, "post", fake_post)
    assert list(llm.chat_stream("x", safety=False)) == ["un", "deux"]


def test_chat_stream_refuses_a_backend_it_cannot_stream(monkeypatch):
    """Silently returning the whole answer would make a measurement lie.

    A caller timing "time to first token" would get "time to whole answer"
    and conclude the model was slow, when what happened is that it never
    streamed at all.
    """
    from best_engine_ai_helper import llm

    monkeypatch.setitem(__import__("os").environ, "SPREZZATURE_LLM_BACKEND", "anthropic")
    with pytest.raises(RuntimeError, match="chat_stream"):
        list(llm.chat_stream("x", safety=False))


def test_a_missing_model_is_named_rather_than_blamed_on_the_url(monkeypatch):
    """Ollama answers 404 for an unknown *model*, with the same status it
    would use for a bad path — so the raw message sends the reader to check
    their URL, their port and their proxy before `ollama list` occurs to them.
    """
    import requests

    from best_engine_ai_helper import llm

    class _Response:
        status_code = 404

    def fake_post(url, json=None, headers=None, timeout=None, stream=None):
        error = requests.HTTPError("404 Client Error: Not Found")
        error.response = _Response()
        raise error

    def fake_get(url, timeout=None):
        class _Tags:
            @staticmethod
            def json():
                return {"models": [{"name": "gemma3:12b"}]}

        return _Tags()

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setitem(__import__("os").environ, "BEST_LLM_TEXT", "qwen3:8b")
    monkeypatch.setitem(__import__("os").environ, "SPREZZATURE_LLM_BACKEND", "ollama")

    with pytest.raises(RuntimeError) as raised:
        list(llm.chat_stream("x", safety=False))

    message = str(raised.value)
    assert "qwen3:8b" in message, "name the model that is missing"
    assert "gemma3:12b" in message, "and the ones that are there"
    assert "BEST_LLM_TEXT" in message, "and a variable that actually works"


# ---------------------------------------------------------------------------
# What a stream owes the caller after the last chunk
# ---------------------------------------------------------------------------


def _stream_with(monkeypatch, stream):
    """Point requests.post at `stream` and return the captured observer events."""
    import requests

    from best_engine_ai_helper import llm

    monkeypatch.setattr(requests, "post", lambda *a, **k: stream)
    monkeypatch.setitem(__import__("os").environ, "BEST_LLM_TEXT", "gemma3:12b")

    events = []
    llm.clear_observers()
    llm.add_observer(events.append)
    return events


def test_a_finished_stream_releases_its_connection(monkeypatch):
    from best_engine_ai_helper import llm

    stream = _FakeStream(["a", "b"])
    _stream_with(monkeypatch, stream)

    list(llm.chat_stream("x", safety=False))

    assert stream.closed, "a consumed stream must release its socket"
    llm.clear_observers()


def test_an_abandoned_stream_still_releases_its_connection(monkeypatch):
    """The documented use is speaking chunks and stopping when interrupted.

    An abandoned generator consumes neither the body nor a close, so without a
    finally the socket leaks once per interruption.
    """
    from best_engine_ai_helper import llm

    stream = _FakeStream(["a", "b", "c", "d"])
    _stream_with(monkeypatch, stream)

    gen = llm.chat_stream("x", safety=False)
    next(gen)
    gen.close()  # the caller stops early

    assert stream.closed
    llm.clear_observers()


def test_a_stream_is_recorded_in_the_ledger_like_any_other_call(monkeypatch):
    """`chat` emits for every request; a streamed call that emitted nothing
    would leave a user who streams everything reading an empty ledger."""
    from best_engine_ai_helper import llm

    stream = _FakeStream(
        ["Bon", "jour"],
        final_fields={"prompt_eval_count": 13, "eval_count": 141, "eval_duration": 5_000_000_000},
    )
    events = _stream_with(monkeypatch, stream)

    list(llm.chat_stream("salut", safety=False))

    assert len(events) == 1
    event = events[0]
    assert event["ok"] is True
    assert event["in_tokens"] == 13
    assert event["out_tokens"] == 141
    assert event["gen_ms"] == 5000.0  # nanoseconds, as the whole-answer path reports
    assert event["out_chars"] == len("Bonjour")
    llm.clear_observers()


def test_a_cut_stream_reports_none_rather_than_a_zero(monkeypatch):
    """Zero tokens reads as a measurement; None says the count is unknown."""
    from best_engine_ai_helper import llm

    stream = _FakeStream(["a", "b"], done_last=False)
    events = _stream_with(monkeypatch, stream)

    list(llm.chat_stream("x", safety=False))

    assert len(events) == 1
    assert events[0]["ok"] is False
    assert events[0]["out_tokens"] is None
    assert "before the final event" in events[0]["error"]
    llm.clear_observers()


def test_exactly_one_event_is_emitted_per_stream(monkeypatch):
    """A finally that ran twice would double-count every streamed call."""
    from best_engine_ai_helper import llm

    events = _stream_with(monkeypatch, _FakeStream(["a"]))

    list(llm.chat_stream("x", safety=False))

    assert len(events) == 1
    llm.clear_observers()


def test_embed_uses_the_model_it_is_given(monkeypatch):
    """The catalog ships four embedders and usages.py already picks between
    them; nothing wires that choice to embed(), so the caller must pass it."""
    from unittest.mock import patch

    from best_engine_ai_helper import llm as _llm

    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "ollama")
    sent = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"embedding": [0.1, 0.2]}

    def _post(url, json=None, timeout=None, **_kw):
        sent["model"] = json["model"]
        return _Resp()

    with patch("requests.post", _post):
        _llm.embed("hi", model="nomic-embed-text")
    assert sent["model"] == "nomic-embed-text"


def test_embed_defaults_to_the_text_model_rather_than_guessing(monkeypatch):
    """Vectors from two models are not comparable, so the default is left
    alone: silently swapping it would poison an existing store."""
    from unittest.mock import patch

    from best_engine_ai_helper import llm as _llm

    monkeypatch.setenv("SPREZZATURE_LLM_BACKEND", "ollama")
    monkeypatch.setenv("BEST_LLM_TEXT", "qwen3:8b")
    sent = {}

    class _Resp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"embedding": [0.1]}

    def _post(url, json=None, timeout=None, **_kw):
        sent["model"] = json["model"]
        return _Resp()

    with patch("requests.post", _post):
        _llm.embed("hi")
    assert sent["model"] == "qwen3:8b"


def test_an_unreadable_keychain_degrades_instead_of_crashing(monkeypatch):
    """`NoKeyringError` is not an `ImportError`, and it is what a headless box
    raises on every lookup. It used to escape `_cloud_api_key`, which runs
    *before* the failover loop's try block — so an unreadable keychain took
    down the whole call instead of falling back to the local model."""
    import sys
    import types

    from best_engine_ai_helper import llm as _llm

    class _Boom(Exception):
        pass

    fake = types.ModuleType("keyring")

    def _raise(*_a, **_k):
        raise _Boom("the keychain is locked")

    fake.get_password = _raise
    monkeypatch.setitem(sys.modules, "keyring", fake)
    # Make sure the settings/.env/env lookup misses so the keychain is reached.
    monkeypatch.delenv("ACME_API_KEY", raising=False)

    assert _llm._cloud_api_key({"api_key_env": "ACME_API_KEY"}) == ""


def test_a_keychain_hit_is_still_returned(monkeypatch):
    import sys
    import types

    from best_engine_ai_helper import llm as _llm

    fake = types.ModuleType("keyring")
    fake.get_password = lambda service, name: "sk-from-the-keychain"
    monkeypatch.setitem(sys.modules, "keyring", fake)
    monkeypatch.delenv("ACME_API_KEY", raising=False)

    assert _llm._cloud_api_key({"api_key_env": "ACME_API_KEY"}) == "sk-from-the-keychain"
