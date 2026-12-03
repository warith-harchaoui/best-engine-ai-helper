"""
Tests for the Hugging Face Hub source, the open replacement for ApXML's specs.

Fixtures are cut from the real Hub answers for ``Qwen/Qwen3-30B-A3B``, read
2026-12-03; the suite never touches the network.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
import requests

from best_engine_ai_helper.sources import hf_hub, livebench

INFO = {
    "id": "Qwen/Qwen3-30B-A3B",
    "cardData": {"license": "apache-2.0"},
    "pipeline_tag": "text-generation",
    "gated": False,
    "safetensors": {"parameters": {"BF16": 30532122624}, "total": 30532122624},
}
CONFIG = {
    "model_type": "qwen3_moe",
    "num_hidden_layers": 48,
    "max_position_embeddings": 40960,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "torch_dtype": "bfloat16",
}


class _Response:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status = status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(str(self.status))

    def json(self):
        return self._payload


class _Hub:
    """A requests-like session serving a listing, one model info, one config."""

    def __init__(self, config_status=200):
        self.config_status = config_status
        self.calls = []

    def get(self, url, timeout, headers):
        self.calls.append(url)
        if "/api/models?" in url:
            return _Response([{"id": "Qwen/Qwen3-30B-A3B"}] if "text-generation" in url else [])
        if "/api/models/" in url:
            return _Response(INFO)
        return _Response(CONFIG, self.config_status)


@pytest.fixture(autouse=True)
def _no_pause(monkeypatch):
    monkeypatch.setattr(hf_hub, "_PAUSE_S", (0.0, 0.0))


def test_a_moe_checkpoint_is_read_with_its_depth_and_experts():
    spec = hf_hub.parse_facts("Qwen/Qwen3-30B-A3B", INFO, CONFIG)
    assert spec["size_b"] == 30.5
    assert spec["layers"] == 48
    assert spec["moe"] is True
    assert spec["dtype"] == "bf16"
    assert spec["license"] == "apache-2.0"


def test_a_vision_model_is_read_from_its_text_config():
    config = {"text_config": {"num_hidden_layers": 62, "max_position_embeddings": 131072}}
    info = {**INFO, "pipeline_tag": "image-text-to-text"}
    spec = hf_hub.parse_facts("google/gemma-4-31b-it", info, config)
    assert (spec["kind"], spec["layers"], spec["context_length"]) == ("vlm", 62, 131072)


def test_a_repository_without_a_size_is_dropped_not_zeroed():
    spec = hf_hub.parse_facts("x/y", {"pipeline_tag": "text-generation"}, None)
    assert hf_hub.to_entry(spec, "2026-12-03") is None


def test_an_entry_is_offered_only_to_the_hub_backends():
    entry = hf_hub.to_entry(hf_hub.parse_facts("Qwen/Qwen3-30B-A3B", INFO, CONFIG), "2026-12-03")
    assert entry["backends"] == ["vllm", "lightweight"]
    assert entry["vllm_id"] == "Qwen/Qwen3-30B-A3B"
    assert entry["moe"] is True and entry["layers"] == 48
    # The MoE throughput estimate reads the active size from the id's suffix.
    assert entry["id"].lower().endswith("-a3b")


def test_a_refresh_reads_listing_info_and_config_on_one_session():
    hub = _Hub()
    entries = hf_hub.fetch_open_weight_models(session=hub, organisations=("Qwen",))
    assert [e["id"] for e in entries] == ["Qwen/Qwen3-30B-A3B"]
    assert len(hub.calls) == 4  # two listings, one info, one config


def test_a_gated_config_keeps_the_public_facts():
    hub = _Hub(config_status=401)
    entries = hf_hub.fetch_open_weight_models(session=hub, organisations=("Qwen",))
    assert entries[0]["size_b"] == 30.5
    assert "layers" not in entries[0]


def test_the_mirror_round_trips_and_expires():
    entries = [{"id": "Qwen/Qwen3-30B-A3B"}]
    doc = hf_hub.to_published(entries, generated_at="2026-12-01")
    assert hf_hub.from_published(doc, today=dt.date(2026, 12, 3)) == entries
    assert hf_hub.from_published(doc, today=dt.date(2027, 3, 1)) is None
    assert hf_hub.from_published({"format": 1, "models": []}) is None


def test_the_mirror_is_read_through_os_helper(monkeypatch):
    doc = hf_hub.to_published([{"id": "a/b"}], generated_at="2026-12-01")

    def fake_download(url, file_path, **_kwargs):
        Path(file_path).write_text(json.dumps(doc), encoding="utf-8")

    monkeypatch.setattr(hf_hub.osh, "download_file", fake_download)
    assert hf_hub.fetch_mirror(today=dt.date(2026, 12, 3)) == [{"id": "a/b"}]


def test_a_hub_id_matches_its_livebench_name():
    rows = {"gemma-4-31b": 60.0, "qwen3.8-27b": 70.0}
    assert livebench.match_livebench("google/gemma-4-31b-it", rows) == "gemma-4-31b"
    assert livebench.match_livebench("Qwen/Qwen3.8-27B", rows) == "qwen3.8-27b"
    assert livebench.match_livebench("Qwen/Qwen3-8B", rows) is None
