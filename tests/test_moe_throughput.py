"""
The decode estimate of a mixture of experts, held to published measurements.

Every point below is a single-stream llama.cpp decode with no speculative
drafter, measured on a Google Cloud T4 (320 GB/s) or L4 (300 GB/s) and
published by hanxiao/low-budget-high-performance (README tables, measured
2026-12-01, engine build b12858). ``ram_gb`` is the GGUF file size they quote,
the closest public stand-in for this catalog's footprint.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import pytest

from best_engine_ai_helper.score import (
    active_size_b,
    decode_read_fraction,
    estimated_tokens_per_second,
)

#: (label, bandwidth GB/s, entry, measured decode tok/s)
MOE_POINTS = [
    ("T4 Qwen3.6-35B-A3B Q2", 320, {"id": "qwen36-35b-a3b", "size_b": 35, "ram_gb": 12.3}, 62.9),
    (
        "T4 gpt-oss-20b Q4",
        320,
        {"id": "gpt-oss-20b", "size_b": 21, "active_b": 3.6, "ram_gb": 11.9},
        58.0,
    ),
    ("T4 LFM2.5-24B-A2B Q4", 320, {"id": "lfm2.5-24b-a2b", "size_b": 24, "ram_gb": 14.9}, 83.4),
    (
        "T4 GLM-4.7-Flash 30B-A3B Q2",
        320,
        {"id": "glm-4.7-flash-30b-a3b", "size_b": 30, "ram_gb": 11.9},
        52.2,
    ),
    ("L4 Qwen3.6-35B-A3B IQ4", 300, {"id": "qwen36-35b-a3b", "size_b": 35, "ram_gb": 17.7}, 76.8),
    (
        "L4 Nemotron-3.5-30B-A3B Q3",
        300,
        {"id": "nemotron-3.5-30b-a3b", "size_b": 30, "ram_gb": 21.2},
        79.5,
    ),
]

#: Dense controls from the same tables: the MoE change must leave them alone.
DENSE_POINTS = [
    ("T4 Qwen3.5-9B Q4", 320, {"id": "qwen35-9b", "size_b": 9, "ram_gb": 6.0}, 28.3),
    ("L4 Nanbeige4.3-33B IQ4", 300, {"id": "nanbeige4.3-33b", "size_b": 33, "ram_gb": 18.6}, 14.8),
]


@pytest.mark.parametrize(("label", "bandwidth", "entry", "measured"), MOE_POINTS)
def test_moe_estimate_lands_within_a_factor_of_two(
    label: str, bandwidth: float, entry: dict, measured: float
) -> None:
    """Active-parameter decode stays inside [0.5x, 2x] of every measurement."""
    estimate = estimated_tokens_per_second(entry, bandwidth, calibrated=False)
    assert estimate is not None
    assert 0.5 <= estimate / measured <= 2.0, (label, estimate, measured)


@pytest.mark.parametrize(("label", "bandwidth", "entry", "measured"), MOE_POINTS)
def test_dense_reading_of_a_moe_was_off_by_more_than_2x(
    label: str, bandwidth: float, entry: dict, measured: float
) -> None:
    """The defect this replaces: reading every resident byte per token.

    It was more than 2.5x under a constant efficiency of 0.65; the fitted
    power law credits a low ceiling with a larger share, so the dense reading
    now misses by 2.4x to 6.3x.
    """
    dense = {k: v for k, v in entry.items() if k != "active_b"}
    dense["id"] = "dense-twin"
    estimate = estimated_tokens_per_second(dense, bandwidth, calibrated=False)
    assert estimate is not None
    assert measured / estimate > 2.0, (label, estimate, measured)


@pytest.mark.parametrize(("label", "bandwidth", "entry", "measured"), DENSE_POINTS)
def test_dense_models_are_untouched(
    label: str, bandwidth: float, entry: dict, measured: float
) -> None:
    """A dense model reads its whole footprint, as before."""
    assert decode_read_fraction(entry) == 1.0
    estimate = estimated_tokens_per_second(entry, bandwidth, calibrated=False)
    assert estimate is not None
    assert 0.5 <= estimate / measured <= 2.0, (label, estimate, measured)


def test_active_suffix_is_read_from_the_hf_id_too() -> None:
    """A slug id with no suffix still routes through its HuggingFace id."""
    entry = {"id": "qwen3-moe", "hf_id": "Qwen/Qwen3-30B-A3B", "size_b": 30}
    assert active_size_b(entry) == 3.0


def test_active_count_not_below_total_is_discarded() -> None:
    """`a32b` on a 32B model describes no routing at all."""
    assert active_size_b({"id": "odd-32b-a32b", "size_b": 32}) is None
    assert active_size_b({"id": "x", "size_b": 30, "active_b": 0}) is None


def test_gemma_effective_size_is_not_an_active_count() -> None:
    """`e4b` is Gemma's dense "effective" size, not a routed share."""
    assert active_size_b({"id": "gemma-4-e4b-it", "size_b": 8}) is None
