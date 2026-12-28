"""
Tests for best_engine_ai_helper.recommend (the end-to-end algorithm).

Uses a synthetic catalog so the report is deterministic. Covers task parsing
(text vs vision, code/ocr axes, blank/undetectable-language warnings), the
report structure and JSON round-trip, the comfort floor and live-load budget
capping, and the Markdown / file emitters.
"""

from __future__ import annotations

import json
import logging

import pytest

# Import the submodule explicitly: the package also exports a `recommend`
# function, which would otherwise shadow the module name on `from pkg import`.
import best_engine_ai_helper.recommend as recommend

_CATALOG = [
    {"id": "tiny-llm", "kind": "llm", "ram_gb": 5.6, "benchmarks": {"general": 74}},
    {"id": "mid-llm", "kind": "llm", "ram_gb": 10.5, "benchmarks": {"general": 78}},
    {"id": "big-llm", "kind": "llm", "ram_gb": 48.0, "benchmarks": {"general": 87}},
    {
        "id": "tiny-vlm",
        "kind": "vlm",
        "ram_gb": 6.8,
        "benchmarks": {"general": 73, "vision": 80, "ocr": 78},
    },
    {
        "id": "big-vlm",
        "kind": "vlm",
        "ram_gb": 52.0,
        "benchmarks": {"general": 88, "vision": 91, "ocr": 85},
    },
]
_HW = {"unified_gb": 96.0, "vram_gb": None, "ram_gb": 96.0}
_COMPUTE = {"accelerator": "gpu-metal", "chip": "Apple M2 Max", "bandwidth_gbs": 400.0}


def test_parse_task_and_report_core_behavior(caplog: pytest.LogCaptureFixture, tmp_path) -> None:
    # Text-only stays a generalist LLM.
    text = recommend.parse_task("write blog posts")
    assert text["kinds"] == ["llm"] and text["application"] == "generalist"
    # A code word picks the code axis.
    assert recommend.parse_task("help me write python code")["application"] == "code"
    # Vision words add a VLM; OCR words set the VLM's OCR axis.
    vision = recommend.parse_task("product descriptions and image quality assessment")
    assert {"llm", "vlm"} <= set(vision["kinds"]) and "image" in vision["matched"]
    assert recommend.parse_task("read scanned invoices")["vlm_application"] == "ocr"

    for blank in (None, "", "   "):
        with caplog.at_level(logging.WARNING, logger="os_helper"):
            parsed = recommend.parse_task(blank)
        assert parsed["language"] is None
        assert any("no task description provided" in r.message for r in caplog.records)
        caplog.clear()

    with caplog.at_level(logging.WARNING, logger="os_helper"):
        undetectable = recommend.parse_task("123 456 !!!")
    assert undetectable["language"] is None
    assert any("no detectable language" in r.message for r in caplog.records)
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="os_helper"):
        clean = recommend.parse_task("rédiger des fiches produit et vérifier des photos")
    assert clean["language"] == "fr"
    assert caplog.records == []

    rep = recommend.recommend(_HW, _CATALOG, task="descriptions and image checks", compute=_COMPUTE)
    assert {"llm", "vlm"} <= rep["recommendations"].keys()
    chosen = rep["recommendations"]["llm"]["chosen"]
    assert chosen["fits"] is True and chosen["est_tokens_per_s"] is not None
    json.loads(json.dumps(rep))  # the whole report round-trips through JSON

    # A structured-incapable model that is lighter and scores within 3 points
    # of the chosen (structured-capable) model must NOT be offered as the
    # leaner alternative: following it would fail the suite's schema-driven
    # tasks.
    catalog = [
        {
            "id": "cap-vlm",
            "kind": "vlm",
            "ram_gb": 9.0,
            "benchmarks": {"general": 77, "vision": 78},
            "structured_output": True,
        },
        {
            "id": "incap-vlm",
            "kind": "vlm",
            "ram_gb": 6.8,
            "benchmarks": {"general": 79, "vision": 80},
            "structured_output": False,
        },
    ]
    capable_rep = recommend.recommend(_HW, catalog, task="image quality", compute=_COMPUTE)
    block = capable_rep["recommendations"]["vlm"]
    assert block["chosen"]["id"] == "cap-vlm"  # structured-capable wins the slot
    assert block["lighter_alternative"] is None  # incapable model not suggested

    # Without a compute profile there is no bandwidth, so tok/s is not estimated.
    no_compute_rep = recommend.recommend(_HW, _CATALOG, task="write copy")
    assert no_compute_rep["recommendations"]["llm"]["chosen"]["est_tokens_per_s"] is None

    md = recommend.to_markdown(rep)
    for section in (
        "# Best local engine",
        "Usable model budget",
        "How this was decided",
        "Sources:",
    ):
        assert section in md
    md_path, json_path = recommend.write_report(rep, tmp_path / "r")
    assert md_path.is_file() and json_path.is_file()
    assert json.loads(json_path.read_text())["memory_budget_gb"] > 0


def test_recommend_load_and_comfort_gate() -> None:
    load = {
        "available_ram_gb": 8.0,
        "cpu_percent": 12.0,
        "gpu_percent": 5.0,
        "disk_free_gb": 100.0,
        "disk_percent_used": 40.0,
        "running_engines": 1,
    }
    loaded_rep = recommend.recommend(_HW, _CATALOG, task="write copy", compute=_COMPUTE, load=load)
    # Live free RAM (8 GB) is tighter than the load-blind budget, so it wins.
    assert loaded_rep["memory_budget_gb"] == pytest.approx(8.0)
    assert loaded_rep["server_load"] == load
    loaded_md = recommend.to_markdown(loaded_rep)
    assert "Server load (live, at recommendation time)" in loaded_md
    assert "Already-running engines: 1" in loaded_md

    # Without `load`, no server-load section is emitted at all.
    no_load_rep = recommend.recommend(_HW, _CATALOG, task="write copy", compute=_COMPUTE)
    assert "server_load" not in no_load_rep
    assert "Server load" not in recommend.to_markdown(no_load_rep)

    # slow-big (30 GB) fits the 36 GB budget (0.5 headroom on a 96 GB M2 Max)
    # but decodes at ~8.7 tok/s; fast-mid (10.5 GB) clears the comfort floor at
    # ~25 tok/s. The comfort gate must pick the comfortable model, not the
    # higher-scoring slow one, and mark the slow-but-fitting model not
    # comfortable.
    comfort_catalog = [
        {"id": "slow-big", "kind": "llm", "ram_gb": 30.0, "benchmarks": {"general": 87}},
        {"id": "fast-mid", "kind": "llm", "ram_gb": 10.5, "benchmarks": {"general": 78}},
    ]
    comfort_rep = recommend.recommend(_HW, comfort_catalog, task="write copy", compute=_COMPUTE)
    comfort_block = comfort_rep["recommendations"]["llm"]
    assert comfort_block["chosen"]["id"] == "fast-mid"
    rows = {r["id"]: r for r in comfort_block["candidates"]}
    assert rows["slow-big"]["fits"] is True
    assert rows["slow-big"]["comfortable"] is False
    assert rows["fast-mid"]["comfortable"] is True
    assert comfort_rep["comfort_tps"] == recommend.COMFORT_TPS

    # Without a compute profile there is no throughput estimate, so the
    # comfort gate cannot fire: memory fit alone decides. Under the 0.5
    # headroom the big models (48/52 GB) no longer fit the 36 GB budget, so
    # the leanest-sufficient pick among fitting models (mid-llm, general 78)
    # wins and is comfortable by default when speed is unknown.
    no_bandwidth_rep = recommend.recommend(_HW, _CATALOG, task="write copy")
    no_bandwidth_chosen = no_bandwidth_rep["recommendations"]["llm"]["chosen"]
    assert no_bandwidth_chosen["id"] == "mid-llm"
    assert no_bandwidth_chosen["est_tokens_per_s"] is None
    assert no_bandwidth_chosen["comfortable"] is True


_CLOUD_CATALOG = [
    {
        "id": "cheap-model",
        "provider": "acme",
        "kind": "llm",
        "structured_output": True,
        "benchmarks": {"general": 65},
        "input_per_1m": 0.20,
        "output_per_1m": 0.20,
    },
    {
        "id": "flagship-model",
        "provider": "acme",
        "kind": "vlm",
        "structured_output": True,
        "benchmarks": {"general": 90, "vision": 85},
        "input_per_1m": 5.0,
        "output_per_1m": 15.0,
    },
]


def test_cloud_recommend_and_markdown() -> None:
    # Pure quality (1.0): the flagship wins the llm slot too (vlm implies text
    # capability, same rule as local mode's rank()).
    quality_rep = recommend.cloud_recommend(
        "read this chart image", quality_vs_cost=1.0, catalog=_CLOUD_CATALOG
    )
    assert quality_rep["recommendations"]["vlm"]["chosen"]["id"] == "flagship-model"
    assert quality_rep["recommendations"]["llm"]["chosen"]["id"] == "flagship-model"
    assert quality_rep["quality_vs_cost"] == 1.0

    # Pure price (0.0): the cheap model wins whenever it is eligible (the llm
    # slot; the vlm slot still has only one candidate).
    price_rep = recommend.cloud_recommend(
        "read this chart image", quality_vs_cost=0.0, catalog=_CLOUD_CATALOG
    )
    assert price_rep["recommendations"]["llm"]["chosen"]["id"] == "cheap-model"

    # A provider filter with no matching candidate reports "no candidate",
    # not an exception.
    filtered_rep = recommend.cloud_recommend(
        "write copy", provider="nonexistent", catalog=_CLOUD_CATALOG
    )
    assert filtered_rep["recommendations"]["llm"]["chosen"] is None

    # Defaults: no explicit quality_vs_cost falls back to cloud_catalog's own
    # default, and a task with no vision keyword only asks for an llm pick.
    default_rep = recommend.cloud_recommend("write copy", catalog=_CLOUD_CATALOG)
    assert "vlm" not in default_rep["recommendations"]
    from best_engine_ai_helper import cloud_catalog as _cc

    assert default_rep["quality_vs_cost"] == _cc.DEFAULT_QUALITY_VS_COST

    # to_markdown renders a "cloud" key as an extra section, alongside (not
    # instead of) the local section.
    local_rep = recommend.recommend(_HW, _CATALOG, task="write copy", compute=_COMPUTE)
    local_rep["cloud"] = quality_rep
    combined_md = recommend.to_markdown(local_rep)
    assert "# Best local engine" in combined_md
    assert "Best cloud engine" in combined_md
    assert "flagship-model" in combined_md

    # Without a "cloud" key, no cloud section is emitted at all.
    assert "Best cloud engine" not in recommend.to_markdown(local_rep | {"cloud": None})


# A model measured too slow on this machine must lose the decision, not merely
# the ranking. Catalog built so the two defects that used to break this are
# both reachable: `lean-slow` is leaner AND within _SUFFICIENT_MARGIN of
# `mid-ok`, so the anti-greed pick prefers it on every ground except the one
# that matters.
_TPS_CATALOG = [
    {"id": "lean-slow", "kind": "llm", "ram_gb": 6.0, "benchmarks": {"general": 80}},
    {"id": "mid-ok", "kind": "llm", "ram_gb": 12.0, "benchmarks": {"general": 81}},
]


def test_measured_throughput_disqualifies_rather_than_only_demoting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A measurement below the floor must remove a model from the pool.

    This is the package's own claim over tools that measure and report, so it
    is pinned rather than assumed. It used to fail in two independent places
    at once: `recommend` called `rank` without `min_tps` (so nothing was ever
    demoted) and `_candidate_row` recomputed the bandwidth estimate (so the
    measurement never reached `comfortable`, and therefore never reached the
    pool `_pick_sufficient` chooses from).

    The numbers: at 400 GB/s both models estimate well above a 20 tok/s floor
    (~43 and ~22), while `lean-slow` has been measured here at 8.
    """
    from best_engine_ai_helper import throughput

    monkeypatch.setattr(
        throughput,
        "measured_tps",
        lambda model, *a, **k: 8.0 if model == "lean-slow" else None,
    )

    block = recommend.recommend(
        _HW, _TPS_CATALOG, task="write code", compute=_COMPUTE, min_tps=20.0
    )["recommendations"]["llm"]

    rows = {r["id"]: r for r in block["candidates"]}
    # The measurement is what the row reports, and it says so.
    assert rows["lean-slow"]["est_tokens_per_s"] == 8.0
    assert rows["lean-slow"]["tps_basis"] == "measured"
    assert rows["lean-slow"]["comfortable"] is False
    # An unmeasured model keeps its estimate, and is still labelled honestly.
    assert rows["mid-ok"]["tps_basis"] == "estimated"
    assert rows["mid-ok"]["comfortable"] is True
    # And the decision follows the measurement rather than the estimate.
    assert block["chosen"]["id"] == "mid-ok"


def test_without_a_measurement_nothing_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate must be inert on a machine that has never measured anything.

    The anti-greed pick is what makes this worth pinning: with no measurement
    `lean-slow` is the correct answer (leaner, within the quality margin), and
    a floor that disqualified on estimates would wrongly reject it.
    """
    from best_engine_ai_helper import throughput

    monkeypatch.setattr(throughput, "measured_tps", lambda model, *a, **k: None)

    block = recommend.recommend(
        _HW, _TPS_CATALOG, task="write code", compute=_COMPUTE, min_tps=20.0
    )["recommendations"]["llm"]

    assert block["chosen"]["id"] == "lean-slow"
    assert all(r["tps_basis"] == "estimated" for r in block["candidates"])


def test_markdown_marks_an_estimate_and_leaves_a_measurement_bare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`~` means "about". Printing it on a measured figure would be a lie."""
    from best_engine_ai_helper import throughput

    monkeypatch.setattr(
        throughput,
        "measured_tps",
        lambda model, *a, **k: 8.0 if model == "lean-slow" else None,
    )
    report = recommend.recommend(
        _HW, _TPS_CATALOG, task="write code", compute=_COMPUTE, min_tps=20.0
    )
    md = recommend.to_markdown(report)

    assert "| 8* |" in md  # measured: the convention `candidates` already uses
    assert "| ~26 |" in md  # estimated: 12 GB at 400 GB/s on the fitted power law
    assert "`*` marks a figure measured on this machine" in md


def test_a_measured_slow_model_still_wins_when_nothing_else_fits(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Disqualification is a preference, not a refusal to answer.

    `pool = comfortable or fitting or rows` already encoded this: a slow model
    beats no model. What matters is that the warning then names the basis —
    "estimated at ~8" invites the reader to discount the number, and here that
    would be wrong.
    """
    from best_engine_ai_helper import throughput

    monkeypatch.setattr(throughput, "measured_tps", lambda model, *a, **k: 8.0)

    with caplog.at_level(logging.WARNING, logger="os_helper"):
        block = recommend.recommend(
            _HW, _TPS_CATALOG, task="write code", compute=_COMPUTE, min_tps=20.0
        )["recommendations"]["llm"]

    assert block["chosen"] is not None
    assert block["chosen"]["comfortable"] is False
    assert any("measured at 8.0 tok/s" in r.message for r in caplog.records)
