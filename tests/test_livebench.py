"""
Tests for the LiveBench source adapter.

The guards mirror Arena's: a release too old is refused rather than merged, a
name is matched only when the match is unambiguous, and no number is invented
for a model the release does not carry. The fixtures are cut from the real
2026-11-06 release, read 2026-12-03; the suite never touches the network.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import datetime as dt

import pytest
import requests

from best_engine_ai_helper import catalog
from best_engine_ai_helper.score import _benchmark_score, resolve_benchmark
from best_engine_ai_helper.sources import livebench

TODAY = dt.date(2026, 12, 3)

HOME = '<script defer src="./static/js/main.2fb667bf.js"></script>'
BUNDLE = 'Yt=["20261014","20261025","20261106"],Jt=Yt,en=["2024-06-24","2026-06-25"]'
TABLE = (
    "model,long_agentic,reasoning,coding,browser,data_analysis,research,design\n"
    "gemma-4-31b,10.0,80.0,60.0,20.0,50.0,70.0,40.0\n"
    "kimi-k3,40.0,90.0,80.0,60.0,70.0,80.0,70.0\n"
    "qwen3.8-27b,20.0,85.0,70.0,30.0,60.0,75.0,50.0\n"
)
CATEGORIES = {
    "Long Agentic": ["long_agentic"],
    "Reasoning": ["reasoning"],
    "Coding": ["coding"],
    "Browser": ["browser"],
    "Data Analysis": ["data_analysis"],
    "Research": ["research"],
    "Design": ["design"],
    "_overall_weights": {"Long Agentic": 2.0, "Coding": 1.5, "Design": 1.5},
}


class _Response:
    def __init__(self, text=None, payload=None):
        self.text = text
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _Site:
    """A requests-like session serving the four LiveBench files."""

    def __init__(self, routes, raises=None):
        self.routes = routes
        self.raises = raises
        self.calls = []

    def get(self, url, timeout, headers):
        self.calls.append(url)
        if self.raises is not None:
            raise self.raises
        return self.routes[url]


def _site(**overrides):
    routes = {
        livebench.SITE_URL: _Response(HOME),
        livebench.SITE_URL + "static/js/main.2fb667bf.js": _Response(BUNDLE),
        livebench.TABLE_URL.format(release="20261106"): _Response(TABLE),
        livebench.CATEGORIES_URL.format(release="20261106"): _Response(payload=CATEGORIES),
    }
    routes.update(overrides)
    return _Site(routes)


# ---------------------------------------------------------------------------
# Reading a release.
# ---------------------------------------------------------------------------


def test_the_newest_release_is_read_from_the_bundle_and_never_a_v1_date():
    assert livebench.newest_release(BUNDLE) == "20261106"


def test_the_overall_axis_uses_the_sites_own_weights():
    axes = livebench.parse_table(TABLE, CATEGORIES)
    # (10*2 + 80 + 60*1.5 + 20 + 50 + 70 + 40*1.5) / (2 + 1 + 1.5 + 1 + 1 + 1 + 1.5) = 390 / 9
    assert axes["livebench"]["gemma-4-31b"] == 43.3
    assert axes["livebench_code"]["gemma-4-31b"] == 60.0


def test_a_model_with_no_number_is_left_out_not_zeroed():
    axes = livebench.parse_table("model,coding\nghost,\n", {"Coding": ["coding"]})
    assert axes == {}


def test_a_fresh_release_is_fetched_end_to_end():
    site = _site()
    result = livebench.fetch_livebench_scores(session=site, today=TODAY)
    assert result["stale"] is False
    assert result["release"] == "20261106"
    assert result["age_days"] == 27
    assert set(result["scores"]) == {"livebench", "livebench_code"}
    assert len(site.calls) == 4


def test_a_stale_release_is_refused_with_its_age():
    site = _site()
    result = livebench.fetch_livebench_scores(session=site, today=dt.date(2027, 6, 1))
    assert result["stale"] is True
    assert result["scores"] == {}
    assert "days old" in result["note"]
    # Refused before the table was downloaded.
    assert len(site.calls) == 2


def test_a_dead_site_reports_instead_of_raising():
    site = _Site({}, raises=requests.ConnectionError("down"))
    result = livebench.fetch_livebench_scores(session=site, today=TODAY)
    assert result["stale"] is True
    assert "ConnectionError" in result["note"]


def test_a_named_release_skips_discovery():
    site = _site()
    result = livebench.fetch_livebench_scores(session=site, today=TODAY, release="20261106")
    assert result["release"] == "20261106"
    assert len(site.calls) == 2


# ---------------------------------------------------------------------------
# Matching: never another model's score.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "catalog_id, expected",
    [
        ("gemma-4-31b", "gemma-4-31b"),
        ("kimi-k3", "kimi-k3"),
        ("qwen38-27b", "qwen3.8-27b"),  # ApXML drops the dot
        ("qwen3-8b", None),  # not a prefix of qwen3.8-27b
        ("gemma-4-12b", None),
    ],
)
def test_matching(catalog_id, expected):
    rows = livebench.parse_table(TABLE, CATEGORIES)["livebench"]
    assert livebench.match_livebench(catalog_id, rows) == expected


def test_two_names_collapsing_to_one_are_refused():
    # The exact name wins outright, before any dot is removed.
    assert livebench.match_livebench("glm-47", {"glm-4.7": 1.0, "glm-47": 2.0}) == "glm-47"
    # Both read `qwen35-9b` once their dots go: a coin toss, so no match.
    rows = {"qwen3.5-9b": 3.0, "qwen.35-9b": 4.0}
    assert livebench.match_livebench("qwen35-9b", rows) is None


def test_merge_cites_the_release_and_the_board_name():
    result = livebench.fetch_livebench_scores(session=_site(), today=TODAY)
    merged, report = livebench.merge_into(
        [{"id": "qwen38-27b", "benchmarks": {"general": None}}, {"id": "qwen3-8b"}], result
    )
    assert report["matched"] == ["qwen38-27b"]
    assert report["unmatched"] == ["qwen3-8b"]
    assert merged[0]["livebench_release"] == "20261106"
    assert merged[0]["livebench_matched"]["livebench"] == "qwen3.8-27b"
    assert "livebench" not in merged[1].get("benchmarks", {})


# ---------------------------------------------------------------------------
# Ranking: where the axes sit.
# ---------------------------------------------------------------------------


def test_an_apxml_entry_scored_by_livebench_now_has_an_axis():
    entry = {"benchmarks": {"general": None, "livebench": 61.0, "livebench_code": 55.0}}
    assert resolve_benchmark(entry, "llm") == ("livebench", 61.0)
    assert resolve_benchmark(entry, "llm", "code") == ("livebench_code", 55.0)


def test_a_curated_axis_still_outranks_livebench():
    entry = {"benchmarks": {"general": 70.0, "livebench": 61.0}}
    assert _benchmark_score(entry, "llm") == 70.0


def test_livebench_outranks_a_preference_vote():
    entry = {"benchmarks": {"livebench": 61.0, "arena": 85.0}}
    assert _benchmark_score(entry, "llm") == 61.0
    assert _benchmark_score(entry, "llm", "chat") == 85.0


def test_the_catalog_merge_never_raises_and_says_why(monkeypatch):
    def boom(**_kwargs):
        raise RuntimeError("bundle moved")

    monkeypatch.setattr(livebench, "fetch_livebench_scores", boom)
    entries = [{"id": "gemma-4-31b"}]
    out, message, merged = catalog.merge_livebench_axes(entries)
    assert merged is False
    assert out == entries
    assert "bundle moved" in message
