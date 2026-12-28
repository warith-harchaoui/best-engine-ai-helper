"""The practical decode speed, held to the measurements it was fitted on.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import pytest

from best_engine_ai_helper.score import (
    decode_regression,
    practical_read_budget_gb,
    practical_tokens_per_second,
)

ROOT = Path(__file__).resolve().parent.parent
MEASUREMENTS = ROOT / "best_engine_ai_helper" / "data" / "decode_measurements.csv"


def _apple_rows() -> list[dict[str, str]]:
    with MEASUREMENTS.open(encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["vendor"] == "apple"]


def test_every_row_names_its_source():
    with MEASUREMENTS.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows and all(r["source"].strip() for r in rows)
    assert {r["runtime"] for r in rows} == {"llama.cpp"}


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None, reason="scikit-learn refits, it is a dev extra"
)
def test_the_shipped_coefficients_are_the_fit_of_the_shipped_measurements():
    """A measurement added without a refit would leave the YAML describing other data."""
    spec = importlib.util.spec_from_file_location(
        "fit_decode_regression", ROOT / "scripts" / "fit_decode_regression.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0


def test_the_fit_beats_a_fixed_efficiency_on_chips_it_never_saw():
    fit = decode_regression()
    assert fit["leave_one_chip_out_error"]["median"] < fit["fixed_efficiency_error"]["median"]
    assert 0 < fit["slope"] < 1  # sub-linear: a wider bus is not used as fully


def test_nine_apple_measurements_in_ten_are_within_a_quarter():
    """In-sample, so loose: the held-out error is the figure to quote.

    Not every row: the 48-core M1 Ultra runs 40% under the curve, a cut-down
    bin with too few GPU cores to use its bandwidth. The catalogues this
    serves carry no core count, so no term can see it.
    """
    errors = sorted(
        abs(
            practical_tokens_per_second(
                float(r["bandwidth_gbs"]), float(r["read_gb"]), two_dies="Ultra" in r["hardware"]
            )
            / float(r["measured_tps"])
            - 1
        )
        for r in _apple_rows()
    )
    assert errors[int(0.9 * len(errors))] < 0.25, errors[-5:]


def test_more_bandwidth_is_never_slower():
    speeds = [practical_tokens_per_second(bw, 4.0) for bw in (100, 200, 400, 800)]
    assert speeds == sorted(speeds)


@pytest.mark.parametrize("two_dies", [False, True])
def test_the_read_budget_is_the_inverse_of_the_speed(two_dies):
    for bandwidth, floor in ((400, 20), (819, 20), (120, 5)):
        budget = practical_read_budget_gb(bandwidth, floor, two_dies=two_dies)
        assert budget is not None
        speed = practical_tokens_per_second(bandwidth, budget, two_dies=two_dies)
        assert speed == pytest.approx(floor, abs=0.1)
    assert practical_read_budget_gb(400, 0) is None
