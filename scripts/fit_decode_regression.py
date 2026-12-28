"""Fit how fast a llama.cpp decode really runs, from the figures a spec sheet gives.

Why
---
The bandwidth estimate in `score.estimated_tokens_per_second` used to multiply
the roofline -- memory bandwidth over the bytes read per token -- by one
constant efficiency, 0.65. Published measurements say the efficiency is not
constant: a small model on a wide bus reaches a smaller share of the roofline
than a large model on a narrow one. A linear regression in log space, with its
bias, captures that with two numbers,

    log(tok/s) = intercept + slope * log(bandwidth_gbs / read_gb)

which is a power law: ``tok/s = exp(intercept) * roofline ** slope``. One more
term, ``two_dies``, is 1 on a chip made of two dies (Apple's Ultra parts) and
0 otherwise: held out, those chips ran 17% off the single-term fit at the
median, because the bridge between the dies costs bandwidth the spec sheet
counts. With the term they run 13% off, and the whole set 5.9% instead of 7%.

Data
----
`best_engine_ai_helper/data/decode_measurements.csv`, every row published by
somebody else, with its source: the llama.cpp Apple Silicon table (LLaMA 7B in
F16, Q8_0 and Q4_0 on every M-series chip) and the T4 / L4 tables of
hanxiao/low-budget-high-performance (mixtures of experts and two dense models).
All are single-stream llama.cpp decodes. There is no vLLM row, so the fit says
nothing about vLLM.

Validation
----------
Leave one chip out (all its GPU bins together): the fit never sees the chip it predicts, which is
the situation of a machine somebody is about to buy. The median and 90th
percentile relative errors are written beside the coefficients, together with
the same errors for the fixed-efficiency estimate it replaces.

Usage
-----
    python scripts/fit_decode_regression.py          # fit, print, write the YAML
    python scripts/fit_decode_regression.py --check  # exit 1 if the YAML is stale

Needs scikit-learn (requirements-dev.txt); the package itself only reads the
two coefficients.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from best_engine_ai_helper.score import decode_read_fraction

DATA = Path(__file__).resolve().parent.parent / "best_engine_ai_helper" / "data"
MEASUREMENTS = DATA / "decode_measurements.csv"
COEFFICIENTS = DATA / "decode_regression.yaml"

#: The constant the regression is compared against: the llama.cpp efficiency
#: `score.estimated_tokens_per_second` applies to the same roofline.
FIXED_EFFICIENCY = 0.65


def _float(text: str) -> float | None:
    return float(text) if text.strip() else None


def read_gb(row: dict[str, str]) -> float:
    """GB read per decoded token: the file size, or the routed share of a MoE."""
    direct = _float(row["read_gb"])
    if direct is not None:
        return direct
    entry = {"id": row["model"].split()[0], "size_b": float(row["size_b"])}
    entry["ram_gb"] = float(row["ram_gb"])
    active = _float(row["active_b"])
    if active is not None:
        entry["active_b"] = active
    return entry["ram_gb"] * decode_read_fraction(entry)


def two_dies(hardware: str) -> float:
    """1.0 for a chip made of two dies bridged together (Apple's Ultra), else 0.0."""
    return 1.0 if "Ultra" in hardware else 0.0


def load() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Features (log roofline, two dies), log(measured tok/s), the chip of each row."""
    with MEASUREMENTS.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    roofline = np.array([float(r["bandwidth_gbs"]) / read_gb(r) for r in rows])
    measured = np.array([float(r["measured_tps"]) for r in rows])
    # The chip without its GPU core count: two bins of one die are one chip.
    families = [
        " ".join(r["hardware"].replace("-core GPU", "").split(" ")[:-1])
        if r["vendor"] == "apple"
        else r["hardware"]
        for r in rows
    ]
    features = np.column_stack([np.log(roofline), [two_dies(r["hardware"]) for r in rows]])
    return features, np.log(measured), families


def _errors(predicted: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    relative = np.abs(predicted / measured - 1.0)
    return {
        "median": round(float(np.median(relative)), 3),
        "p90": round(float(np.quantile(relative, 0.9)), 3),
    }


def fit() -> dict:
    """The coefficients, their validation, and what the data covers."""
    x, log_tps, families = load()
    log_roof = x[:, 0]
    model = LinearRegression().fit(x, log_tps)
    held_out = cross_val_predict(
        LinearRegression(), x, log_tps, groups=families, cv=LeaveOneGroupOut()
    )
    measured = np.exp(log_tps)
    return {
        "runtime": "llama.cpp",
        "formula": (
            "tok/s = exp(intercept + two_dies * dies_term) * (bandwidth_gbs / read_gb) ** slope"
        ),
        "intercept": round(float(model.intercept_), 4),
        "slope": round(float(model.coef_[0]), 4),
        "dies_term": round(float(model.coef_[1]), 4),
        "samples": len(log_tps),
        "chips": len(set(families)),
        "roofline_range": [
            round(float(np.exp(log_roof.min())), 1),
            round(float(np.exp(log_roof.max())), 1),
        ],
        "leave_one_chip_out_error": _errors(np.exp(held_out), measured),
        "fixed_efficiency_error": _errors(np.exp(log_roof) * FIXED_EFFICIENCY, measured),
        "source": MEASUREMENTS.name,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="Fail if the YAML is stale.")
    args = parser.parse_args(argv)
    result = fit()
    print(yaml.safe_dump(result, sort_keys=False, allow_unicode=True), end="")
    if args.check:
        stored = yaml.safe_load(COEFFICIENTS.read_text(encoding="utf-8"))
        stale = {k: (stored.get(k), v) for k, v in result.items() if stored.get(k) != v}
        if stale:
            print(f"stale: {stale}", file=sys.stderr)
            return 1
        return 0
    COEFFICIENTS.write_text(
        "# Written by scripts/fit_decode_regression.py from decode_measurements.csv.\n"
        "# Do not edit by hand: re-run the script after adding a measurement.\n"
        + yaml.safe_dump(result, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"written: {COEFFICIENTS}")
    return 0 if math.isfinite(result["slope"]) else 1


if __name__ == "__main__":
    sys.exit(main())
