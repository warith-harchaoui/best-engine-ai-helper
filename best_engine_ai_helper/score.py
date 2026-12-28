"""
score — select the best model for the current hardware.

Given the detected memory pool and the merged catalog, this module picks the
highest-scoring model that fits within a safety headroom. The algorithm is
intentionally simple: filter, then sort by benchmark score, then take the max.

Memory priority mirrors what Ollama uses at runtime:
  unified_gb (Apple Silicon) > vram_gb (discrete GPU) > ram_gb * 0.5 (CPU)

The 0.5 factor for CPU RAM is conservative; a model loader competes with the
OS, background daemons, and the inference server itself for RAM.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Literal

import yaml

logger = logging.getLogger(__name__)

# Maps an application keyword to an ordered list of benchmark keys to try.
# The first non-null value found in a catalog entry is used as the score.
#
# Position in the list IS the axis's weight, which is where the Arena axes earn
# their placement. An Arena rating comes from humans comparing two anonymous
# answers and preferring one, so it measures conversational preference
# precisely and almost nothing else. For `chat` that is the best public signal
# there is, and it leads. For `code` it is a weak proxy -- a model that writes
# agreeable prose outranks one that emits a schema-valid query, because nobody
# voting was asked to run the query -- so it sits behind the code axis and the
# generalist axis, as a last resort rather than a tiebreak.
#
# `arena_code` is the Arena's own coding board: still a preference vote, but
# cast on coding prompts, so it outranks the undifferentiated `arena` for code
# while still deferring to an execution-based benchmark like HumanEval+.
#
# The LiveBench axes sit behind the hand-curated ones and ahead of Arena. Their
# answers are graded against ground truth on questions rewritten each release,
# which is a measurement where Arena is a preference, and LiveBench rates
# open-weight models of workstation size, which Arena's boards do not reach.
# `livebench_code` is its Coding category, so it leads `livebench` for code.
_APP_BENCH_PRIORITY: dict[str, list[str]] = {
    "code": ["code", "general", "livebench_code", "livebench", "arena_code", "arena"],
    "math": ["math", "general", "livebench", "arena"],
    "ocr": ["ocr", "vision", "arena_vision", "general", "livebench", "arena"],
    "vision": ["vision", "arena_vision", "general", "livebench", "arena"],
    "chat": ["arena", "general", "livebench"],
    "generalist": ["general", "livebench", "arena"],
}

# What `application=None` means, per kind. Every surface that does not ask for
# a use case -- `select`, `rank`, `rank_cloud`, `storage`, the MCP tools, `/v1`
# -- lands here, so this is the rule that runs most of the time.
#
# It used to be written out a second time inside `_benchmark_score` as "vision
# axis for a VLM, general for an LLM", and the two rules disagreed about
# exactly one thing: the Arena axes. `catalog update --arena` writes `arena`
# onto entries whose every other axis is null (ApXML and the Ollama library
# publish no benchmarks at all), and the default rule could not read it -- so
# the refresh that had just scored a model ranked it at 0.0, below every
# hand-scored seed entry, while the same entry asked for as `--application
# generalist` scored 84. One table now, so a default call and an explicit
# `generalist` call cannot answer differently.
_DEFAULT_APPLICATION: dict[str, str] = {"llm": "generalist", "vlm": "vision"}


# Fraction of an Apple Silicon unified-memory pool the GPU (Metal) may use
# before allocations spill to CPU and inference slows sharply. macOS sets this
# recommendedMaxWorkingSetSize at ~66% for pools of 36 GB or less and ~75%
# above that. Treating the *whole* pool as usable (the old behaviour) over-
# promises: it steers you to a model that technically loads but leaves no room
# for the OS, your own application, or KV-cache growth. Source: apple-specs /
# Metal working-set docs; see references/CODING.md.
_APPLE_GPU_FRACTION_SMALL = 0.66
_APPLE_GPU_FRACTION_LARGE = 0.75
_APPLE_SMALL_POOL_GB = 36.0

# Discrete-GPU VRAM is almost entirely usable; leave a small margin for the
# driver context. CPU-only inference is bounded by system RAM, but you never
# want to hand all of it to a model, so treat half as the working budget.
_DISCRETE_VRAM_FRACTION = 0.92
_CPU_RAM_FRACTION = 0.5

# Real-world decode throughput against the memory-bandwidth ceiling. Token
# generation reads the active model once per token, so the ceiling is
# bandwidth / model-bytes; attention over the KV cache, kernel launches, and
# sampling pull the achieved rate below it.
#
# The achieved share is NOT the same across backends, even on identical
# hardware (confirmed on Ubuntu + discrete GPU: Ollama and vLLM do not decode
# at the same speed for the same model):
#
# - llama.cpp (Ollama): no constant. The share falls as the ceiling rises, and
#   a two-die chip loses more of it; `practical_tokens_per_second` applies the
#   power law fitted on 102 published measurements. It replaced a constant
#   0.65, which held out one chip at a time missed by 20% at the median
#   against 6% for the fit.
# - vLLM (CUDA/ROCm only — see engine.default_backend): 0.75, with no
#   measurement fitted yet. PagedAttention avoids the KV-cache fragmentation
#   and per-token allocation overhead that pulls llama.cpp's achieved rate
#   down, and vLLM's CUDA-graph capture removes most Python/kernel-launch
#   overhead from the decode step, so a single-stream vLLM decode tracks
#   closer to the bandwidth ceiling. Source: vLLM project benchmarks
#   (PagedAttention paper, vLLM blog); see references/CODING.md. This figure
#   describes single-request decode, not vLLM's much larger *aggregate*
#   throughput advantage under concurrent batched requests, which this
#   single-model estimator does not model.
_VLLM_DECODE_EFFICIENCY = 0.75

# A mixture-of-experts model holds all its experts in memory but reads only the
# routed ones per token, so its decode ceiling is set by the ACTIVE weights, not
# the resident ones. Treating a 30B-A3B as a dense 30B under-estimated its speed
# by 3x to 9x against published measurements. The read is not the active
# fraction alone: attention, embeddings, the router and shared experts are read
# every token whatever the routing, and that floor is this constant, as a
# fraction of the footprint. 0.10 minimises the log error over the six MoE
# decode measurements in tests/test_moe_throughput.py (llama.cpp on a T4 and an
# L4, published by hanxiao/low-budget-high-performance, 2026-12-01), where the
# estimate lands between 0.58x and 1.67x of the measured rate.
_MOE_SHARED_READ_FRACTION = 0.10

# `qwen3-30b-a3b`, `Qwen/Qwen3-235B-A22B`, `gemma-4-26b-a4b`: the active
# parameter count as the field's naming convention writes it. Anchored on a
# separator so `e4b` (Gemma's "effective" size, a dense model) never matches.
_ACTIVE_SUFFIX = re.compile(r"(?:^|[-_:/.])a(\d+(?:\.\d+)?)b(?=$|[-_:/.])", re.IGNORECASE)


#: The power law fitted by `scripts/fit_decode_regression.py` on published
#: single-stream llama.cpp decodes, read once on first use.
_DECODE_REGRESSION: dict[str, Any] | None = None


def decode_regression() -> dict[str, Any]:
    """The fitted coefficients, their validation and the range they cover.

    Read from ``data/decode_regression.yaml``, which the fitting script writes;
    scikit-learn is needed to refit, never to read.
    """
    global _DECODE_REGRESSION
    if _DECODE_REGRESSION is None:
        path = Path(__file__).resolve().parent / "data" / "decode_regression.yaml"
        _DECODE_REGRESSION = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _DECODE_REGRESSION


def practical_tokens_per_second(
    bandwidth_gbs: float, read_gb: float, *, two_dies: bool = False
) -> float | None:
    """Single-stream llama.cpp decode speed from the figures a spec sheet gives.

    ``bandwidth_gbs`` is the published memory bandwidth, ``read_gb`` the bytes
    read per token (the file size of a dense model, the routed share of a
    mixture of experts). The constant-efficiency roofline is replaced by the
    power law fitted on published measurements: a narrow bus or a large model
    reaches a larger share of its roofline than a wide bus with a small model.
    ``two_dies`` marks a chip built from two bridged dies (Apple's Ultra),
    which reaches less of its published bandwidth.

    Held out one chip at a time, the fit lands within 6% of the measurement
    at the median and 21% at the 90th percentile, against 20% and 31% for a
    fixed efficiency (see ``decode_regression()``). It says nothing about
    vLLM, for which no measurement was fitted.

    >>> round(practical_tokens_per_second(400, 3.823))  # M2 Max, LLaMA 7B Q4_0: 61-66
    68
    >>> round(practical_tokens_per_second(800, 3.823, two_dies=True))  # M2 Ultra: 89-94
    105
    >>> practical_tokens_per_second(400, 0) is None
    True
    """
    if bandwidth_gbs <= 0 or read_gb <= 0:
        return None
    fit = decode_regression()
    roofline = bandwidth_gbs / read_gb
    scale = float(fit["intercept"]) + (float(fit["dies_term"]) if two_dies else 0.0)
    return round(math.exp(scale) * math.pow(roofline, float(fit["slope"])), 1)


def practical_read_budget_gb(
    bandwidth_gbs: float, tokens_per_second: float, *, two_dies: bool = False
) -> float | None:
    """The most GB a token may read and still decode at ``tokens_per_second``.

    The inverse of :func:`practical_tokens_per_second`: what a machine can
    afford to read per step (weights plus KV cache) before it falls under a
    speed floor.

    >>> budget = practical_read_budget_gb(400, 20)
    >>> round(budget, 1), practical_tokens_per_second(400, budget)
    (16.5, 20.0)
    """
    if bandwidth_gbs <= 0 or tokens_per_second <= 0:
        return None
    fit = decode_regression()
    scale = float(fit["intercept"]) + (float(fit["dies_term"]) if two_dies else 0.0)
    roofline = math.pow(tokens_per_second / math.exp(scale), 1.0 / float(fit["slope"]))
    return bandwidth_gbs / roofline


def active_size_b(entry: dict[str, Any]) -> float | None:
    """
    Parameters (billions) a mixture-of-experts model reads per token.

    An explicit ``active_b`` wins; otherwise the ``-aNb`` suffix of the id or the
    HuggingFace id is read. A value that is not strictly below ``size_b`` is
    discarded: it would describe a dense model, or a typo.

    Parameters
    ----------
    entry : dict[str, Any]
        Catalog entry; reads ``active_b``, ``size_b``, ``id``, ``hf_id`` and
        ``vllm_id``.

    Returns
    -------
    float or None
        Active parameters in billions, or None for a dense model or an unknown
        routing.

    Examples
    --------
    >>> active_size_b({"id": "qwen3-30b-a3b", "size_b": 30})
    3.0
    >>> active_size_b({"id": "mixtral:8x22b", "size_b": 141, "active_b": 39})
    39.0
    >>> active_size_b({"id": "gemma-3n-e4b", "size_b": 8}) is None
    True
    >>> active_size_b({"id": "qwen3:8b", "size_b": 8}) is None
    True
    """
    size_b = float(entry.get("size_b") or 0)
    candidates: list[float] = []
    if entry.get("active_b") is not None:
        candidates.append(float(entry["active_b"]))
    else:
        for key in ("id", "hf_id", "vllm_id"):
            match = _ACTIVE_SUFFIX.search(str(entry.get(key) or ""))
            if match:
                candidates.append(float(match.group(1)))
                break
    for active in candidates:
        if 0 < active < size_b:
            return active
    return None


def decode_read_fraction(entry: dict[str, Any]) -> float:
    """
    Fraction of the resident footprint read from memory per decoded token.

    1.0 for a dense model. For a mixture of experts, the active share of the
    parameters plus :data:`_MOE_SHARED_READ_FRACTION`, capped at 1.0.

    Parameters
    ----------
    entry : dict[str, Any]
        Catalog entry; see :func:`active_size_b`.

    Returns
    -------
    float
        A fraction in (0, 1].

    Examples
    --------
    >>> decode_read_fraction({"id": "qwen3:8b", "size_b": 8})
    1.0
    >>> decode_read_fraction({"id": "qwen3-30b-a3b", "size_b": 30})
    0.2
    """
    active = active_size_b(entry)
    if active is None:
        return 1.0
    return round(min(1.0, active / float(entry["size_b"]) + _MOE_SHARED_READ_FRACTION), 4)


# Comfort floor: a model can fit in memory yet decode too slowly to be usable
# interactively. This is the minimum estimated decode rate (tokens/s) below which
# a model is flagged "not comfortable" and is NOT auto-recommended even though it
# fits — the missing half of "fits your hardware" (fits in memory AND runs at a
# tolerable speed). 15 tok/s is a bit faster than a brisk reader, roughly the
# point below which local chat starts to feel like waiting. On an M2 Max
# (400 GB/s) it draws the line just under the 14B class, exactly where a 32B
# model drops to ~7 tok/s. Source: MLX / llama.cpp community UX benchmarks.
COMFORT_TPS: float = 15.0

#: Benchmark axis an embedding model is judged on. Embedders are not scored on
#: the general/vision axes the other kinds use, so anything ranking them has to
#: reach for this one by name.
EMBED_SCORE_KEY = "mteb"

# Width of the "same quality, really" band on the 0-100 benchmark scale. Two
# models whose scores land inside the same band are treated as indistinguishable
# on quality, which lets a cheaper tiebreak decide between them -- in practice,
# preferring a model already on disk over a 20 GB download.
#
# Deliberately narrow. Benchmark scores are not precise to the point, but they
# are not noise either, and a wide band would quietly let "already pulled" beat
# a genuinely better model. Two points is about the width of the disagreement
# between two leaderboards scoring the same model, which is the error bar this
# is meant to absorb.
QUALITY_TIE_BAND: float = 2.0

# Live-load derating: knocked off the budget on TOP of headroom when the
# machine is demonstrably busy right now (see `detect.server_load`), so two
# machines with identical total capacity do not get identical recommendations
# when one is idle and the other is already saturated. Deliberately coarse —
# a single threshold each, not a continuous curve — because the live values
# are a snapshot, not a stable input worth over-fitting.
_CPU_BUSY_PERCENT: float = 85.0
_CPU_BUSY_DERATE: float = 0.85
_DISK_LOW_GB: float = 10.0
_DISK_LOW_DERATE: float = 0.85

# Hard ceiling on the safety headroom. Headroom is the fraction of the
# accelerator's *usable* pool a model may occupy; anything above 0.5 leaves too
# little room for the OS, the caller's own workload, and KV-cache growth as the
# context fills, and steers the picker toward models that technically load but
# feel starved in practice. Any caller-supplied headroom is clamped down to this;
# it is never exceeded. This is the primary "don't be greedy" guard.
MAX_HEADROOM: float = 0.5

# Bytes per parameter for an unquantised (FP16/BF16) weight — what vLLM loads by
# default from a HuggingFace checkpoint, in contrast to Ollama's Q4 GGUF tags.
_FP16_BYTES_PER_PARAM: float = 2.0

# Multiplier over raw FP16 weights to account for the KV cache, activations, and
# CUDA-graph/runtime buffers vLLM allocates alongside the weights. Deliberately
# conservative: a model that only *just* fits its weights will OOM once a real
# context fills the KV cache.
_VLLM_OVERHEAD: float = 1.15


def model_footprint_gb(entry: dict[str, Any], backend: str = "ollama") -> float:
    """
    Estimate a model's peak inference memory (GB) on a given serving backend.

    Three backends, three different physical situations, and sizing one against
    another's figure is how a picker comes to recommend a model that will not
    load. The catalog's ``ram_gb`` is an **Ollama Q4** estimate. vLLM instead loads the
    full FP16/BF16 HuggingFace weights (~2 bytes/param) plus KV cache and runtime
    buffers, so the same model is markedly heavier there. Sizing a vLLM pick
    against ``ram_gb`` would over-promise and pick a model that will not actually
    fit — the "unrealistic recommendation" this guards against.

    Parameters
    ----------
    entry : dict[str, Any]
        Catalog entry; uses ``ram_gb`` (Ollama) or ``size_b`` (vLLM).
    backend : {'ollama', 'vllm', 'lightweight'}
        Serving backend the footprint is estimated for. Unknown values are
        treated as ``'ollama'`` (the conservative catalog figure). ``'lightweight'``
        streams layers off disk and so reports the resident size of ONE layer
        rather than of the model — see :func:`offload.footprint_gb`.

    Returns
    -------
    float
        Estimated peak memory in GB.

    Examples
    --------
    >>> model_footprint_gb({'id': 'a', 'ram_gb': 9.9, 'size_b': 14})
    9.9
    >>> model_footprint_gb({'id': 'a', 'ram_gb': 9.9, 'size_b': 14}, 'vllm')
    32.2
    >>> # Streaming sizes one layer, not the model: a 70B becomes laptop-sized.
    >>> model_footprint_gb({'id': 'b', 'size_b': 70, 'layers': 80}, 'lightweight')
    6.1
    """
    if backend == "lightweight":
        # Layer streaming breaks the premise every other branch rests on: the
        # model is never resident, one layer is. The arithmetic lives in
        # `offload` with the rest of the streaming reasoning, so there is one
        # place to read it and one place to correct it.
        from . import offload as _offload

        return _offload.footprint_gb(entry)

    ram = float(entry.get("ram_gb", 0) or 0)
    size_b = float(entry.get("size_b", 0) or 0)

    # An entry carrying neither figure cannot be sized, and saying so is the
    # only safe answer. It used to return 0.0 -- absent read as a legitimate
    # zero, the defect family `scripts/measure_absent_vs_zero.py` exists to
    # hunt, and this very line was on its survivor list. The hand review
    # cleared it on the grounds that "the fallback equals the value it would
    # swallow"; here it does not. Zero GB does not mean "unknown", it means
    # "fits on any machine", so a catalog entry with no size at all beat every
    # real model on fit AND on leanness, and was recommended on a machine where
    # nothing real fit. `ollama_library.to_specs` already states the rule this
    # restores: an entry whose size is unknown cannot be sized.
    if ram <= 0 and size_b <= 0:
        return math.inf

    if backend != "vllm":
        return ram if ram > 0 else math.inf
    if size_b <= 0:
        # No parameter count to size FP16 weights from: fall back to the Ollama
        # figure rather than pretend it is free.
        return ram
    fp16 = size_b * _FP16_BYTES_PER_PARAM * _VLLM_OVERHEAD
    # Never report a vLLM footprint smaller than the Q4 estimate — FP16 is always
    # heavier, so the Ollama number is a hard floor.
    return round(max(fp16, ram), 3)


def is_sizeable(entry: dict[str, Any], backend: str = "ollama") -> bool:
    """
    True when `entry` carries enough information to be sized on `backend`.

    A model that cannot be sized is not a candidate: the whole job here is
    comparing a footprint against this machine's memory, and an entry that
    cannot supply one has nothing to compare. Separate from
    :func:`model_footprint_gb` so the call sites that *filter* read as filters
    rather than as float comparisons against infinity.

    Parameters
    ----------
    entry : dict[str, Any]
        Catalog entry.
    backend : {'ollama', 'vllm'}
        Serving backend the footprint would be estimated for.

    Returns
    -------
    bool
        False when neither ``ram_gb`` nor ``size_b`` yields a usable footprint.
    """
    return math.isfinite(model_footprint_gb(entry, backend))


def sizeable_only(
    entries: list[dict[str, Any]], backend: str = "ollama", where: str = "selection"
) -> list[dict[str, Any]]:
    """
    Drop entries that cannot be sized, saying how many and from where.

    Announced rather than silent, by the same rule the backend gate follows: a
    pool quietly shrinking is how a caller concludes their catalog was
    considered when half of it was skipped.

    Parameters
    ----------
    entries : list of dict
        Candidate catalog entries.
    backend : {'ollama', 'vllm'}
        Serving backend the footprint would be estimated for.
    where : str
        Caller name, used in the warning so the message names the decision the
        entries were dropped from.

    Returns
    -------
    list of dict
        Only the entries that can be sized.
    """
    kept = [e for e in entries if is_sizeable(e, backend)]
    dropped = len(entries) - len(kept)
    if dropped:
        subject = "entry carries" if dropped == 1 else "entries carry"
        logger.warning(
            f"{dropped} catalog {subject} neither ram_gb nor size_b and cannot "
            f"be sized; excluded from {where}. An entry with no size would "
            "otherwise fit every machine."
        )
    return kept


def usable_pool_gb(hw: dict[str, float | None]) -> float:
    """
    The accelerator's usable memory pool (GB), before any safety headroom.

    The first half of :func:`effective_budget`, split out because one backend
    needs it on its own. On Apple Silicon the usable pool is NOT the whole
    unified memory — Metal caps GPU allocations at about 66% of a pool up to
    36 GB and 75% above it, beyond which inference spills to CPU. A discrete
    GPU's VRAM is nearly all usable; a CPU-only machine is held to half its RAM.

    Every caller sizing a model that STAYS in memory wants
    :func:`effective_budget` instead: the extra headroom is what leaves room for
    the OS, the caller's own workload and KV-cache growth. The exception is
    layer streaming, where what occupies memory is one transient layer that the
    runtime frees per layer, and where the KV cache is sized explicitly rather
    than absorbed into a margin (see :func:`offload.footprint_gb`) — applying
    the headroom there would reserve the same memory twice and reject the models
    the backend exists to run.

    Parameters
    ----------
    hw : dict[str, float | None]
        Output of :func:`detect.available_memory`.

    Returns
    -------
    float
        Usable pool in GB.

    Examples
    --------
    >>> usable_pool_gb({'unified_gb': 96.0, 'vram_gb': None, 'ram_gb': 96.0})
    72.0
    >>> usable_pool_gb({'unified_gb': 8.0, 'vram_gb': None, 'ram_gb': 8.0})
    5.28
    >>> usable_pool_gb({'unified_gb': None, 'vram_gb': 24.0, 'ram_gb': 64.0})
    22.08
    >>> usable_pool_gb({'unified_gb': None, 'vram_gb': None, 'ram_gb': 32.0})
    16.0
    """
    if hw.get("unified_gb"):
        pool = float(hw["unified_gb"])  # type: ignore[arg-type]
        cap = (
            _APPLE_GPU_FRACTION_LARGE if pool > _APPLE_SMALL_POOL_GB else _APPLE_GPU_FRACTION_SMALL
        )
        return round(pool * cap, 3)
    if hw.get("vram_gb"):
        return round(float(hw["vram_gb"]) * _DISCRETE_VRAM_FRACTION, 3)  # type: ignore[arg-type]
    return round(float(hw.get("ram_gb") or 8.0) * _CPU_RAM_FRACTION, 3)


def effective_budget(
    hw: dict[str, float | None],
    headroom: float = MAX_HEADROOM,
    load: dict[str, Any] | None = None,
) -> float:
    """
    Compute the memory budget (GB) a model may occupy at run time.

    The budget is the accelerator's usable memory pool, scaled by an extra
    ``headroom`` margin left for the operating system, your own application, and
    KV-cache growth as context fills. On Apple Silicon the usable pool is *not*
    the whole unified memory: Metal caps GPU allocations at about 66% of the
    pool at or below 36 GB and about 75% above it, beyond which inference spills
    to CPU. Compare a catalog entry's ``ram_gb`` (already a peak-inference
    estimate, weights plus a moderate KV cache) against this budget.

    Parameters
    ----------
    hw : dict[str, float | None]
        Output of :func:`detect.available_memory`. Expected keys:
        ``unified_gb``, ``vram_gb``, ``ram_gb``.
    headroom : float
        Extra safety fraction applied on top of the accelerator cap, reserving
        room for the OS, the caller's workload, and KV growth. Defaults to
        :data:`MAX_HEADROOM` (0.5) and is **clamped** down to it — a larger value
        is never honoured, to keep picks realistic.
    load : dict or None
        Live server state from :func:`detect.server_load` (``available_ram_gb``,
        ``cpu_percent``, ``disk_free_gb``, ...). When given, the theoretical
        accelerator budget is additionally capped at what is ACTUALLY free
        right now (another process, or an already-running engine, holds memory
        the static hardware totals in ``hw`` know nothing about), and further
        derated when the CPU is already saturated or the disk is nearly full.
        ``None`` (the default) reproduces the pre-existing, load-blind
        behaviour exactly.

    Returns
    -------
    float
        Effective memory budget in GB.

    Examples
    --------
    >>> effective_budget({'unified_gb': 96.0, 'vram_gb': None, 'ram_gb': 96.0})
    36.0
    >>> effective_budget({'unified_gb': None, 'vram_gb': 24.0, 'ram_gb': 64.0})
    11.04
    >>> # headroom above the 0.5 ceiling is clamped, not honoured
    >>> effective_budget({'unified_gb': 96.0, 'vram_gb': None, 'ram_gb': 96.0}, headroom=0.85)
    36.0
    >>> # a busy machine gets a smaller budget than an idle one with the same hardware
    >>> hw = {'unified_gb': 96.0, 'vram_gb': None, 'ram_gb': 96.0}
    >>> effective_budget(hw, load={'available_ram_gb': 10.0})
    10.0
    """
    # Clamp to the hard ceiling: an over-generous headroom is the main source of
    # unrealistically large picks, so it is silently reduced, never exceeded.
    headroom = min(headroom, MAX_HEADROOM)
    budget = usable_pool_gb(hw) * headroom

    if load:
        # Never let the theoretical accelerator cap exceed what is actually
        # free right now. Exact for Apple Silicon and the CPU-only branch
        # (their pool IS system RAM); a conservative-but-not-exact cap for a
        # discrete GPU, since VRAM and system RAM are separate pools and this
        # only catches the "system RAM itself is also exhausted" case.
        live_ram = load.get("available_ram_gb")
        if live_ram is not None:
            budget = min(budget, float(live_ram))

        # A saturated CPU or a nearly-full disk make this a bad moment to load
        # one more model regardless of memory headroom — derate further so the
        # pick reflects that, rather than only ever reacting to memory.
        cpu_percent = load.get("cpu_percent")
        if cpu_percent is not None and cpu_percent >= _CPU_BUSY_PERCENT:
            budget *= _CPU_BUSY_DERATE
        disk_free_gb = load.get("disk_free_gb")
        if disk_free_gb is not None and disk_free_gb <= _DISK_LOW_GB:
            budget *= _DISK_LOW_DERATE

    return round(budget, 3)


def estimated_tokens_per_second(
    entry: dict[str, Any],
    bandwidth_gbs: float | None,
    backend: str = "ollama",
    calibrated: bool = True,
    *,
    disk_read_gbs: float | None = None,
    two_dies: bool = False,
) -> float | None:
    """
    Estimate local decode throughput (tokens/s) for a model on this machine.

    Token generation is memory-bandwidth bound: each new token requires reading
    the model's active weights from memory once, so the ceiling is
    ``bandwidth / model_bytes``. Under llama.cpp (``'ollama'``) that ceiling
    goes through :func:`practical_tokens_per_second`, the power law fitted on
    published measurements; under vLLM, for which no measurement was fitted,
    it is derated by a constant efficiency (:data:`_VLLM_DECODE_EFFICIENCY`).
    It describes steady-state generation, not the compute-bound prefill of a
    long prompt.

    Parameters
    ----------
    entry : dict[str, Any]
        Catalog entry; its :func:`model_footprint_gb` is the active-model size.
    bandwidth_gbs : float or None
        Memory bandwidth in GB/s from :func:`detect.compute_profile`. When None
        (unknown hardware, e.g. an unrecognised discrete-GPU model) the
        estimate is not computable and None is returned.
    backend : {'ollama', 'vllm', 'lightweight'}
        Serving backend. ``'lightweight'`` switches the whole model: throughput is
        bounded by disk read bandwidth rather than memory bandwidth, and
        ``disk_read_gbs`` is the input that matters (see
        :func:`offload.estimated_tokens_per_second`). For the other two it
        affects both the size proxy (heavier FP16 weights
        under vLLM decode more slowly than the Q4 Ollama figure) AND the
        decode efficiency (vLLM's PagedAttention + CUDA-graph decode tracks
        closer to the bandwidth ceiling than llama.cpp's — confirmed to
        differ on identical Ubuntu + discrete-GPU hardware, not just a
        cross-platform artifact).
    two_dies : bool
        The chip is two dies bridged together (Apple's Ultra), which reach less
        of their published bandwidth; see :func:`detect.compute_profile`. Read
        under llama.cpp only.
    calibrated : bool
        Apply this machine's measured correction factor when one exists (see
        :func:`throughput.calibration_factor`). On by default: an estimate that
        has been corrected against a real measurement on this hardware is
        strictly better than one that has not. Pass False to see the raw
        bandwidth model, which is what the calibration itself is derived
        against -- leaving it True there would feed the correction back into
        its own input. Ignored under ``backend='lightweight'``: the calibration was
        measured against a memory-bound decode and does not describe a
        disk-bound one.
    disk_read_gbs : float or None
        Sequential disk read bandwidth in GB/s, from
        :func:`detect.disk_profile`. Only read under ``backend='lightweight'``;
        None lets that branch look it up from the storage class.

    Returns
    -------
    float or None
        Estimated tokens/s, rounded to one decimal, or None when bandwidth or
        model size is unavailable. Under ``backend='lightweight'`` the figure is
        rounded to three decimals instead, because the honest answer there is
        usually a fraction of a token per second.

    Examples
    --------
    >>> entry = {'id': 'a', 'ram_gb': 9.9, 'size_b': 14}
    >>> estimated_tokens_per_second(entry, 400.0, calibrated=False)
    30.7
    >>> estimated_tokens_per_second(entry, None) is None
    True
    >>> # A mixture of experts decodes at the speed of what it routes to.
    >>> estimated_tokens_per_second(
    ...     {'id': 'qwen3-30b-a3b', 'ram_gb': 16.3, 'size_b': 30}, 400.0, calibrated=False)
    78.1
    >>> # Same model, streamed off a 4 GB/s drive: a thousand times slower.
    >>> estimated_tokens_per_second(entry, 400.0, 'lightweight', disk_read_gbs=4.0)
    0.121
    """
    if backend == "lightweight":
        # A streamed model is bounded by the DISK, not the memory bus: the
        # weights are not resident, so every token re-reads the checkpoint.
        # Handing this branch `bandwidth_gbs` would report a rate three orders
        # of magnitude too high.
        from . import offload as _offload

        read_gbs = disk_read_gbs
        if read_gbs is None:
            from . import detect as _detect

            read_gbs = _detect.disk_profile().get("read_gbs")
            logger.debug(
                f"No disk bandwidth supplied for the lightweight estimate of "
                f"{entry.get('id', '?')}; read {read_gbs} GB/s from the storage class."
            )
        # Deliberately NOT calibrated: `throughput.calibration_factor` is
        # measured against memory-bound Ollama/vLLM decodes, and a correction
        # for one bottleneck does not transfer to another.
        return _offload.estimated_tokens_per_second(entry, read_gbs)

    if not bandwidth_gbs:
        return None
    ram = model_footprint_gb(entry, backend)
    # `<= 0` no longer covers it: an entry that cannot be sized now reports an
    # infinite footprint, and dividing by that yields a confident 0.0 tok/s
    # where the honest answer is "no estimate". Same distinction as the
    # footprint itself — unknown is not a very small number.
    if ram <= 0 or not math.isfinite(ram):
        return None
    # A mixture of experts reads its routed experts only, not every resident
    # byte: see `decode_read_fraction`.
    read_gb = ram * decode_read_fraction(entry)
    if backend == "vllm":
        raw = bandwidth_gbs / read_gb * _VLLM_DECODE_EFFICIENCY
    else:
        raw = practical_tokens_per_second(bandwidth_gbs, read_gb, two_dies=two_dies) or 0.0

    if calibrated:
        # The fit is an average over other people's hardware, so on
        # any one machine it carries a systematic bias. The bias belongs to the
        # machine much more than to the model, so correcting by it transfers:
        # having measured one model, every other estimate on this machine gets
        # closer to the truth, including for models that were never pulled.
        #
        # Tested rather than asserted (scripts/validate_calibration.py): on an
        # Apple M2 Max the correction helped in every direction tried, cutting
        # the error from 64-118% down to 17-25%. Closer, not close -- which is
        # why a measurement, where one exists, is preferred to this.
        from . import throughput as _throughput

        calibration = _throughput.calibration_factor()
        if calibration is not None:
            factor, samples = calibration
            logger.debug(
                f"Applying measured throughput calibration {factor} "
                f"({samples} sample(s) on this machine) to the estimate for "
                f"{entry.get('id', '?')}."
            )
            raw *= factor

    return round(raw, 1)


def _benchmark_score(
    entry: dict[str, Any],
    kind: Literal["llm", "vlm"],
    application: str | None = None,
) -> float:
    """
    Extract the relevant benchmark score for ranking.

    *application* is looked up in :data:`_APP_BENCH_PRIORITY` and the first
    non-null benchmark in that priority list is used. ``None`` -- and any
    keyword the table does not know -- resolves through
    :data:`_DEFAULT_APPLICATION` to ``vision`` for a VLM and ``generalist``
    for an LLM, so there is exactly one rule rather than a default rule that
    can drift from the named one. Falls back to 0.0 when every axis in the
    list is null.

    Explicit ``is not None`` checks throughout, so a legitimately-recorded
    score of 0.0 is honoured rather than silently treated as missing.

    Parameters
    ----------
    entry : dict[str, Any]
        A catalog entry dict.
    kind : {'llm', 'vlm'}
        The inference kind being selected.
    application : str or None
        Optional use-case keyword (e.g. ``"code"``, ``"math"``, ``"ocr"``).
        ``None`` uses the kind's default list.

    Returns
    -------
    float
        Benchmark score, or 0.0 if absent.

    Examples
    --------
    An entry scored only by LM Arena -- which is every entry a
    ``catalog update --arena`` refresh touches, since the spec sources
    publish no benchmarks -- is read by the default path, not ranked at zero:

    >>> refreshed = {"benchmarks": {"general": None, "arena": 84.0}}
    >>> _benchmark_score(refreshed, "llm")
    84.0
    >>> _benchmark_score(refreshed, "llm", "generalist")   # same answer
    84.0

    A measured score always beats the fallback behind it:

    >>> _benchmark_score({"benchmarks": {"general": 60, "arena": 84.0}}, "llm")
    60.0
    """
    found = resolve_benchmark(entry, kind, application)
    return 0.0 if found is None else found[1]


def benchmark_score_or_none(
    entry: dict[str, Any],
    kind: Literal["llm", "vlm"],
    application: str | None = None,
) -> float | None:
    """
    Same lookup as :func:`_benchmark_score`, but None when no axis is populated.

    The two answers ``_benchmark_score`` cannot tell apart are "measured at
    zero" and "nobody measured it", and it reports both as ``0.0``. Sorting by
    raw score does not care -- an unscored model goes last either way. A
    min-max *normalisation* does: a single unscored candidate pulls the bottom
    of the quality range down to zero, compressing every real score toward the
    top and quietly handing the decision to whatever axis it is blended with
    (see :func:`cloud_catalog.rank_cloud`, where that axis is price).

    So the caller that normalises asks this one, and leaves the unscored out of
    the range rather than at the floor of it.

    Parameters
    ----------
    entry : dict[str, Any]
        A catalog entry dict.
    kind : {'llm', 'vlm'}
        The inference kind being selected.
    application : str or None
        Optional use-case keyword; resolved exactly as in
        :func:`_benchmark_score`.

    Returns
    -------
    float or None
        The score, or None when every axis in the priority list is null.

    Examples
    --------
    >>> benchmark_score_or_none({"benchmarks": {"general": 0.0}}, "llm")
    0.0
    >>> benchmark_score_or_none({"benchmarks": {"general": None}}, "llm") is None
    True
    >>> benchmark_score_or_none({"benchmarks": {"arena_code": 96.1}}, "llm") is None
    True
    """
    found = resolve_benchmark(entry, kind, application)
    return None if found is None else found[1]


def resolve_benchmark(
    entry: dict[str, Any],
    kind: Literal["llm", "vlm"],
    application: str | None = None,
) -> tuple[str, float] | None:
    """
    Which axis supplies this entry's score, and what it says.

    The single implementation behind :func:`_benchmark_score` and
    :func:`benchmark_score_or_none` — and the one a caller asks when the axis
    matters as much as the number. It often does: a priority list falls through
    until something is populated, so two candidates in the same ranking can be
    scored on different measurements. 88 from an MMLU-style suite and 86 from a
    human-preference leaderboard are both "out of 100" and are not the same
    quantity, and a table that prints only the numbers invites a comparison
    nobody verified.

    Parameters
    ----------
    entry : dict[str, Any]
        A catalog entry dict.
    kind : {'llm', 'vlm'}
        The inference kind being selected.
    application : str or None
        Optional use-case keyword; ``None`` resolves through
        :data:`_DEFAULT_APPLICATION`.

    Returns
    -------
    tuple[str, float] or None
        ``(axis name, score)``, or None when every axis in the list is null.

    Examples
    --------
    >>> resolve_benchmark({"benchmarks": {"general": 88}}, "llm")
    ('general', 88.0)
    >>> resolve_benchmark({"benchmarks": {"general": None, "arena": 85.2}}, "llm")
    ('arena', 85.2)
    >>> resolve_benchmark({"benchmarks": {}}, "llm") is None
    True
    """
    benchmarks = entry.get("benchmarks") or {}
    key = (application or "").strip().lower()
    priority = _APP_BENCH_PRIORITY.get(key)
    if priority is None:
        priority = _APP_BENCH_PRIORITY[_DEFAULT_APPLICATION["vlm" if kind == "vlm" else "llm"]]
    for axis in priority:
        val = benchmarks.get(axis)
        if val is not None:
            return axis, float(val)
    return None


def select(
    hw: dict[str, float | None],
    catalog: list[dict[str, Any]],
    kind: Literal["llm", "vlm"],
    headroom: float = MAX_HEADROOM,
    application: str | None = None,
    backend: str = "ollama",
    load: dict[str, Any] | None = None,
    require_structured: bool = True,
) -> dict[str, Any]:
    """
    Pick the best-scoring model that fits in available memory.

    Candidates for a 'vlm' selection include both VLMs and LLMs with vision
    capability (kind == 'vlm'). Candidates for a 'llm' selection include
    text-only LLMs and VLMs (since a VLM handles text-only prompts equally).

    Selection order:

    1. Filter: keep entries whose ``ram_gb`` fits within the effective budget.
    2. Rank: structured-output capability first (a model that cannot honour
       Ollama structured output is never chosen over one that can), then
       benchmark score (application-specific if given, else vision for VLM or
       general for LLM). This matches :func:`rank`, so ``rank(...)[0]`` and
       ``select(...)`` agree.
    3. Last resort: if nothing fits, return the smallest model in the catalog
       rather than raising; the caller decides whether to warn the user.

    Parameters
    ----------
    hw : dict[str, float | None]
        Output of :func:`detect.available_memory`.
    catalog : list[dict[str, Any]]
        Merged model entries from :func:`catalog.load_catalog`.
    kind : {'llm', 'vlm'}
        The type of model to select.
    headroom : float
        Extra safety on top of the accelerator cap. Clamped to
        :data:`MAX_HEADROOM` (0.5); default 0.5.
    application : str or None
        Optional use-case keyword (``"code"``, ``"math"``, ``"ocr"``,
        ``"vision"``, ``"chat"``, ``"generalist"``).  Selects the benchmark
        axis used for scoring.  ``None`` uses the default kind-based rule.
    backend : {'ollama', 'vllm'}
        Serving backend, so memory fit is checked against the footprint that
        actually loads (FP16 for vLLM, Q4 ``ram_gb`` for Ollama).
    load : dict or None
        Live server state from :func:`detect.server_load`, forwarded to
        :func:`effective_budget`. None reproduces the load-blind behaviour.

    Returns
    -------
    dict[str, Any]
        The selected catalog entry.

    Raises
    ------
    ValueError
        If the catalog is empty.

    Examples
    --------
    >>> hw = {'unified_gb': 96.0, 'vram_gb': None, 'ram_gb': 96.0}
    >>> catalog = [{'id': 'v', 'kind': 'vlm', 'ram_gb': 9.0,
    ...             'benchmarks': {'vision': 80}}]
    >>> select(hw, catalog, kind='vlm')['id']
    'v'
    """
    if not catalog:
        logger.error("Catalog is empty; cannot select a model.")
        raise ValueError("Catalog is empty; cannot select a model.")

    # VLMs can answer text-only queries, so they count as valid LLM candidates too
    if kind == "vlm":
        candidates = [e for e in catalog if e.get("kind") == "vlm"]
    else:
        # LLM selection accepts both pure LLMs and VLMs (VLMs subsume LLMs)
        candidates = [e for e in catalog if e.get("kind") in {"llm", "vlm"}]

    if not candidates:
        candidates = list(catalog)

    # Before anything is compared against a budget: an entry with no size is
    # not a smaller model, it is an unknown one. Left in, it won both the fit
    # test and the `smallest` fallback below.
    candidates = sizeable_only(candidates, backend, where="select()")
    if not candidates:
        logger.error("No catalog entry carries a usable size; cannot select a model.")
        raise ValueError("No catalog entry carries a usable size; cannot select a model.")

    budget = effective_budget(hw, headroom=headroom, load=load)

    # Keep only models whose backend-specific footprint fits the safety budget
    fitting = [e for e in candidates if model_footprint_gb(e, backend) <= budget]

    if fitting:
        # Structured-output capability is the primary key, exactly as in rank():
        # a model that can't honour Ollama structured output is never chosen over
        # a capable one, however high its raw score. This keeps select() and
        # rank()[0] in agreement, so the library and the CLI recommend the same
        # model. Absent field defaults to capable.
        def _sort_key(e: dict[str, Any]) -> tuple[bool, float]:
            # See rank(): only a demotion when the job actually needs schemas.
            structured_ok = not require_structured or e.get("structured_output", True) is not False
            return (structured_ok, _benchmark_score(e, kind, application))

        return max(fitting, key=_sort_key)

    # Nothing fits: return the smallest model as a last resort so the caller
    # can surface a useful warning rather than crashing entirely
    smallest = min(candidates, key=lambda e: model_footprint_gb(e, backend))
    logger.warning(
        f"No {kind} model fits the {budget:.1f} GB budget; "
        f"falling back to smallest: {smallest.get('id')}"
    )
    return smallest


def rank(
    hw: dict[str, float | None],
    catalog: list[dict[str, Any]],
    kind: Literal["llm", "vlm"],
    headroom: float = MAX_HEADROOM,
    application: str | None = None,
    backend: str = "ollama",
    load: dict[str, Any] | None = None,
    bandwidth_gbs: float | None = None,
    min_tps: float | None = None,
    installed: set[str] | None = None,
    require_structured: bool = True,
    disk_read_gbs: float | None = None,
    two_dies: bool = False,
) -> list[dict[str, Any]]:
    """
    Return all candidates sorted by benchmark score, annotated with fit status.

    Each entry in the result gets a ``_fits`` key (bool) indicating whether it
    fits within the effective budget. The top entry is identical to what
    :func:`select` would return.

    Parameters
    ----------
    hw : dict[str, float | None]
        Output of :func:`detect.available_memory`.
    catalog : list[dict[str, Any]]
        Merged model entries from :func:`catalog.load_catalog`.
    kind : {'llm', 'vlm'}
        The inference kind to filter and rank by.
    headroom : float
        Extra safety on top of the accelerator cap. Clamped to
        :data:`MAX_HEADROOM` (0.5); default 0.5.
    application : str or None
        Optional use-case keyword (``"code"``, ``"math"``, ``"ocr"``,
        ``"vision"``, ``"chat"``, ``"generalist"``).  Drives which benchmark
        column is used for ranking.
    backend : {'ollama', 'vllm'}
        Serving backend, so ``_fits`` reflects the footprint that actually
        loads (FP16 for vLLM, Q4 ``ram_gb`` for Ollama).
    load : dict or None
        Live server state from :func:`detect.server_load`, forwarded to
        :func:`effective_budget`. None reproduces the load-blind behaviour.
    bandwidth_gbs : float or None
        Memory bandwidth from :func:`detect.compute_profile`, used to estimate
        throughput for candidates with no measurement. None leaves the
        throughput annotations unpopulated unless a measurement exists.
    disk_read_gbs : float or None
        Sequential disk read bandwidth from :func:`detect.disk_profile`, used
        only under ``backend='lightweight'``, where throughput is bounded by the
        drive rather than the memory bus.
    two_dies : bool
        The chip is two bridged dies (``compute_profile()["two_dies"]``); see
        :func:`estimated_tokens_per_second`.
    min_tps : float or None
        Throughput floor in tokens/s. A candidate **measured** below it on this
        machine is demoted out of auto-selection, in the same way and for the
        same reason as one that does not fit memory. A candidate merely
        *estimated* below it is annotated and left in place: the estimator was
        measured here to run optimistic by a wide margin, so letting it
        disqualify anything would reject models that run perfectly well. None
        disables the check entirely.
    require_structured : bool
        Whether schema-constrained output is a requirement of the job. True
        (the default) demotes a model that cannot honour Ollama structured
        output below one that can, however well it scores. False drops that
        key entirely, for a caller whose brief says it does not need schemas.
    installed : set of str or None
        Model tags already present on the machine. Used only to break ties
        between candidates of comparable quality (within
        :data:`QUALITY_TIE_BAND`), never to promote a worse model over a better
        one: at equal quality a model already on disk beats a 20 GB download,
        and at unequal quality the better model still wins. Passed in rather
        than probed here so that ranking stays a pure function and no network
        call hides inside a sort.

    Returns
    -------
    list[dict[str, Any]]
        Candidates sorted descending by benchmark score, each annotated with
        ``_fits``, and with ``_tps`` / ``_tps_basis`` / ``_comfy`` when a
        throughput figure could be obtained.

    Examples
    --------
    >>> catalog = [{'id': 'v', 'kind': 'vlm', 'ram_gb': 9.0,
    ...             'benchmarks': {'vision': 80}}]
    >>> rank({'unified_gb': 96.0, 'vram_gb': None, 'ram_gb': 96.0}, catalog, 'vlm')[0]['_fits']
    True
    """
    from . import throughput as _throughput

    if kind == "vlm":
        candidates = [e for e in catalog if e.get("kind") == "vlm"]
    else:
        candidates = [e for e in catalog if e.get("kind") in {"llm", "vlm"}]

    if not candidates:
        candidates = list(catalog)

    # Same rule as `select`, and the reason it has to be here too: `recommend`
    # reaches `_pick_sufficient` through this function, and that pick takes the
    # LEANEST candidate within a few benchmark points -- which an unsizeable
    # entry wins outright at a reported 0.0 GB.
    candidates = sizeable_only(candidates, backend, where="ranking")

    budget = effective_budget(hw, headroom=headroom, load=load)

    annotated = []
    for entry in candidates:
        copy = dict(entry)
        copy["_fits"] = model_footprint_gb(entry, backend) <= budget

        # A measurement for this exact (model, machine) pair beats an estimate,
        # which is the whole argument of this package applied to itself. Only a
        # figure from the serving daemon's own decode clock is trusted here --
        # a wall-clock figure also contains prompt processing and queueing, so
        # it understates speed, and understating is what would wrongly demote a
        # model below.
        # A measurement is per (model, machine) -- but NOT per backend, and a
        # streamed decode has nothing in common with the Ollama decode the
        # store recorded. Reusing one here would report 30 tok/s for a model
        # that streams at 0.03.
        measured = (
            None
            if backend == "lightweight"
            else _throughput.measured_tps(str(copy.get("id") or ""), trusted_only=True)
        )
        if measured is not None:
            copy["_tps"] = measured
            copy["_tps_basis"] = "measured"
        else:
            estimated = estimated_tokens_per_second(
                entry, bandwidth_gbs, backend, disk_read_gbs=disk_read_gbs, two_dies=two_dies
            )
            copy["_tps"] = estimated
            copy["_tps_basis"] = "estimated" if estimated is not None else None

        if min_tps is not None and copy["_tps"] is not None:
            copy["_comfy"] = bool(copy["_fits"]) and copy["_tps"] >= min_tps
        annotated.append(copy)

    # Two primary sort keys ahead of raw benchmark score, both of the same
    # shape: a model that cannot do the job is demoted below one that can, no
    # matter how well it scores, but stays in the list so a caller who wants it
    # on purpose can still find it.
    #
    # 1. Structured output. The helper routes every task through a JSON schema,
    #    so a model that can't honour Ollama structured output (the Qwen3-VL
    #    family returns empty) is out of auto-selection. Absent field defaults
    #    to True (assume capable) for forward compatibility.
    # 2. A throughput floor that was actually MEASURED below on this machine.
    #    This is the half of "fits your hardware" that used to be advisory: a
    #    model too slow to use here is as unusable as one that does not fit in
    #    memory, and it is now treated the same. An estimate never demotes --
    #    `_measured_slow` is False unless the figure came from a measurement --
    #    so a machine that has never run `pull` ranks exactly as it did before.
    # 3. Among candidates of indistinguishable quality, prefer one already on
    #    disk. This is a tiebreak and nothing more: the banded score is compared
    #    FIRST, so a genuinely better model still wins however large its
    #    download. It only decides when the benchmark cannot, which is the case
    #    where the honest answer is "either, so take the cheap one".
    present = installed or set()

    def _sort_key(e: dict[str, Any]) -> tuple[bool, bool, float, bool, float]:
        # Only a demotion when the caller says the job needs schemas. A brief
        # declaring `structured_output: false` is saying the opposite, and
        # ignoring it cost that caller the better model for nothing.
        structured_ok = not require_structured or e.get("structured_output", True) is not False
        measured_slow = (
            min_tps is not None
            and e.get("_tps_basis") == "measured"
            and e.get("_tps") is not None
            and float(e["_tps"]) < min_tps
        )
        score = _benchmark_score(e, kind, application)
        band = (score // QUALITY_TIE_BAND) * QUALITY_TIE_BAND if QUALITY_TIE_BAND > 0 else score
        ident = str(e.get("id") or "")
        # Plain membership is both necessary and sufficient: `pull.installed_tags`
        # already adds the bare form for a `:latest` tag and only for that, so a
        # looser `name.split(":")[0]` test would call `gemma3:12b` installed when
        # the daemon holds nothing but `gemma3:latest` -- a different model.
        already_here = ident in present
        return (structured_ok, not measured_slow, band, already_here, score)

    ranked = sorted(annotated, key=_sort_key, reverse=True)
    for entry in ranked:
        ident = str(entry.get("id") or "")
        entry["_installed"] = ident in present
    return ranked
