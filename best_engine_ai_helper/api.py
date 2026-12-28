"""
api — FastAPI HTTP surface for best-engine-ai-helper.

Exposes the two calls the GUI needs:

- ``GET /api/system``    — detected hardware + compute profile + memory budget.
- ``GET /api/lightweight``    — whether layer streaming is available/warranted here,
  and which too-large models it would unlock (see
  :mod:`best_engine_ai_helper.offload`).
- ``POST /api/recommend`` — a free-text task -> the same report ``recommend()``
  produces for the CLI's ``report`` command, as JSON, plus the best PAID model
  under ``"cloud"`` (reference only, on by default; see ``cli.py``'s
  ``report --cloud``).

It also mounts the **OpenAI-compatible** surface from
:mod:`best_engine_ai_helper.openai_api` on the same app: ``/v1/models``,
``/v1/chat/completions`` (text and vision, streaming or not),
``/v1/completions``, ``/v1/embeddings`` and ``/v1/images/generations``. Point
any OpenAI SDK at ``http://127.0.0.1:8000/v1`` and ask for the model named
``best`` — from the outside this package then behaves like an OpenAI endpoint,
while inside it is choosing the model this machine should actually run.

A minimal single-page GUI is served at ``GET /gui`` (``GET /`` redirects
there): it shows the machine's characteristics and lets you type a task
description to get the best local engine(s) for it, alongside the best paid
model for comparison. It is bilingual —
French by default, English at ``GET /gui?lang=en`` — with a header link to
switch between the two.

Run the app with any ASGI server::

    uvicorn best_engine_ai_helper.api:app --port 8000
    # or: best-engine-ai-helper gui

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import os_helper as osh
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import catalog as _catalog
from . import cloud_catalog as _cloud_catalog
from . import detect as _detect
from . import observe as _observe
from .engine import default_backend as _default_backend
from .gui import render_gui
from .openai_api import install_error_handlers as _install_openai_errors
from .openai_api import router as _openai_router
from .recommend import cloud_recommend as _cloud_recommend_engines
from .recommend import recommend as _recommend_engines
from .score import MAX_HEADROOM as _MAX_HEADROOM
from .score import effective_budget as _effective_budget

_STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Best Engine AI Helper",
    description="Detect this machine's hardware and recommend the best local LLM/VLM engine(s).",
)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

# The OpenAI-compatible surface, on the same app rather than a second server:
# one process, one port, one thing to start. `/api/*` is this package's own
# idiom (hardware, recommendations, decisions); `/v1/*` is somebody else's
# protocol, implemented so an existing client needs no changes at all. Keeping
# them side by side is deliberate — the `/v1` caller never has to learn this
# package, and the `/api` caller never has to pretend to be OpenAI.
app.include_router(_openai_router)
# And its error envelope: FastAPI nests a raised detail under `detail`, which
# is one level too deep for a client reading `error.message`.
_install_openai_errors(app)


class RecommendRequest(BaseModel):
    """Body for ``POST /api/recommend``."""

    task: str | None = None
    # Matches score.MAX_HEADROOM: a larger value is silently clamped down to
    # it inside effective_budget, so a bigger default here would be dishonest.
    headroom: float = _MAX_HEADROOM
    # Off by default: weighing live server load (free RAM, CPU/GPU/disk usage,
    # already-running engines) adds a probe (~0.1-0.5s) and makes the result
    # depend on this exact moment rather than the hardware alone — see
    # cli.py's --live for the same trade-off spelled out.
    live: bool = False
    # On by default, matching `report`'s own default: the best PAID model for
    # the task, reference only (no API key read, no network call — it ranks
    # the bundled pricing.yaml catalog). See cli.py's `report --cloud`.
    cloud: bool = True
    quality_vs_cost: float = _cloud_catalog.DEFAULT_QUALITY_VS_COST
    cloud_provider: str | None = None


def _system_info() -> dict[str, Any]:
    """Assemble the hardware snapshot shown at the top of the GUI."""
    hw = _detect.available_memory()
    compute = _detect.compute_profile()
    return {
        "platform": _detect.platform_name(),
        "chip_vendor": _detect.chip_vendor(),
        "memory": hw,
        "compute": compute,
        "memory_budget_gb": _effective_budget(hw),
        # Raw CPU/GPU facts straight from os_helper (cores, model names,
        # per-GPU VRAM) — distinct from "compute" above (the AI-throughput
        # bandwidth estimate derived from these facts).
        "hardware": osh.hardware_info(),
    }


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirect the bare root path to the browser GUI."""
    return RedirectResponse(url="/gui")


@app.get("/gui", response_class=HTMLResponse, include_in_schema=False)
def gui(lang: str = "fr") -> str:
    """Serve the single-page GUI (``?lang=en`` for English, French by default)."""
    # render_gui falls back to French for any unknown code, so a bad value
    # never errors.
    return render_gui(lang)


@app.get("/api/system")
def system() -> dict[str, Any]:
    """Detected hardware, compute profile, and usable memory budget."""
    return _system_info()


class PreferencesRequest(BaseModel):
    """Preferences to persist. Every field optional: a form saves what changed."""

    quality_vs_cost: float | None = None
    headroom: float | None = None
    min_tps: float | None = None
    local_only: bool | None = None
    live_load: bool | None = None


@app.get("/api/preferences")
def preferences_get() -> dict[str, Any]:
    """The saved preferences, with defaults filled in for anything unset."""
    from . import config as _config

    return _config.load_preferences()


@app.post("/api/preferences")
def preferences_set(body: PreferencesRequest) -> dict[str, Any]:
    """Save preferences and return the full set as now stored.

    Writes `~/.best-engine-ai-helper/preferences.yaml`, deliberately **not**
    `settings.yaml`: that file holds API keys, and a browser form should never
    be in a position to rewrite a file containing secrets. The YAML remains the
    source of truth — this endpoint writes it and reads it back like any other
    client, rather than holding state of its own.
    """
    from . import config as _config

    values = body.model_dump(exclude_none=True)
    # Python's JSON parser accepts the non-standard `NaN` and `Infinity`, and
    # pydantic's float coerces the strings "nan" and "inf". Either reached the
    # file, and then came back from GET as `null`: FastAPI encodes a non-finite
    # float that way, so a field documented as a number stopped being one, on
    # every read, until somebody edited the YAML by hand. Checked here rather
    # than with pydantic's `allow_inf_nan=False`, whose 422 echoes the input
    # back and so cannot itself be encoded: the refusal turned into a 500.
    for key, value in values.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise HTTPException(status_code=422, detail=f"{key} must be a finite number")
    return _config.save_preferences(values)


@app.get("/api/providers")
def providers() -> dict[str, Any]:
    """Which cloud providers are usable right now, and for the rest, why not.

    The package routes on the keys you actually hold, and this is that rule
    made visible: a provider with no key is not a candidate, and the row says
    which variable to set rather than leaving a silently shorter list.

    Reports only whether a key resolved and the NAME of the variable it would
    come from. No key value is ever returned.
    """
    rows = _cloud_catalog.provider_status()
    return {
        "providers": rows,
        "available": sum(1 for r in rows if r["available"]),
        "total": len(rows),
    }


@app.post("/api/recommend")
def recommend(body: RecommendRequest) -> dict[str, Any]:
    """Best local engine(s) for ``body.task`` on this machine's hardware.

    Also carries the best PAID model under ``"cloud"`` unless ``body.cloud`` is
    false — a reference ranking only (no API key, no network call), the same
    one the CLI's ``report --cloud`` shows; see
    :func:`best_engine_ai_helper.recommend.cloud_recommend`.
    """
    hw = _detect.available_memory()
    compute = _detect.compute_profile()
    entries = _catalog.load_catalog()
    load = _detect.server_load() if body.live else None
    rep = _recommend_engines(
        hw, entries, task=body.task, headroom=body.headroom, compute=compute, load=load
    )
    if body.cloud:
        rep["cloud"] = _cloud_recommend_engines(
            body.task, quality_vs_cost=body.quality_vs_cost, provider=body.cloud_provider
        )
    return rep


@app.get("/api/lightweight")
def lightweight(
    measure: bool = False,
    kind: str = "llm",
    answer_tokens: int = 300,
    batch: int = 1,
) -> dict[str, Any]:
    """
    Layer streaming: can this machine do it, should it, and what would it run?

    The read-only half of the ``lightweight`` command group (``status`` plus
    ``plan``) in one call, so the GUI and any other consumer can show the
    capability without shelling out.

    Parameters
    ----------
    measure : bool
        Measure disk read bandwidth instead of reading the storage-class table.
        Off by default: it writes and reads back ~256 MB, which is not something
        a page load should do unasked.
    kind : str
        ``llm`` or ``vlm``.
    answer_tokens : int
        Answer length every timing is computed for. The per-token rate alone
        does not tell a caller whether a job finishes before lunch.
    batch : int
        Sequences answered together. Nearly free in time under streaming (one
        pass is shared) and one KV cache each in memory.

    Returns
    -------
    dict[str, Any]
        ``decision`` (:func:`offload.decide`), ``disk``, ``memory_budget_gb``,
        ``chosen`` (:func:`offload.pick`), the ranked ``plans``, and
        ``comparison`` (:func:`offload.compare`) — the same model streamed
        against the best this machine runs natively, both priced in seconds for
        one answer, which is the decision a caller is actually making.
    """
    from . import offload as _offload

    hw = _detect.available_memory()
    compute = _detect.compute_profile()
    disk = _detect.disk_profile(measure=measure)
    budget = _offload.budget_gb(hw)
    entries = _catalog.servable_only(_catalog.load_catalog(), "lightweight")
    plans = _offload.rank(
        entries,
        budget_gb=budget,
        disk=disk,
        kind="vlm" if kind == "vlm" else "llm",
        batch=batch,
        new_tokens=answer_tokens,
    )
    comparison = _offload.compare(
        _catalog.load_catalog(),
        hw=hw,
        disk=disk,
        bandwidth_gbs=compute.get("bandwidth_gbs"),
        two_dies=bool(compute.get("two_dies")),
        kind="vlm" if kind == "vlm" else "llm",
        native_backend=_default_backend(),
        new_tokens=answer_tokens,
        batch=batch,
    )
    return {
        "decision": _offload.decide(compute=compute, disk=disk),
        "disk": disk,
        "memory_budget_gb": budget,
        "comfort_tps_streaming": _offload.COMFORT_TPS_STREAMING,
        "install": _offload.INSTALL_HINT,
        "chosen": _offload.pick(plans),
        "plans": plans,
        "comparison": comparison,
    }


class BrowserChooseRequest(BaseModel):
    """Body of ``POST /api/browser/choose``: a device, and the ladder to walk.

    ``plan`` is a ladder as ``GET /api/browser/plan`` returns it; absent, the
    ladder for ``usage`` is planned on the spot. ``device`` keys are those of
    :func:`best_engine_ai_helper.browser.choose`, all optional.
    """

    usage: str = "rag-answer"
    plan: dict[str, Any] | None = None
    device: dict[str, Any] = {}


@app.get("/api/browser/plan")
def browser_plan(
    usage: str = "rag-answer",
    lang: list[str] | None = Query(default=None),
    min_score: float | None = None,
) -> dict[str, Any]:
    """
    The ladder of models a web page walks down in the visitor's browser.

    The read-only twin of ``browser plan``: candidates for ``usage`` that run
    in a browser (transformers.js on WebGPU), best first, each with its exact
    files, download size, ``shader-f16`` need and device-memory floor. Models
    measured below ``min_score`` (0.5) on the usage are listed under
    ``excluded`` with the reason. Nothing is downloaded and no model is run.
    """
    from . import browser as _browser

    floor = _browser.DEFAULT_MIN_SCORE if min_score is None else min_score
    try:
        return _browser.plan(usage, languages=lang or None, min_score=floor)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/browser/choose")
def browser_choose(body: BrowserChooseRequest) -> dict[str, Any]:
    """
    Which rung a given device and line would take, and why.

    The reference of the walk a page performs: ``webgpu``, ``f16``,
    ``mobile``, ``save_data``, ``effective_type``, ``device_memory_gb``,
    ``storage_free_bytes``, ``bandwidth_Bps`` and ``cached`` decide it. Returns
    ``candidate`` (or null), ``reason`` and ``seconds`` of download.
    """
    from . import browser as _browser

    try:
        ladder = body.plan if body.plan is not None else _browser.plan(body.usage)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _browser.choose(ladder, body.device)


@app.get("/api/activity")
def activity() -> dict[str, Any]:
    """
    Local activity/cost ledger summary (calls, cost, by user/model, errors).

    Reads the ledger even when THIS process never called ``observe.enable()``
    — e.g. a plain ``uvicorn best_engine_ai_helper.api:app`` that skips the
    CLI's/MCP's auto-enable — by opening the default-path database read-only
    in that case, same fallback :func:`cli.activity_cmd` uses. Never 404s or
    errors over "no data": an unrecorded/empty ledger is a valid, common state.
    """
    ledger = _observe.active_ledger() or _observe.Ledger()
    return ledger.summary()
