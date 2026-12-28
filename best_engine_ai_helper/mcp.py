"""best-engine-ai-helper: Model Context Protocol (MCP) surface.

A thin adapter that exposes the FastAPI app from :mod:`best_engine_ai_helper.api`
as MCP tools, so any MCP-aware host (an agent runtime, an IDE integration, a
custom shell) can call ``/api/system`` (this machine's hardware snapshot),
``/api/recommend`` (the best local LLM/VLM engine for a free-text task, and the
best paid cloud model for it alongside), ``/api/providers`` (which paid
providers hold a usable key) and ``/api/browser/plan`` / ``/api/browser/choose``
(which model a web page can run in the visitor's browser) as first-class tools — the same
detect-then-recommend workflow the CLI's ``detect``/``recommend``/``report``
commands expose. Uses `fastmcp`
(https://github.com/tadata-org/fastmcp): one wrapper publishes the whole
existing HTTP surface, so the routes are never duplicated.

**The `/v1` routes are excluded.** The same app serves an OpenAI-compatible
surface, and publishing ``/v1/chat/completions`` as an MCP tool would make the
description below untrue: an MCP host would gain a tool that runs a model, when
the point of this surface is that it decides and never calls. A host that wants
inference has the OpenAI protocol for it, on the same port.

Needs the ``[mcp]`` extra (``pip install 'best-engine-ai-helper[mcp]'``).
Run the server (HTTP API + MCP endpoint at ``/mcp``)::

    best-engine-ai-helper-mcp                 # console entry point
    python -m best_engine_ai_helper.mcp       # equivalent

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

try:
    from fastmcp import FastMCP
    from fastmcp.server.providers.openapi import MCPType
except ImportError as exc:  # the [mcp] extra is not installed
    raise ImportError(
        "best-engine-ai-helper's MCP server needs the [mcp] extra: "
        "pip install 'best-engine-ai-helper[mcp]'"
    ) from exc

# Reuse the exact same FastAPI app: MCP is a thin wrapper on top, no new routes.
from best_engine_ai_helper.api import app

# Publish the HTTP endpoints (/api/system, /api/recommend) as MCP tools.
#
# The `/v1/*` routes are deliberately NOT published. The app now also serves an
# OpenAI-compatible surface, and exposing `/v1/chat/completions` here would
# make the sentence below false: an MCP host would gain a tool that runs
# inference, when the whole claim of this surface is that it decides and never
# calls. A host that wants inference already has the OpenAI protocol for it,
# over the same port.
# Measured rather than hardcoded: a new `/v1` route must be excluded by having
# been written, not by somebody remembering to add it to a list here.
# Read out of the OpenAPI schema rather than off `app.routes`: an included
# router appears there as one opaque entry, so walking the routes finds no
# `/v1` path at all and the exclusion silently covers nothing (observed — the
# first spelling of this list came back empty while the tools kept appearing).
# The schema is also exactly what fastmcp reads to build its tool list, so
# the two agree by construction, and a `/v1` route added later is excluded by
# having been written rather than by somebody remembering this list.
_INFERENCE_OPERATIONS = sorted(
    str(operation["operationId"])
    for path, methods in app.openapi().get("paths", {}).items()
    if path.startswith("/v1")
    for operation in methods.values()
    if isinstance(operation, dict) and operation.get("operationId")
)

_EXCLUDED_SET = set(_INFERENCE_OPERATIONS)
mcp = FastMCP.from_fastapi(
    app=app,
    name="best-engine-ai-helper",
    # This string is the ONLY thing an MCP host reads before deciding whether to
    # load these tools, so it has to describe what they actually do. It used to
    # say the work happens "entirely on the local machine" and stop there, which
    # had quietly become false by omission: `/api/recommend` has carried a
    # `cloud` ranking for several iterations, and `/api/providers` reports which
    # paid providers hold a usable key. Both still run locally and still make no
    # model call — the distinction worth stating is *no call*, not *no cloud*,
    # because a host told only the second one would never ask for the half of
    # the answer that prices a paid model.
    instructions=(
        "best-engine-ai-helper MCP tools: detect this machine's hardware "
        "(CPU, RAM, GPU, accelerator, memory bandwidth), recommend the best "
        "local LLM/VLM engine(s) for a free-text task, and — in the same "
        "answer — rank the best PAID cloud model for it against a bundled "
        "price-and-benchmark catalogue, plus report which cloud providers hold "
        "a usable API key right now, and plan which model a web page can "
        "run in the visitor's browser (the ladder of candidates for a usage, "
        "and which rung a given device and bandwidth would take). Every one "
        "of those runs on the local "
        "machine and makes no model call and no provider call: hardware "
        "detection, catalogue ranking, and reading whether a key resolves. "
        "Inference itself is reachable on the same port through the "
        "OpenAI-compatible `/v1` routes, which are deliberately not MCP tools."
    ),
    route_map_fn=lambda route, _t: (
        MCPType.EXCLUDE if route.operation_id in _EXCLUDED_SET else MCPType.TOOL
    ),
)
_mcp_app = mcp.http_app(path="/mcp", json_response=True)
_orig_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _mcp_lifespan(target_app: Any) -> AsyncIterator[None]:
    async with _orig_lifespan(target_app):
        async with _mcp_app.lifespan(target_app):
            yield


app.router.lifespan_context = _mcp_lifespan
for _route in _mcp_app.routes:
    app.router.routes.append(_route)


def main(argv: list[str] | None = None) -> None:
    """Console entry point (``best-engine-ai-helper-mcp``): serve the API + MCP endpoint.

    Boots the FastAPI app (now serving both the ``/api/...`` routes, the
    ``/gui`` page, and the ``/mcp`` MCP endpoint) with uvicorn in a single
    worker. Local-first: binds to loopback by default (override with
    ``--host`` / ``--port`` or ``BEST_ENGINE_HOST`` / ``BEST_ENGINE_PORT``).
    A click command, so ``--help`` answers instead of starting the server.
    """
    import os

    import click

    @click.command(context_settings={"help_option_names": ["-h", "--help"]})
    @click.option("--host", envvar="BEST_ENGINE_HOST", default="127.0.0.1", show_default=True)
    @click.option("--port", envvar="BEST_ENGINE_PORT", default=8000, type=int, show_default=True)
    def serve(host: str, port: int) -> None:
        """Serve the best-engine-ai-helper API, GUI and MCP endpoint (/mcp)."""
        import uvicorn

        from . import observe

        # Local-only activity/cost ledger (see observe.py, GET /api/activity); opt out
        # with BEST_ENGINE_NO_LEDGER=1.
        if not os.environ.get("BEST_ENGINE_NO_LEDGER"):
            observe.enable()
        print(f"best-engine-ai-helper API + MCP -> http://{host}:{port}  (MCP at /mcp)")
        uvicorn.run(app, host=host, port=port, workers=1)

    serve.main(args=argv, prog_name="best-engine-ai-helper-mcp")


if __name__ == "__main__":  # pragma: no cover
    main()
