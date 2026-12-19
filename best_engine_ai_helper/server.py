"""
server — the one contract a tool may assume: an OpenAI-compatible server.

A tool in this suite needs a model that answers ``POST /v1/chat/completions``
(text and images alike) and, to check it is there, ``GET /v1/models``. Nothing
else: no ``/api/tags``, no ``/api/generate``, no ``ollama pull``. llama.cpp's
``llama-server``, vLLM, LM Studio, SGLang, TGI, Ollama under ``/v1`` and the
cloud providers all qualify, so the tool runs against whichever one the user
has.

The address, the model tags and the key come from :mod:`config`, in its usual
precedence (env, then the ``config.json`` written by ``pull``, then the
defaults). A tool builds its ``engine=`` with :func:`engine`, checks the server
with :func:`served_models`, and names the server in its error message with
:func:`describe`.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import logging
from typing import Any

from . import config as _config

logger = logging.getLogger(__name__)


def v1_url(base_url: str | None, path: str) -> str:
    """Join ``path`` under the server's ``/v1`` root.

    Accepts a base URL with or without a trailing ``/v1``, the same rule the
    chat transport applies, so ``http://host:8080`` and ``http://host:8080/v1``
    reach the same route.

    Examples
    --------
    >>> v1_url("http://localhost:8080", "models")
    'http://localhost:8080/v1/models'
    >>> v1_url("https://api.mistral.ai/v1/", "chat/completions")
    'https://api.mistral.ai/v1/chat/completions'
    """
    base = (base_url or _config.base_url()).rstrip("/")
    root = base if base.endswith("/v1") else f"{base}/v1"
    return f"{root}/{path.lstrip('/')}"


def served_models(base_url: str | None = None, *, timeout: float = 3.0) -> list[str] | None:
    """Return the model ids the server lists on ``GET /v1/models``.

    Parameters
    ----------
    base_url : str or None
        Server address; defaults to :func:`config.base_url`.
    timeout : float
        Seconds before giving up; short, because this is a reachability check.

    Returns
    -------
    list of str or None
        The ids, possibly empty. ``None`` when the server does not answer or
        does not answer in the OpenAI format, which is the one case a caller
        should report as "cannot reach".
    """
    import requests

    url = v1_url(base_url, "models")
    headers = {"Authorization": f"Bearer {key}"} if (key := _config.api_key()) else {}
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError) as exc:
        logger.debug(f"No OpenAI-compatible server answered:\n\t{url}\n\t{exc}")
        return None
    entries = data.get("data") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        logger.debug(f"Not an OpenAI model list:\n\t{url}\n\t{data!r}")
        return None
    return [str(e["id"]) for e in entries if isinstance(e, dict) and e.get("id")]


def pick_model(wanted: str, served: list[str] | None) -> str:
    """Return the id to send, given the tag asked for and what the server lists.

    The tag asked for wins whenever the server lists it, or lists nothing we
    can read. A server that holds exactly one model (``llama-server -m``, a
    single vLLM model) gets that model, whatever the tag: the user chose it by
    starting the server, and refusing to use it over a name would only make
    every tool demand a variable to repeat the choice.

    Examples
    --------
    >>> pick_model("qwen3-vl:8b", ["qwen3-vl:8b", "qwen3:8b"])
    'qwen3-vl:8b'
    >>> pick_model("qwen3-vl:8b", ["mistral-5-nano"])
    'mistral-5-nano'
    >>> pick_model("qwen3-vl:8b", None)
    'qwen3-vl:8b'
    """
    if not served or wanted in served:
        return wanted
    if len(served) == 1:
        logger.info(f"Server holds one model, using it:\n\t{served[0]} (asked for {wanted})")
        return served[0]
    return wanted


def engine(
    *,
    text: str | None = None,
    vision: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Return the ``engine=`` descriptor that sends a call to the configured server.

    Parameters
    ----------
    text, vision : str or None
        Model tags for text and image prompts; default to
        :func:`config.text_model` and :func:`config.vision_model`.
    base_url : str or None
        Server address; defaults to :func:`config.base_url`.

    Returns
    -------
    dict
        ``{"backend": "openai", "base_url": ..., "llm": {...}, "vlm": {...}}``,
        ready for :func:`llm.chat`.

    Examples
    --------
    >>> e = engine(text="a", vision="b", base_url="http://h:8080")
    >>> (e["backend"], e["base_url"], e["llm"]["model"], e["vlm"]["model"])
    ('openai', 'http://h:8080', 'a', 'b')
    """
    return {
        "backend": "openai",
        "base_url": (base_url or _config.base_url()).rstrip("/"),
        "llm": {"model": text or _config.text_model()},
        "vlm": {"model": vision or _config.vision_model()},
    }


def describe(base_url: str | None = None) -> str:
    """Name the server for an error message, with the variable that moves it.

    Examples
    --------
    >>> describe("http://localhost:8080")
    'the OpenAI-compatible server at http://localhost:8080 (set BEST_LLM_BASE_URL to use another)'
    """
    return (
        f"the OpenAI-compatible server at {(base_url or _config.base_url()).rstrip('/')} "
        f"(set BEST_LLM_BASE_URL to use another)"
    )
