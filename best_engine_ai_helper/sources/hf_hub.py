"""
sources.hf_hub — open-weight model facts from the Hugging Face Hub.

The facts the catalog sizes and routes on, read where their authors publish
them: the parameter count the Hub computes from the safetensors headers, and
the depth, context length, expert count and stored dtype the repository's own
``config.json`` declares. The licence comes from the model card.

**Which models.** The Hub has no "directory of models worth running", so the
list is the most-downloaded text-generation and image-text-to-text
repositories of each organisation in :data:`ORGANISATIONS`. Downloads over the
last thirty days follow what people actually run, which a release date does
not.

**What it never invents.** No benchmark (the Hub publishes none it measured),
no ``ollama pull`` tag (a Hub repository is not one), and no memory figure
other than the same parameters-to-gigabytes constant the Ollama-library source
uses. A gated repository whose ``config.json`` needs a token keeps the facts
the public API gives and leaves the rest empty.

**Pacing.** One session, one connection, a jittered pause between two requests
(:data:`_PAUSE_S`). A full refresh is a few hundred requests spread over
several minutes, which is why :func:`fetch_mirror` reads a monthly copy first.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import os_helper as osh
import requests

from .ollama_library import _GB_PER_BILLION_PARAMS, REFRESH_QUANT

logger = logging.getLogger(__name__)

HUB = "https://huggingface.co"

#: Monthly copy of :func:`fetch_open_weight_models`, published on deraison.ai.
MIRROR_URL = "https://deraison.ai/best-engine-ai-helper/data/hf-models.json"

#: Organisations whose open-weight releases the catalog follows.
ORGANISATIONS = (
    "Qwen",
    "google",
    "meta-llama",
    "mistralai",
    "deepseek-ai",
    "moonshotai",
    "zai-org",
    "XiaomiMiMo",
    "nvidia",
    "openai",
    "microsoft",
    "ibm-granite",
)

#: Hub pipeline tag -> catalog kind.
_PIPELINES = {"text-generation": "llm", "image-text-to-text": "vlm"}

#: Jittered pause between two requests on the session, in seconds.
_PAUSE_S = (0.3, 1.5)

#: A mirror older than this is ignored and the Hub is read instead.
MAX_MIRROR_AGE_DAYS = 62

_USER_AGENT = "best-engine-ai-helper (+https://github.com/warith-harchaoui/best-engine-ai-helper)"

#: Keys under which configs name the expert count, by model family.
_EXPERT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")


def _pause() -> None:
    time.sleep(random.uniform(*_PAUSE_S))


def _get_json(session: requests.Session, url: str, timeout: float) -> Any:
    _pause()
    response = session.get(url, timeout=timeout, headers={"User-Agent": _USER_AGENT})
    response.raise_for_status()
    return response.json()


def list_repositories(
    session: requests.Session, org: str, pipeline: str, limit: int, timeout: float
) -> list[str]:
    """The ``limit`` most-downloaded repositories of ``org`` for ``pipeline``."""
    url = (
        f"{HUB}/api/models?author={org}&pipeline_tag={pipeline}"
        f"&sort=downloads&direction=-1&limit={limit}"
    )
    rows = _get_json(session, url, timeout)
    return [str(r["id"]) for r in rows if isinstance(r, dict) and r.get("id")]


def parse_facts(repo: str, info: dict[str, Any], config: dict[str, Any] | None) -> dict[str, Any]:
    """
    Turn a Hub model-info payload and a ``config.json`` into a spec.

    A vision model nests its language model's settings under ``text_config``;
    those are the ones read, the vision tower being a small fraction of depth.

    Examples
    --------
    >>> info = {"pipeline_tag": "text-generation", "cardData": {"license": "apache-2.0"},
    ...         "safetensors": {"total": 30532122624}}
    >>> config = {"num_hidden_layers": 48, "max_position_embeddings": 40960,
    ...           "num_experts": 128, "torch_dtype": "bfloat16"}
    >>> spec = parse_facts("Qwen/Qwen3-30B-A3B", info, config)
    >>> spec["size_b"], spec["layers"], spec["moe"], spec["context_length"], spec["kind"]
    (30.5, 48, True, 40960, 'llm')
    """
    cfg: dict[str, Any] = config or {}
    nested = cfg.get("text_config")
    text: dict[str, Any] = nested if isinstance(nested, dict) else cfg
    total = (info.get("safetensors") or {}).get("total")
    experts = next((text.get(k) for k in _EXPERT_KEYS if text.get(k)), None)
    dtype = str(text.get("torch_dtype") or cfg.get("torch_dtype") or "").lower()
    return {
        "repo": repo,
        "kind": _PIPELINES.get(str(info.get("pipeline_tag")), "llm"),
        "size_b": round(total / 1e9, 1) if isinstance(total, (int, float)) and total else None,
        "layers": text.get("num_hidden_layers"),
        "context_length": text.get("max_position_embeddings"),
        "moe": bool(experts and experts > 1),
        "dtype": {"bfloat16": "bf16", "float16": "fp16"}.get(dtype, dtype or None),
        "license": (info.get("cardData") or {}).get("license"),
        "gated": bool(info.get("gated")),
    }


def to_entry(spec: dict[str, Any], fetched_at: str) -> dict[str, Any] | None:
    """
    Map a Hub spec onto a catalog entry, or None when it carries no size.

    Examples
    --------
    >>> spec = {"repo": "Qwen/Qwen3-8B", "kind": "llm", "size_b": 8.2, "layers": 36,
    ...         "context_length": 40960, "moe": False, "dtype": "bf16",
    ...         "license": "apache-2.0", "gated": False}
    >>> e = to_entry(spec, "2026-12-03")
    >>> e["id"], e["disk_gb"], e["backends"], e["source"]
    ('Qwen/Qwen3-8B', 5.3, ['vllm', 'lightweight'], 'hf-hub')
    """
    size_b = spec.get("size_b")
    if not size_b:
        return None
    from ..catalog import estimate_ram

    disk_gb = round(float(size_b) * _GB_PER_BILLION_PARAMS.get(spec["kind"], 0.669), 1)
    entry: dict[str, Any] = {
        "id": spec["repo"],
        "kind": spec["kind"],
        "size_b": size_b,
        "quant": REFRESH_QUANT,
        "disk_gb": disk_gb,
        "ram_gb": estimate_ram(disk_gb, REFRESH_QUANT),
        "benchmarks": {"general": None, "vision": None, "ocr": None, "code": None, "math": None},
        # A Hub repository is servable by what loads from the Hub, and by
        # nothing that needs an `ollama pull` tag.
        "backends": ["vllm", "lightweight"],
        "vllm_id": spec["repo"],
        "context_length": spec.get("context_length"),
        "license": spec.get("license"),
        "url": f"{HUB}/{spec['repo']}",
        "source": "hf-hub",
        "fetched_at": fetched_at,
    }
    for key in ("layers", "dtype"):
        if spec.get(key):
            entry[key] = spec[key]
    if spec.get("moe"):
        entry["moe"] = True
    return entry


def fetch_open_weight_models(
    session: requests.Session | None = None,
    timeout: float = 30.0,
    per_org: int = 8,
    organisations: tuple[str, ...] = ORGANISATIONS,
) -> list[dict[str, Any]]:
    """
    Catalog entries for the most-downloaded repositories of each organisation.

    Best effort per request: a refused listing skips that organisation, a
    refused ``config.json`` (gated) keeps the facts the API gave.
    """
    sess = session or requests.Session()
    stamp = _dt.date.today().isoformat()
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for org in organisations:
        for pipeline in _PIPELINES:
            try:
                repos = list_repositories(sess, org, pipeline, per_org, timeout)
            except (requests.RequestException, ValueError) as exc:
                logger.warning(f"Hub listing refused, skipping:\n\t{org} {pipeline}\n\t{exc}")
                continue
            for repo in repos:
                if repo in seen:
                    continue
                seen.add(repo)
                try:
                    info = _get_json(
                        sess,
                        f"{HUB}/api/models/{repo}?expand[]=safetensors&expand[]=cardData"
                        "&expand[]=pipeline_tag&expand[]=gated",
                        timeout,
                    )
                except (requests.RequestException, ValueError) as exc:
                    logger.warning(f"Hub model info refused, skipping:\n\t{repo}\n\t{exc}")
                    continue
                try:
                    config = _get_json(sess, f"{HUB}/{repo}/resolve/main/config.json", timeout)
                except (requests.RequestException, ValueError):
                    config = None  # gated, or no config: keep what the API gave
                entry = to_entry(parse_facts(repo, info, config), stamp)
                if entry is not None:
                    entries.append(entry)
    return entries


def to_published(entries: list[dict[str, Any]], generated_at: str | None = None) -> dict[str, Any]:
    """Shape a refresh for the mirror."""
    return {
        "format": 1,
        "generated_at": generated_at or _dt.date.today().isoformat(),
        "source": f"{HUB} (model info API and each repository's config.json)",
        "models": entries,
    }


def from_published(
    doc: Any, max_age_days: int = MAX_MIRROR_AGE_DAYS, today: _dt.date | None = None
) -> list[dict[str, Any]] | None:
    """
    Read a mirror document back, or None when malformed or too old.

    Examples
    --------
    >>> doc = {"format": 1, "generated_at": "2026-12-01", "models": [{"id": "a/b"}]}
    >>> from_published(doc, today=_dt.date(2026, 12, 3))
    [{'id': 'a/b'}]
    >>> from_published(doc, today=_dt.date(2027, 6, 1)) is None
    True
    """
    if not isinstance(doc, dict) or doc.get("format") != 1:
        return None
    models = doc.get("models")
    if not isinstance(models, list) or not models:
        return None
    try:
        when = _dt.date.fromisoformat(str(doc.get("generated_at")))
    except ValueError:
        return None
    if ((today or _dt.date.today()) - when).days > max_age_days:
        return None
    return [m for m in models if isinstance(m, dict) and m.get("id")]


def fetch_mirror(
    url: str = MIRROR_URL, today: _dt.date | None = None
) -> list[dict[str, Any]] | None:
    """Download the mirror with ``osh.download_file`` and read it, or None."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hf-models.json"
        try:
            osh.download_file(url, str(path), progress=False, check_url=False, retries=2)
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # the Hub itself is the fallback
            logger.debug(f"Hub mirror unavailable:\n\t{url}\n\t{exc}")
            return None
    return from_published(doc, today=today)
