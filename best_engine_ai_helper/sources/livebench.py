"""
sources.livebench — contamination-limited benchmark scores from LiveBench.

LiveBench (https://livebench.ai) re-writes its questions every release, so a
model cannot have trained on the test, and it grades answers against ground
truth rather than by a judge. It also rates open-weight models of a size this
machine can run (``gemma-4-31b``, ``qwen3.8-27b``), which Arena's top-twenty
boards never reach. This adapter contributes two axes:

* ``livebench``: the release's global average, weighted the way LiveBench
  weights it (``_overall_weights`` in its ``categories.json``);
* ``livebench_code``: the release's ``Coding`` category.

Both are already on a 0-100 scale, so nothing is converted.

**Where the numbers come from.** The site publishes each release as two static
files, ``data/<release>/table.csv`` and ``data/<release>/categories.json``,
that its own front end fetches. The list of releases lives only in the
front-end bundle, so the newest release id is read from there. No API key, no
account, no third party between the site and the user.

**One release, never a blend.** Each release asks new questions, so a score
from one release and a score from another measure different things. Only the
newest release is merged; a model the newest release dropped stays unscored on
this axis rather than carrying last summer's number next to this autumn's.

**Staleness.** As for Arena, a release older than :data:`MAX_RELEASE_AGE_DAYS`
is refused with the reason, never merged quietly.

**The mirror.** :func:`fetch_scores` first downloads a monthly copy published at
:data:`MIRROR_URL` (``scripts/publish_data.py`` builds it), so a fleet of
installs costs livebench.ai one fetch a month rather than four per install.
The site is read directly when the mirror is missing, unreadable or older than
the horizon. LiveBench publishes its results under CC BY 4.0, which permits
the copy; the mirror carries the credit and the link the licence asks for.

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import os_helper as osh
import requests

from .arena import match_model

logger = logging.getLogger(__name__)

#: Oldest release still worth merging, the same horizon as Arena's.
MAX_RELEASE_AGE_DAYS = 120

SITE_URL = "https://livebench.ai/"
TABLE_URL = "https://livebench.ai/data/{release}/table.csv"
CATEGORIES_URL = "https://livebench.ai/data/{release}/categories.json"

#: Monthly copy of the newest release, published on deraison.ai.
MIRROR_URL = "https://deraison.ai/best-engine-ai-helper/data/livebench.json"

#: What CC BY 4.0 asks of whoever republishes the results.
ATTRIBUTION = {
    "source": "LiveBench",
    "url": "https://livebench.ai",
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
}

_USER_AGENT = "Mozilla/5.0 (compatible; best-engine-ai-helper/0.3)"

#: The front-end bundle the home page loads, e.g. ``./static/js/main.2fb667bf.js``.
_BUNDLE_RE = re.compile(r'src="\.?/?(static/js/main\.[0-9a-f]+\.js)"')

#: The release list in that bundle: an array of 8-digit dates,
#: ``["20261014","20261025","20261106"]``.
_RELEASE_LIST_RE = re.compile(r'\[((?:"20\d{6}",)*"20\d{6}")\]')

#: Category in ``categories.json`` -> the axis this catalogue stores.
_CATEGORY_AXES = {"Coding": "livebench_code"}

#: The axis holding the weighted global average.
OVERALL_AXIS = "livebench"


def release_age_days(release: str, today: _dt.date | None = None) -> int | None:
    """
    Age in days of a release id, or None if it does not parse.

    Examples
    --------
    >>> release_age_days("20261106", today=_dt.date(2026, 12, 3))
    27
    >>> release_age_days("nonsense") is None
    True
    """
    try:
        when = _dt.datetime.strptime(release, "%Y%m%d").date()
    except ValueError:
        return None
    return ((today or _dt.date.today()) - when).days


def newest_release(bundle: str) -> str | None:
    """
    Return the newest release id the front-end bundle lists, or None.

    Examples
    --------
    >>> newest_release('Yt=["20261014","20261025","20261106"],Jt=1')
    '20261106'
    >>> newest_release("no list here") is None
    True
    """
    found = [d for group in _RELEASE_LIST_RE.findall(bundle) for d in re.findall(r"\d{8}", group)]
    return max(found) if found else None


def parse_table(table_csv: str, categories: dict[str, Any]) -> dict[str, dict[str, float]]:
    """
    Turn one release's table and category map into ``{axis: {model: score}}``.

    A category score is the mean of its columns; the global average weighs each
    category by ``_overall_weights`` (1 when unlisted), as the site does. A model
    missing a column is scored on the columns it has; a model with none is left
    out rather than given a zero.

    Examples
    --------
    >>> cats = {"Coding": ["coding"], "Reasoning": ["reasoning"],
    ...         "_overall_weights": {"Coding": 3.0}}
    >>> axes = parse_table("model,coding,reasoning\\nm,80,40\\n", cats)
    >>> axes["livebench_code"]["m"], axes["livebench"]["m"]
    (80.0, 70.0)
    """
    weights = categories.get("_overall_weights") or {}
    groups = {k: v for k, v in categories.items() if not k.startswith("_") and isinstance(v, list)}

    axes: dict[str, dict[str, float]] = {OVERALL_AXIS: {}}
    for axis in _CATEGORY_AXES.values():
        axes[axis] = {}

    for row in csv.DictReader(io.StringIO(table_csv)):
        model = (row.get("model") or "").strip()
        if not model:
            continue
        per_category: dict[str, float] = {}
        for name, columns in groups.items():
            values = []
            for column in columns:
                try:
                    values.append(float(row.get(column) or ""))
                except ValueError:
                    continue
            if values:
                per_category[name] = sum(values) / len(values)
        if not per_category:
            continue
        total = sum(float(weights.get(n, 1.0)) for n in per_category)
        overall = sum(s * float(weights.get(n, 1.0)) for n, s in per_category.items()) / total
        axes[OVERALL_AXIS][model] = round(overall, 1)
        for name, axis in _CATEGORY_AXES.items():
            if name in per_category:
                axes[axis][model] = round(per_category[name], 1)
    return {axis: rows for axis, rows in axes.items() if rows}


def _get(url: str, session: requests.Session, timeout: float) -> requests.Response:
    response = session.get(url, timeout=timeout, headers={"User-Agent": _USER_AGENT})
    response.raise_for_status()
    return response


def fetch_livebench_scores(
    session: requests.Session | None = None,
    timeout: float = 30.0,
    max_age_days: int = MAX_RELEASE_AGE_DAYS,
    today: _dt.date | None = None,
    release: str | None = None,
) -> dict[str, Any]:
    """
    Fetch the newest LiveBench release, or say why it was not used.

    Four requests on one session: the home page, its bundle, the table, the
    category map. Never raises on a network or parse failure; the note says
    what happened.

    Parameters
    ----------
    session : requests.Session or None
        Optional shared session.
    timeout : float
        Per-request timeout in seconds.
    max_age_days : int
        Refuse a release older than this. 0 disables the check.
    today : datetime.date or None
        Injectable for tests.
    release : str or None
        A release id (``20261106``) to read instead of discovering the newest;
        skips the two discovery requests.

    Returns
    -------
    dict
        ``{"source": "livebench", "release": str | None, "age_days": int | None,
        "scores": {axis: {model: 0-100}}, "stale": bool, "note": str}``.
        ``scores`` is empty whenever nothing usable was found.
    """
    sess = session or requests.Session()

    def refused(note: str, rel: str | None = None, age: int | None = None) -> dict[str, Any]:
        return {
            "source": "livebench",
            "release": rel,
            "age_days": age,
            "scores": {},
            "stale": True,
            "note": note,
        }

    try:
        if release is None:
            home = _get(SITE_URL, sess, timeout).text
            bundle_path = _BUNDLE_RE.search(home)
            if bundle_path is None:
                return refused("LiveBench: the home page no longer names its bundle.")
            release = newest_release(_get(SITE_URL + bundle_path.group(1), sess, timeout).text)
            if release is None:
                return refused("LiveBench: no release list found in the site's bundle.")

        age = release_age_days(release, today)
        if max_age_days and age is not None and age > max_age_days:
            return refused(f"LiveBench: release {release} is {age} days old.", release, age)

        table = _get(TABLE_URL.format(release=release), sess, timeout).text
        categories = _get(CATEGORIES_URL.format(release=release), sess, timeout).json()
    except (requests.RequestException, ValueError) as exc:
        return refused(f"LiveBench: {type(exc).__name__}: {exc}", release)

    scores = parse_table(table, categories if isinstance(categories, dict) else {})
    if not scores:
        return refused(f"LiveBench: release {release} holds no readable score.", release, age)

    count = len(scores.get(OVERALL_AXIS, {}))
    return {
        "source": "livebench",
        "release": release,
        "age_days": age,
        "scores": scores,
        "stale": False,
        "note": f"{count} model(s) from LiveBench release {release}"
        + (f" ({age} days old)" if age is not None else ""),
    }


def to_published(result: dict[str, Any], generated_at: str | None = None) -> dict[str, Any]:
    """
    Shape a fresh :func:`fetch_livebench_scores` result for the mirror.

    Examples
    --------
    >>> doc = to_published({"release": "20261106", "scores": {"livebench": {"m": 60.0}}},
    ...                    generated_at="2026-12-03")
    >>> doc["release"], doc["attribution"]["licence"], doc["scores"]["livebench"]["m"]
    ('20261106', 'CC BY 4.0', 60.0)
    """
    return {
        "format": 1,
        "release": result.get("release"),
        "generated_at": generated_at or _dt.date.today().isoformat(),
        "attribution": dict(ATTRIBUTION),
        "scores": result.get("scores") or {},
    }


def from_published(
    doc: Any,
    max_age_days: int = MAX_RELEASE_AGE_DAYS,
    today: _dt.date | None = None,
) -> dict[str, Any] | None:
    """
    Read a mirror document back into a :func:`fetch_livebench_scores` result.

    None when the document is malformed, empty or past the horizon, so the
    caller falls back to the site.

    Examples
    --------
    >>> doc = {"format": 1, "release": "20261106", "scores": {"livebench": {"m": 60.0}}}
    >>> from_published(doc, today=_dt.date(2026, 12, 3))["note"]
    '1 model(s) from LiveBench release 20261106 (27 days old), via the deraison.ai mirror'
    >>> from_published(doc, today=_dt.date(2027, 12, 3)) is None
    True
    """
    if not isinstance(doc, dict) or doc.get("format") != 1:
        return None
    release = doc.get("release")
    scores = doc.get("scores")
    if not isinstance(release, str) or not isinstance(scores, dict) or not scores:
        return None
    age = release_age_days(release, today)
    if age is None or (max_age_days and age > max_age_days):
        return None
    count = len(scores.get(OVERALL_AXIS) or {})
    return {
        "source": "livebench-mirror",
        "release": release,
        "age_days": age,
        "scores": scores,
        "stale": False,
        "note": f"{count} model(s) from LiveBench release {release} ({age} days old), "
        "via the deraison.ai mirror",
    }


def fetch_mirror(
    timeout: float = 30.0,
    max_age_days: int = MAX_RELEASE_AGE_DAYS,
    today: _dt.date | None = None,
    url: str = MIRROR_URL,
) -> dict[str, Any] | None:
    """
    Download the mirror with ``osh.download_file`` and read it, or None.

    Never raises: a missing, unreadable or stale mirror returns None.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "livebench.json"
        try:
            osh.download_file(url, str(path), progress=False, check_url=False, retries=2)
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # the site is the fallback, never a crash
            logger.debug(f"LiveBench mirror unavailable:\n\t{url}\n\t{exc}")
            return None
    return from_published(doc, max_age_days, today)


def fetch_scores(
    timeout: float = 30.0,
    max_age_days: int = MAX_RELEASE_AGE_DAYS,
    today: _dt.date | None = None,
) -> dict[str, Any]:
    """
    The mirror first, then livebench.ai itself.

    Returns
    -------
    dict
        A :func:`fetch_livebench_scores` result; ``source`` says which answered.
    """
    mirrored = fetch_mirror(timeout, max_age_days, today)
    if mirrored is not None:
        return mirrored
    return fetch_livebench_scores(timeout=timeout, max_age_days=max_age_days, today=today)


def match_livebench(catalog_id: str, rows: dict[str, float]) -> str | None:
    """
    Find the LiveBench row for a catalog id, or None.

    :func:`sources.arena.match_model` first, with all its caution. Then one pass
    more, for ApXML's slugs, which drop the dot of a version number
    (``qwen35-27b`` for ``qwen3.5-27b``, ``glm-47`` for ``glm-4.7``): the
    board's names with their dots removed, again through ``match_model`` and
    so again refused when ambiguous.

    Examples
    --------
    >>> match_livebench("gemma-4-31b", {"gemma-4-31b": 60.0})
    'gemma-4-31b'
    >>> match_livebench("qwen38-27b", {"qwen3.8-27b": 70.0})
    'qwen3.8-27b'
    >>> match_livebench("qwen38-27b", {"qwen3.8-27b": 1.0, "qwen38-27b": 2.0})
    'qwen38-27b'
    >>> match_livebench("qwen3-8b", {"qwen3.8-27b": 70.0}) is None
    True
    >>> match_livebench("google/gemma-4-31b-it", {"gemma-4-31b": 60.0})
    'gemma-4-31b'
    """
    # A Hub repository id (`google/gemma-4-31b-it`): the board names the model
    # without its organisation, and without the instruction-tuned suffix.
    if "/" in catalog_id:
        name = catalog_id.rsplit("/", 1)[1].lower()
        for suffix in ("-it", "-instruct", "-chat"):
            if name.endswith(suffix):
                found = match_livebench(name[: -len(suffix)], rows)
                if found is not None:
                    return found
        return match_livebench(name, rows)

    found = match_model(catalog_id, rows)
    if found is not None:
        return found
    dotless: dict[str, str] = {}
    for name in rows:
        key = name.replace(".", "")
        if key in dotless:
            # Two board names collapse to one: refuse rather than pick.
            dotless[key] = ""
        else:
            dotless[key] = name
    usable = {k: rows[v] for k, v in dotless.items() if v}
    found = match_model(catalog_id, usable)
    return dotless[found] if found is not None else None


def merge_into(
    entries: list[dict[str, Any]],
    result: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Add LiveBench axes to catalog entries, and report what was matched.

    Entries are copied, not mutated. A matched entry records the release and the
    board name behind each axis (``livebench_release``, ``livebench_matched``),
    so every score can be traced back.

    Examples
    --------
    >>> result = {"release": "20261106",
    ...           "scores": {"livebench": {"gemma-4-31b": 61.2}}}
    >>> merged, report = merge_into([{"id": "gemma-4-31b"}, {"id": "x"}], result)
    >>> merged[0]["benchmarks"]["livebench"], merged[0]["livebench_release"]
    (61.2, '20261106')
    >>> report["matched"], report["unmatched"]
    (['gemma-4-31b'], ['x'])
    """
    scores = result.get("scores") or {}
    if not scores:
        return list(entries), {"matched": [], "unmatched": [], "note": result.get("note", "")}

    merged: list[dict[str, Any]] = []
    matched: list[str] = []
    unmatched: list[str] = []
    for entry in entries:
        copy = {**entry, "benchmarks": dict(entry.get("benchmarks") or {})}
        ident = str(copy.get("id") or "")
        cited: dict[str, str] = {}
        for axis, rows in scores.items():
            key = match_livebench(ident, rows)
            if key is not None:
                copy["benchmarks"][axis] = rows[key]
                cited[axis] = key
        if cited:
            copy["livebench_release"] = result.get("release")
            copy["livebench_matched"] = cited
            matched.append(ident)
        else:
            unmatched.append(ident)
        merged.append(copy)

    return merged, {"matched": matched, "unmatched": unmatched, "note": result.get("note", "")}
