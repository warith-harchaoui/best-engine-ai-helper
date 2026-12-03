"""
Build the monthly data files the package downloads from deraison.ai.

Two files, both from sources that permit republication:

* ``livebench.json``: the newest LiveBench release (CC BY 4.0, credited in the
  file), read by ``sources.livebench.fetch_scores``;
* ``hf-models.json``: open-weight model facts from the Hugging Face Hub, read
  by ``catalog update --hub``.

Nothing from ApXML goes in: its terms forbid redistribution.

The files are written locally for https://deraison.ai/best-engine-ai-helper/data/;
this script never uploads. A source that fails leaves its previous file in
place, and the exit code is 1, so a monthly job never replaces a good file
with nothing.

Usage
-----
    python scripts/publish_data.py [--out DIR] [--only livebench|hub]

Author
------
Warith Harchaoui <warithmetics@deraison.ai>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from best_engine_ai_helper.sources import hf_hub, livebench

DEFAULT_OUT = Path.home() / ".best-engine-ai-helper" / "publication" / "data"


def _write(path: Path, doc: dict[str, Any]) -> None:
    """Write atomically: a reader never sees half a file."""
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def publish_livebench(out: Path) -> bool:
    result = livebench.fetch_livebench_scores()
    if result["stale"]:
        print(f"livebench.json not rebuilt: {result['note']}", file=sys.stderr)
        return False
    _write(out / "livebench.json", livebench.to_published(result))
    print(f"livebench.json: {result['note']}")
    return True


def publish_hub(out: Path) -> bool:
    entries = hf_hub.fetch_open_weight_models()
    if not entries:
        print("hf-models.json not rebuilt: the Hub returned no usable model.", file=sys.stderr)
        return False
    _write(out / "hf-models.json", hf_hub.to_published(entries))
    print(f"hf-models.json: {len(entries)} model(s)")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the deraison.ai data files.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory.")
    parser.add_argument("--only", choices=("livebench", "hub"), default=None)
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    ok = True
    if args.only in (None, "livebench"):
        ok = publish_livebench(args.out) and ok
    if args.only in (None, "hub"):
        ok = publish_hub(args.out) and ok
    print(f"\t{args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
