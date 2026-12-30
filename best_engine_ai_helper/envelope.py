"""
What the CLI prints for a program to read: one JSON envelope, one error line.

The contract lives in :mod:`os_helper.envelope`, shared by every command line
of the AI Helpers suite (lot 7, 2026-12-28). This package shipped its own copy
in 1.16.0; the name stays importable so that a script written against that
release keeps working, and the CLI imports os-helper's module directly.

Every JSON output is ``{"ok": true, "data": <result>, "error": null}``. A
failure while JSON was asked for prints ``{"ok": false, "data": null,
"error": {"type": ..., "message": ...}}`` on stdout. A failure that comes from
outside the code is one line on stderr and exit 1; Ctrl-C exits 130.

Author
------
Warith HARCHAOUI — https://linkedin.com/in/warith-harchaoui
"""

from __future__ import annotations

from os_helper.envelope import ANTICIPATED, INTERRUPTED, Group, emit, fail

__all__ = ["ANTICIPATED", "INTERRUPTED", "Group", "emit", "fail"]
