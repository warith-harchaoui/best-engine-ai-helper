"""
Every JSON the CLI prints is one envelope, stdout carries the result alone.

The AI Helpers suite settled the contract on 2026-12-28 (lot 7, see
:mod:`best_engine_ai_helper.envelope`). Each JSON output is ``{"ok", "data",
"error"}``; a failure while JSON was asked for is a failed envelope on stdout
plus one ``Error:`` line on stderr. Before 1.16.0, ``pull`` and ``validate``
wrote their progress on stdout, ``browser choose`` wrote its "no model" there
too, ``report`` and ``activity`` chose JSON with ``--format`` while the other
commands used ``--json``, and ``main()`` turned every exception into one line,
bugs included. Nothing here touches the network or a model daemon.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click
import pytest
from click.testing import CliRunner

import best_engine_ai_helper.cli as cli_module
from best_engine_ai_helper import detect, pull, throughput, validate_llm, validate_vlm
from best_engine_ai_helper.cli import cli, main

#: Every command with a JSON output, as the user types it.
JSON_COMMANDS = [
    "detect",
    "report",
    "providers",
    "activity",
    "browser plan",
    "lightweight status",
    "lightweight plan",
    "lightweight compare",
    "imagine plan",
]


def _returning(value: Any) -> Any:
    return lambda *_args, **_kwargs: value


def _raising(exc: BaseException) -> Any:
    def call(*_args: object, **_kwargs: object) -> None:
        raise exc

    return call


def _fake_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fixed machine, so ``detect`` answers without probing this one."""
    monkeypatch.setattr(detect, "available_memory", _returning({"ram_gb": 16.0}))
    monkeypatch.setattr(detect, "platform_name", _returning("linux"))
    monkeypatch.setattr(detect, "chip_vendor", _returning("intel"))
    monkeypatch.setattr(cli_module.osh, "hardware_info", _returning({"cpu": "x"}))


def _quiet_gates(monkeypatch: pytest.MonkeyPatch, *, vlm: bool, prose: bool) -> None:
    """Gates that answer at once, and a daemon that is never asked anything."""
    monkeypatch.setattr(pull, "ollama_pull", _returning(True))
    monkeypatch.setattr(pull, "ollama_rm", _returning(True))
    monkeypatch.setattr(pull, "context_length", _returning(32768))
    monkeypatch.setattr(throughput, "record_context_length", _returning(True))
    monkeypatch.setattr(validate_vlm, "validate", _returning(vlm))
    monkeypatch.setattr(validate_llm, "validate", _returning(prose))


# ---------------------------------------------------------------------------
# The envelope
# ---------------------------------------------------------------------------


def test_a_result_is_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_machine(monkeypatch)
    result = CliRunner().invoke(cli, ["detect"])
    assert result.exit_code == 0, result.output
    envelope = json.loads(result.stdout)
    assert envelope["ok"] is True and envelope["error"] is None
    assert envelope["data"]["platform"] == "linux"
    assert envelope["data"]["hardware"] == {"cpu": "x"}


def test_a_failure_is_a_failed_envelope_and_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_machine(monkeypatch)
    monkeypatch.setattr(detect, "available_memory", _raising(OSError("no /proc/meminfo")))
    result = CliRunner().invoke(cli, ["detect"])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "ok": False,
        "data": None,
        "error": {"type": "OSError", "message": "no /proc/meminfo"},
    }
    assert result.stderr.strip() == "Error: OSError: no /proc/meminfo"


def test_json_asked_for_by_flag_fails_as_an_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    from best_engine_ai_helper import cloud_catalog

    monkeypatch.setattr(cloud_catalog, "provider_status", _raising(RuntimeError("keyring locked")))
    result = CliRunner().invoke(cli, ["providers", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["error"] == {
        "type": "RuntimeError",
        "message": "keyring locked",
    }


def test_without_json_a_failure_leaves_stdout_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    from best_engine_ai_helper import cloud_catalog

    monkeypatch.setattr(cloud_catalog, "provider_status", _raising(RuntimeError("keyring locked")))
    result = CliRunner().invoke(cli, ["providers"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.strip() == "Error: RuntimeError: keyring locked"


def test_ctrl_c_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_machine(monkeypatch)
    monkeypatch.setattr(detect, "available_memory", _raising(KeyboardInterrupt()))
    result = CliRunner().invoke(cli, ["detect"])
    assert result.exit_code == 130
    assert json.loads(result.stdout)["error"]["type"] == "KeyboardInterrupt"
    assert "interrupted" in result.stderr


def test_a_bug_keeps_its_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception nobody anticipated is a bug: it must reach the reporter whole."""
    _fake_machine(monkeypatch)
    monkeypatch.setattr(detect, "available_memory", _raising(TypeError("a bug")))
    result = CliRunner().invoke(cli, ["detect"])
    assert isinstance(result.exception, TypeError)

    # The console entry point no longer folds it into one line either.
    monkeypatch.setattr(sys, "argv", ["best-engine-ai-helper", "detect"])
    with pytest.raises(TypeError, match="a bug"):
        main()


# ---------------------------------------------------------------------------
# One --json flag
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", JSON_COMMANDS)
def test_json_is_selected_by_one_flag_everywhere(path: str) -> None:
    command: click.Command = cli
    for word in path.split():
        assert isinstance(command, click.Group)
        command = command.commands[word]
    flags = {flag for param in command.params for flag in getattr(param, "opts", [])}
    assert "--json" in flags, path
    visible = {
        flag
        for param in command.params
        if not getattr(param, "hidden", False)
        for flag in getattr(param, "opts", [])
    }
    assert "--format" not in visible, path


def test_no_other_command_prints_json_unasked() -> None:
    """The set of JSON-by-default commands is the documented one, nothing more."""
    assert cli_module._Group.json_by_default == frozenset({"detect", "browser plan"})


@pytest.mark.parametrize("path", ["report", "activity"])
def test_the_retired_format_json_names_its_replacement(path: str) -> None:
    result = CliRunner().invoke(cli, [path, "--format", "json"])
    assert result.exit_code == 2
    assert "--format json became --json in 1.16.0." in result.stderr
    assert result.stdout == ""


def test_detect_accepts_json_for_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_machine(monkeypatch)
    plain = CliRunner().invoke(cli, ["detect"])
    flagged = CliRunner().invoke(cli, ["detect", "--json"])
    assert flagged.exit_code == 0
    assert json.loads(flagged.stdout) == json.loads(plain.stdout)


# ---------------------------------------------------------------------------
# stdout carries the result alone
# ---------------------------------------------------------------------------


def test_pull_writes_only_its_result_on_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _quiet_gates(monkeypatch, vlm=True, prose=True)
    monkeypatch.setattr(pull, "write_env", _returning(tmp_path / "env.sh"))
    result = CliRunner().invoke(cli, ["pull"])
    assert result.exit_code == 0, result.output
    env = tmp_path / "env.sh"
    assert result.stdout == f"Both gates passed. Config written to {env}\nSource it: source {env}\n"
    # The journal went somewhere: progress and notes are on stderr.
    assert "Pulling " in result.stderr
    assert "Running VLM gate on" in result.stderr
    assert "Context window for" in result.stderr


def test_pull_with_no_passing_candidate_fails_in_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    _quiet_gates(monkeypatch, vlm=False, prose=True)
    result = CliRunner().invoke(cli, ["pull"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert result.stderr.rstrip().endswith("Error: RuntimeError: No candidate passed both gates.")


def test_pull_without_ollama_fails_in_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    _quiet_gates(monkeypatch, vlm=True, prose=True)
    monkeypatch.setattr(pull, "ollama_pull", _raising(FileNotFoundError("ollama")))
    result = CliRunner().invoke(cli, ["pull"])
    assert result.exit_code == 1
    assert "Error: FileNotFoundError: ollama binary not found" in result.stderr
    assert "Traceback" not in result.output


@pytest.mark.parametrize(("vlm", "code"), [(True, 0), (False, 1)])
def test_validate_answers_like_grep(monkeypatch: pytest.MonkeyPatch, vlm: bool, code: int) -> None:
    _quiet_gates(monkeypatch, vlm=vlm, prose=True)
    monkeypatch.setenv("BEST_LLM_TEXT", "qwen3:8b")
    result = CliRunner().invoke(cli, ["validate"])
    assert result.exit_code == code
    verdict = "pass" if vlm else "FAIL"
    assert result.stdout == f"VLM gate: {verdict}\nProse gate: pass\n"
    assert "Validating qwen3:8b ..." in result.stderr


def test_validate_that_cannot_run_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BEST_LLM_TEXT", raising=False)
    monkeypatch.delenv("SPREZZATURE_LLM_TEXT", raising=False)
    result = CliRunner().invoke(cli, ["validate"])
    assert result.exit_code == 2
    assert result.stdout == ""
    assert "Error: RuntimeError: BEST_LLM_TEXT is not set" in result.stderr


def test_doctor_that_cannot_run_exits_2(monkeypatch: pytest.MonkeyPatch) -> None:
    from best_engine_ai_helper import engine

    monkeypatch.setattr(engine, "diagnose", _raising(OSError("permission denied")))
    result = CliRunner().invoke(cli, ["doctor"])
    assert result.exit_code == 2
    assert result.stderr.strip() == "Error: OSError: permission denied"


def test_browser_choose_says_no_on_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    from best_engine_ai_helper import browser

    monkeypatch.setattr(browser, "plan", _returning({"candidates": [], "excluded": []}))
    monkeypatch.setattr(browser, "choose", _returning({"candidate": None, "reason": "no WebGPU"}))
    result = CliRunner().invoke(cli, ["browser", "choose", "--no-webgpu"])
    assert result.exit_code == 1
    assert result.stdout == ""
    assert "no model: no WebGPU" in result.stderr

    monkeypatch.setattr(browser, "plan", _raising(OSError("cache unreadable")))
    failed = CliRunner().invoke(cli, ["browser", "choose"])
    assert failed.exit_code == 2
    assert failed.stderr.strip() == "Error: OSError: cache unreadable"


def test_browser_plan_out_keeps_the_file_bare(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The file is what a page reads; stdout is the envelope; the summary is journal."""
    from best_engine_ai_helper import browser

    plan = {"usage": "rag-answer", "candidates": [{"model": "m"}], "excluded": []}
    monkeypatch.setattr(browser, "plan", _returning(plan))
    out = tmp_path / "writer-plan.json"
    result = CliRunner().invoke(cli, ["browser", "plan", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text()) == plan
    assert json.loads(result.stdout) == {"ok": True, "data": plan, "error": None}
    assert f"1 candidates -> {out}" in result.stderr


def test_an_unknown_profile_is_one_line_without_quotes() -> None:
    result = CliRunner().invoke(cli, ["usages", "show", "not-a-real-profile"])
    assert result.exit_code == 1
    assert result.stderr.startswith("Error: ValueError: Unknown usage profile 'not-a-real-profile'")
