# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""One generator behind a fixed interface: the local ``claude`` CLI, headless and confined.

The generator works in a directory that holds the task package and nothing else. It runs in the
CLI's restricted mode with file tools only, confined to that directory: no shell, no network
tools, no MCP servers, no user or project settings, and no permission is bypassed (what would
prompt is denied). It cannot run its kernel. What it learns between attempts is
``evaluate.feedback``: the failed stage and the kind of failure.

The budget is fixed before the first request. Requests, turns, tokens and wall time are
recorded in ``generation.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from rl_engine.validation.kernel_agent import package
from rl_engine.validation.kernel_agent.audit import PACKAGE_FILES

MAX_CANDIDATES = 3
TOOLS = "Read,Write,Edit,Glob,Grep"
PROMPT = """\
Read SPEC.md in this directory, then write the kernel it asks for into the directory \
`candidate/`: `candidate/kernel.py`, `candidate/candidate.json` and `candidate/tests.json` \
(and, if you like, `candidate/NOTES.md`). definition_*.json, workload_*.jsonl, \
trajectory_context.json and reference.py describe the same problem; mismatch.json, if there is \
one, says where the kernel in use went wrong. You have file tools only and cannot run code, so \
check the shapes, dtypes, masks and reduction order by reading your code again before you \
finish. Correct bits come first, then speed on a B200."""
RETRY = """

The previous attempt is in `candidate/`. The evaluator's answer was:

{feedback}

Fix the kernel in place."""


def prepare(workspace: Path, mismatch: dict[str, Any] | None = None) -> None:
    package.write_generator_package(workspace, mismatch)
    (workspace / "candidate").mkdir()


def command(cli: str, model: str, prompt: str) -> list[str]:
    return [
        cli, "--print", "--restricted", "--safe-mode", "--strict-mcp-config",
        "--no-session-persistence", "--tools", TOOLS, "--allowedTools", TOOLS,
        "--permission-mode", "dontAsk", "--model", model, "--output-format", "stream-json",
        "--verbose", prompt,
    ]  # fmt: skip


def tool_calls(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every tool the generator asked for, with the path or pattern it named."""

    calls = []
    for event in events:
        if event.get("type") != "assistant":
            continue
        for block in event["message"]["content"]:
            if block.get("type") == "tool_use":
                named = {
                    k: v for k, v in block["input"].items() if k in ("file_path", "path", "pattern")
                }
                calls.append({"tool": block["name"], **named})
    return calls


def generate(
    workspace: Path, *, cli: str, model: str, timeout: int, feedback: str | None = None
) -> dict[str, Any]:
    """One request. Returns its accounting; the candidate is ``workspace / "candidate"``."""

    ledger_path = workspace.parent / "generation.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {"requests": []}
    if len(ledger["requests"]) >= MAX_CANDIDATES:
        raise RuntimeError(f"budget spent: {MAX_CANDIDATES} candidates")
    prompt = PROMPT + (RETRY.format(feedback=feedback) if feedback else "")
    started = time.perf_counter()
    entry: dict[str, Any] = {"model": model, "feedback": feedback}
    try:
        done = subprocess.run(
            command(cli, model, prompt),
            cwd=workspace, capture_output=True, text=True, timeout=timeout,
            stdin=subprocess.DEVNULL,
        )  # fmt: skip
        entry["exit_code"] = done.returncode
        try:
            events = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
            answer = next(e for e in reversed(events) if e.get("type") == "result")
        except (ValueError, StopIteration):
            entry["error"] = (done.stdout + done.stderr)[-2000:]
        else:
            entry["tool_calls"] = tool_calls(events)
            for key in ("is_error", "num_turns", "usage", "total_cost_usd", "permission_denials"):
                entry[key] = answer.get(key)
            entry["answer"] = str(answer.get("result"))[-4000:]
    except subprocess.TimeoutExpired:
        entry["error"] = f"timed out after {timeout} s"
    entry["wall_seconds"] = round(time.perf_counter() - started, 1)
    produced = workspace / "candidate"
    entry["files"] = sorted(str(p.relative_to(produced)) for p in produced.rglob("*"))
    ledger["requests"].append(entry)
    ledger_path.write_text(json.dumps(ledger, indent=1) + "\n")
    attempt = workspace.parent / f"candidate-{len(ledger['requests'])}"
    attempt.mkdir()
    for name in PACKAGE_FILES & set(entry["files"]):
        shutil.copy(produced / name, attempt / name)
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run directory outside any checkout")
    parser.add_argument("--cli", required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--report", type=Path, help="report.json of the previous attempt")
    parser.add_argument("--mismatch", type=Path, help="located mismatch that opened the task")
    args = parser.parse_args()
    workspace = args.run.resolve() / "workspace"
    if not workspace.exists():
        prepare(workspace, json.loads(args.mismatch.read_text()) if args.mismatch else None)
    feedback = None
    if args.report is not None:
        from rl_engine.validation.kernel_agent.evaluate import feedback as summarise

        feedback = summarise(json.loads(args.report.read_text()))
    entry = generate(
        workspace, cli=args.cli, model=args.model, timeout=args.timeout, feedback=feedback
    )
    print(json.dumps({k: entry.get(k) for k in ("exit_code", "error", "wall_seconds", "files")}))
    return 0 if "kernel.py" in entry["files"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
