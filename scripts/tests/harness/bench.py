#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch
"""Score spearka-chat on tasks with known answers, and time every turn.

All cases share one process and are separated by /clear, so only the warm-up
turn pays for loading the weights and for the cold prefill.
"""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from cases import CASES

ROOT = Path(__file__).resolve().parents[3]
# Same path for every run, outside any checkout, so that prompts are comparable.

WORK = "/tmp/spearka-bench"
WARMUP = "Réponds uniquement OK."
FLAGS = ["--auto", "--no-network", "--fresh", "--here", "--single-root", "--temp", "0",
         "--thinking", "off", "--max-tool-rounds", "12", "--max-commands", "12", "--trace"]


def normalize(text):
    """Ignore Markdown quoting and a final period, never extra words."""
    return re.sub(r"^[\s`*\"]+|[\s`*\".]+$", "", text)


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_text(errors="replace")
            for p in sorted(folder.rglob("*")) if p.is_file()}


def files_ok(case, before, after):
    """Only the files named by the case may differ, with the content it expects."""
    for name in before.keys() | after.keys():
        if name not in case.edits:
            if before.get(name) != after.get(name):
                return False
        elif case.edits[name] is None:
            if after.get(name) in (None, before.get(name)):
                return False
        elif after.get(name) != case.edits[name]:
            return False
    return True


def compiles(case, folder):
    """Run the hidden check outside the workspace, where the model cannot see it."""
    if not case.check:
        return True
    with tempfile.TemporaryDirectory() as tmp:
        source, binary = Path(tmp, "check.c"), Path(tmp, "check")
        source.write_text(case.check)
        build = subprocess.run(["cc", "-I", folder, "-o", binary, source,
                                *(folder / s for s in case.sources)], capture_output=True)
        return build.returncode == 0 and subprocess.run([binary], timeout=10).returncode == 0


def score(name, turns, before, after, folder):
    """Turn records of one case into a verdict and its cost."""
    case = CASES[name]
    records = [r for t in turns for r in t["records"]]
    raw = [r for r in records if r.get("kind") == "raw_turn"]
    tools = [r for r in records if r.get("kind") == "tool_result"]
    metrics = [r.get("metrics") or {} for r in raw]
    answer = next((r["text"] for r in reversed(raw) if r.get("text") and not r.get("calls")), "")
    completed = all(r.get("terminal_reason") == "completed"
                    for r in records if r.get("kind") == "turn_end")
    correct = not case.expected or normalize(answer) == case.expected
    intact = files_ok(case, before, after)
    built = compiles(case, folder)
    return dict(
        case=name, passed=completed and correct and intact and built,
        completed=completed, correct=correct, files_ok=intact, check_ok=built,
        expected=case.expected, answer=answer[:200],
        seconds=round(sum(t["seconds"] for t in turns), 2),
        model_calls=len(raw),

        # Classifiers and planners are recorded without a kind.

        auxiliary_calls=sum(1 for r in records if "stop_reason" in r and "kind" not in r),
        tools=[t["name"] for t in tools],
        failed_tools=sum(1 for t in tools if not t.get("ok") or t.get("refused")
                         or t.get("exit_code") not in (None, 0)),
        wasted_tools=len(tools) if case.toolless else 0,
        prefill_tokens=sum(m.get("prefill_tokens", 0) for m in metrics),
        cached_tokens=sum(m.get("cached_prompt_tokens", 0) for m in metrics),
        prefill_s=round(sum(m.get("prefill_ms", 0) for m in metrics) / 1000, 2),
        generated=sum(m.get("generated_tokens", 0) for m in metrics))


def summary(rows):
    return dict(passed=sum(r["passed"] for r in rows), cases=len(rows),
                failed=[r["case"] for r in rows if not r["passed"]],
                median_seconds=round(statistics.median(r["seconds"] for r in rows), 2),
                **{k: round(sum(r[k] for r in rows), 2) for k in
                   ("seconds", "model_calls", "auxiliary_calls", "failed_tools", "wasted_tools",
                    "prefill_tokens", "cached_tokens", "prefill_s", "generated")})


def environment(args, out):
    """The operator's SNR settings, with a private state for everything else."""
    conf = Path(os.environ.get("SPEARKA_CONFIG_DIR", Path.home() / ".config/spearka"), "local.conf")
    dump = subprocess.run(["bash", "-c", 'set -a; [ ! -r "$1" ] || . "$1" >/dev/null 2>&1; env -0',
                           "-", str(conf)], capture_output=True, text=True, check=True).stdout
    env = dict(item.split("=", 1) for item in dump.split("\0") if "=" in item)
    env = {k: v for k, v in env.items()
           if not k.startswith(("SPEARKA_", "SPEAR_")) or k.startswith("SPEARKA_SNR_")}
    client = args.client or env.get("SPEARKA_SNR_CUDA_CLIENT")
    if client:
        env["SPEARKA_SNR_CLIENT"] = str(client)
    chat = args.chat.resolve()
    env.update(SPEARKA_ROOT=str(ROOT), SPEARKA_BIN_DIR=str(chat.parent),
               SPEARKA_STATE_DIR=str(out / "state"), SPEARKA_CONFIG_DIR=str(out / "config"),
               SPEARKA_DB_PATH=str(out / "db"), SPEARKA_TRAINING_CAPTURE="0",
               SPEARKA_TRAINING_DATA_ORIGIN="BENCHMARK", SPEARKA_SNR_SAMPLING="greedy")
    return env


class Chat:
    """spearka-chat on pipes, able to write only below its output directory."""

    def __init__(self, args, out, work):
        for name in ("state", "config", "db"):
            (out / name).mkdir()
        self.turns_file = out / "turns.jsonl"
        self.limit = args.turn_timeout
        self.seen = 0

        # The model can read the host: hide the answers and the previous runs.

        hidden = [Path(__file__).resolve().parent,
                  *(p.parent for p in out.parent.glob("*/turns.jsonl") if p.parent != out)]
        sandbox = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev",
                   "--proc", "/proc", "--tmpfs", "/tmp", "--bind", str(out), str(out),
                   "--bind", str(work), WORK, *(a for p in hidden for a in ("--tmpfs", str(p))),
                   "--die-with-parent", "--chdir", WORK]
        self.console = (out / "console.txt").open("w")
        self.process = subprocess.Popen(
            [*sandbox, str(args.chat.resolve()), *FLAGS, "--record", str(self.turns_file),
             "--trace-file", str(out / "trace.jsonl")],
            env=environment(args, out), text=True, stdin=subprocess.PIPE,
            stdout=self.console, stderr=subprocess.STDOUT, start_new_session=True)

    def records(self):
        if not self.turns_file.exists():
            return []
        text = self.turns_file.read_text()
        return [json.loads(line) for line in text[:text.rfind("\n") + 1].splitlines() if line]

    def ask(self, prompt, clear=False):
        start = time.monotonic()
        self.process.stdin.write(("/clear\n" if clear else "") + prompt + "\n")
        self.process.stdin.flush()
        while True:
            fresh = self.records()[self.seen:]
            ends = [i for i, r in enumerate(fresh) if r.get("kind") == "turn_end"]
            if ends:
                self.seen += ends[0] + 1
                return dict(seconds=time.monotonic() - start, records=fresh[:ends[0] + 1])
            if self.process.poll() is not None:
                raise RuntimeError(f"spearka-chat stopped with status {self.process.returncode}")
            if time.monotonic() - start > self.limit:
                raise RuntimeError(f"no answer after {self.limit} s")
            time.sleep(0.05)

    def close(self):
        try:
            self.process.stdin.write("exit\n")
            self.process.stdin.close()
            self.process.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        self.console.close()


def run(args):
    out = args.output.resolve()
    work = out / "work"
    work.mkdir(parents=True)
    for name in args.case:
        (work / name).mkdir()
        for filename, content in CASES[name].files.items():
            path = work / name / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)

    # A repository, as in real use: its state is part of every prompt.

    git = ["git", "-C", str(work), "-c", "user.name=bench", "-c", "user.email=bench@localhost",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for command in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "Fixtures"]):
        subprocess.run([*git, *command], check=True)

    rows, error, cold = [], None, None
    chat = Chat(args, out, work)
    try:
        cold = round(chat.ask(WARMUP)["seconds"], 2)
        print(f"warm-up {cold} s", flush=True)
        for name in args.case:
            before = snapshot(work / name)
            turns = [chat.ask(p, clear=not i) for i, p in enumerate(CASES[name].prompts)]
            row = score(name, turns, before, snapshot(work / name), work / name)
            rows.append(row)
            print(f"{'ok  ' if row['passed'] else 'FAIL'} {name:10} {row['seconds']:7.2f} s  "
                  f"prefill {row['prefill_tokens']:6} (cached {row['cached_tokens']})  "
                  f"tools {len(row['tools'])}  {row['answer'][:60]!r}", flush=True)
    except RuntimeError as exc:
        error = str(exc)
        print("error:", error, file=sys.stderr)
    finally:
        chat.close()

    report = dict(error=error, cold_seconds=cold, summary=summary(rows) if rows else {}, cases=rows)
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 2 if error else 0


def compare(args):
    """A case lost is a regression, whatever the time gained."""
    a, b = (json.loads((p / "report.json").read_text()) for p in (args.before, args.output))
    if a["error"] or b["error"]:
        sys.exit("an incomplete run cannot be compared")
    old, new = ({r["case"]: r for r in report["cases"]} for report in (a, b))
    if old.keys() != new.keys():
        sys.exit("the runs do not hold the same cases")
    for name in old:
        x, y = old[name], new[name]
        print(f"{name:10} {'ok' if x['passed'] else 'FAIL':4} -> {'ok' if y['passed'] else 'FAIL':4} "
              f"{x['seconds']:7.2f} -> {y['seconds']:7.2f} s  "
              f"prefill {x['prefill_tokens']} -> {y['prefill_tokens']}")
    print(f"cold {a['cold_seconds']} -> {b['cold_seconds']} s, "
          f"cases {a['summary']['seconds']} -> {b['summary']['seconds']} s")
    lost = [n for n in old if old[n]["passed"] and not new[n]["passed"]]
    print("regressions:", ", ".join(lost) or "none")
    return 1 if lost else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "compare"))
    parser.add_argument("output", type=Path, help="new directory for run, existing one for compare")
    parser.add_argument("--before", type=Path, help="reference run, for compare")
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--chat", type=Path, default=ROOT / "bin/spearka-chat")
    parser.add_argument("--client", type=Path, help="snr-generate-client to use")
    parser.add_argument("--turn-timeout", type=float, default=240)
    args = parser.parse_args()
    os.umask(0o077)
    args.case = list(dict.fromkeys(args.case or CASES))
    if args.action == "run":
        return run(args)
    if not args.before:
        parser.error("compare requires --before")
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
