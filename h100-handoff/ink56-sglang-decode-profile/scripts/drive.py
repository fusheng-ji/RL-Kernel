#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Serve one mode (native or strict) under nsys and capture a steady decode window.

The server, its flags, the prompts and the request shape come from the base
binding probe (``scripts/inkling2_sglang_strict_check.py``). ``--concurrency``
requests with ``ignore_eos`` run at once, so after the prefills every forward is
a decode step of that batch.

CAPTURE=window (default): ``nsys launch`` starts the server with tracing armed,
``nsys start`` / ``nsys stop`` bracket the window. CAPTURE=full: collection starts
with the server process and the summariser cuts the window by wall-clock time.

exit codes: 0 ok, 93 server or workload failed, 95 nsys failed
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

DECODE_LINE = re.compile(
    r"Decode batch.*?#running-req: (\d+).*?gen throughput \(token/s\): ([0-9.]+)"
)


def fail(code: int, msg: str):
    print(f"ERROR {msg}", flush=True)
    sys.exit(code)


def decode_lines(path: str, start: int = 0, end: int | None = None) -> list:
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read(None if end is None else end - start).decode(errors="replace")
    return [(int(m.group(1)), float(m.group(2))) for m in DECODE_LINE.finditer(data)]


def nsys(a, *args, check=True) -> str:
    r = subprocess.run([a.nsys, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = r.stdout.decode(errors="replace")
    if check and r.returncode:
        print(out[-4000:])
        fail(95, f"nsys {args[0]} rc={r.returncode}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("native", "strict"), required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True, help="reference/prompts.json of the base runbook")
    ap.add_argument("--out", required=True, help="output directory of this mode")
    ap.add_argument("--nsys", default="nsys")
    ap.add_argument("--capture", choices=("window", "full"), default="window")
    ap.add_argument("--sampling", type=int, choices=(0, 1), default=1)
    ap.add_argument("--mem", default="0.80")
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--warm-s", type=float, default=5.0)
    ap.add_argument("--untraced-s", type=float, default=15.0)
    ap.add_argument("--window-s", type=float, default=8.0)
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(a.repo, "scripts"))
    import inkling2_sglang_strict_check as check

    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, "server.log")
    report = os.path.join(a.out, "trace.nsys-rep")
    session = f"inkp{os.getpid()}"
    env = {k: v for k, v in os.environ.items() if not k.startswith("RL_KERNEL_INKLING2_")}
    env.pop("SGLANG_EXTERNAL_MODEL_PACKAGE", None)
    if a.mode == "strict":
        env.update(
            SGLANG_EXTERNAL_MODEL_PACKAGE=check.PACKAGE,
            RL_KERNEL_INKLING2_STRICT="1",
            RL_KERNEL_INKLING2_SGLANG_MODE="strict",
            RL_KERNEL_INKLING2_ARITH="v3",
            RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH="1",
            PYTHONPATH=a.repo + os.pathsep + env.get("PYTHONPATH", ""),
        )
    server_cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", a.model]
    server_cmd += ["--host", "127.0.0.1", "--port", str(a.port), "--admin-api-key", check.KEY]
    server_cmd += [*check.SERVER_FLAGS, "--mem-fraction-static", a.mem]
    server_cmd += ["--decode-log-interval", "10"]
    launch = [a.nsys, "launch", f"--session-new={session}", "--trace=cuda"]
    launch += ["--cuda-graph-trace=node", *server_cmd]
    start = ["start", f"--session={session}", f"--output={report}", "--export=sqlite"]
    mode = "process-tree" if a.sampling else "none"
    start += [f"--sample={mode}", f"--cpuctxsw={mode}"]

    class Server(check.Server):  # same HTTP helpers, launched under nsys
        def __init__(self):
            self.port = a.port
            self.proc = subprocess.Popen(
                launch,
                stdout=open(log, "w"),
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,  # our own process group, killed in close()
            )

        def wait_health(self):
            t0 = time.time()
            while True:
                if self.proc.poll() is not None:
                    fail(93, f"server or nsys launch died, see {a.mode}/server.log")
                try:
                    self.get("/health")
                    return
                except Exception:
                    if time.time() - t0 > 2400:
                        fail(93, "server start timeout")
                    time.sleep(5)

        def close(self):
            for sig, wait in ((signal.SIGTERM, 90), (signal.SIGKILL, 30)):
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    return
                try:
                    self.proc.wait(wait)
                except subprocess.TimeoutExpired:
                    continue

    meta = {"mode": a.mode, "capture": a.capture, "cpu_sampling": bool(a.sampling)}
    meta.update(concurrency=a.concurrency, max_new_tokens=a.max_new_tokens, mem=a.mem)
    server = Server()
    started = False
    errors: list = []
    threads: list = []
    try:
        if a.capture == "full":
            for _ in range(60):
                if session in nsys(a, "sessions", "list", check=False):
                    break
                time.sleep(0.5)
            nsys(a, *start)
            started = True
        server.wait_health()
        rollout = os.path.join(a.out, "prompts.pt")
        import torch

        torch.save(json.load(open(a.prompts)), rollout)
        items = check.load_items(rollout, a.concurrency)
        if len(items) != a.concurrency:
            fail(93, f"only {len(items)} distinct prompts")

        def one(i, it):
            try:
                pl = len(it["tokens"]) - it["rl"]
                server.post(
                    "/generate",
                    {
                        "input_ids": it["tokens"][:pl],
                        "return_logprob": True,
                        "sampling_params": {
                            "max_new_tokens": a.max_new_tokens,
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "top_k": -1,
                            "sampling_seed": 2000 + i,
                            "skip_special_tokens": False,
                            "ignore_eos": True,
                        },
                    },
                )
            except Exception as exc:  # reported below; an aborted request is not an error
                errors.append(repr(exc)[:500])

        for i, it in enumerate(items):
            threads.append(threading.Thread(target=one, args=(i, it), daemon=True))
            threads[-1].start()
        t0 = time.time()
        while not any(n == a.concurrency for n, _ in decode_lines(log)):
            if server.proc.poll() is not None or errors:
                fail(93, f"workload failed before steady state: {errors[:2]}")
            if time.time() - t0 > 900:
                seen = max((n for n, _ in decode_lines(log)), default=0)
                fail(93, f"never reached {a.concurrency} running requests (max {seen})")
            time.sleep(1)
        time.sleep(a.warm_s)
        # untraced reference rate (in CAPTURE=full the collection is already on)
        pos = os.path.getsize(log)
        time.sleep(a.untraced_s)
        base = decode_lines(log, pos, os.path.getsize(log))
        if not started:
            nsys(a, *start)
            started = True
        pos = os.path.getsize(log)
        meta["window_epoch_ns"] = [time.time_ns()]
        time.sleep(a.window_s)
        meta["window_epoch_ns"].append(time.time_ns())
        traced = decode_lines(log, pos, os.path.getsize(log))
        for name, rows in (("untraced", base), ("traced", traced)):
            tput = [t for _, t in rows]
            meta[f"{name}_tokens_per_s"] = sum(tput) / len(tput) if tput else None
            meta[f"{name}_running_req"] = sorted({n for n, _ in rows})
        print(f"window done: {json.dumps(meta)}", flush=True)
        nsys(a, "stop", f"--session={session}")
        started = False
        try:
            server.post("/abort_request", {"abort_all": True}, timeout=120)
        except Exception as exc:
            print(f"abort_request: {exc!r}"[:300])
        for t in threads:
            t.join(60)
    finally:
        if started:
            nsys(a, "stop", f"--session={session}", check=False)
        server.close()
        with open(os.path.join(a.out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1)

    text = open(log, errors="replace").read()
    if a.mode == "strict":
        for want in ("model package active, mode=strict", "decode CUDA graphs kept"):
            if want not in text:
                fail(93, f"strict server log lacks '{want}'")
    elif "model package active" in text:
        fail(93, "native server loaded the RL-Kernel package")
    with open(os.path.join(a.out, "decode_lines.txt"), "w") as f:
        f.writelines(f"running={n} tokens_per_s={t}\n" for n, t in decode_lines(log))
    sqlite_file = os.path.join(a.out, "trace.sqlite")
    if not os.path.exists(sqlite_file):  # nsys stop normally exports it next to the report
        if not os.path.exists(report):
            fail(95, "nsys wrote no report")
        nsys(a, "export", "--type=sqlite", f"--output={sqlite_file}", report)


if __name__ == "__main__":
    main()
