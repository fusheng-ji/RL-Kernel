"""Gates of the task-22 LT_CACHE run. Writes $RR_OUT/gate.json and prints a table.

Lane gates (build, N and S arms): a failure here means the run itself is not usable.
L1 gates (strict + RL_KERNEL_DET_GEMM_LT_CACHE=1): a failure here is a finding about the cached
cuBLASLt op, not a failure of the run.

usage: python3 rr_lt_gate.py RR_OUT   (plain python3, no torch needed)
exit: 0 when the lane gates pass (whatever L1's verdict), 1 otherwise
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

GEMM_ROUTE = (
    "requested=cublaslt_nosplitk actual=rlkernel.det_gemm.cublaslt_nosplitk.v1 fallback=false"
)
ATTN_ROUTE = "actual=rlkernel.attention.deterministic.v1 fallback=false"
MIN_PLANS_AFTER_CAPTURE = 128  # capture runs decode sizes 1..128, each with several GEMM shapes


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def arm_meta(arm: Path) -> dict | None:
    path = arm / "arm.json"
    return json.loads(path.read_text()) if path.exists() else None


def bits_requests(arm: Path) -> list | None:
    path = arm / "bits.json"
    return json.loads(path.read_text())["requests"] if path.exists() else None


def differing(ref: list, got: list) -> int:
    if len(ref) != len(got):
        return max(len(ref), len(got))
    return sum(
        a["tokens"] != b["tokens"] or a["logprobs"] != b["logprobs"] for a, b in zip(ref, got)
    )


def main() -> int:
    root = Path(sys.argv[1])
    arms_dir = root / "arms"
    gates: list[dict] = []

    def gate(scope: str, name: str, ok: bool, detail: str) -> None:
        gates.append({"scope": scope, "gate": name, "pass": bool(ok), "detail": detail})

    build = read(root / "build" / "build-check-lt.txt")
    gate(
        "lane",
        "build",
        build.rstrip().endswith("BUILD OK"),
        "build-check-lt.txt ends with BUILD OK",
    )

    for scope, name, what in (
        ("L1", "lt", "pytest #1070 (cached op, contract env)"),
        ("lane", "t22", "pytest T22 fast path + SM90 linear"),
    ):
        status = read(root / "tests" / f"pytest-{name}.status").strip()
        log = read(root / "tests" / f"pytest-{name}.log")
        summary = log.strip().splitlines()[-1] if log.strip() else "no log"
        skipped = re.search(r"\d+ skipped", summary)
        gate(scope, what, status == "exit=0" and not skipped, f"{status or 'not run'}; {summary}")

    metas = {}
    for name in ("N1", "S1", "L1", "S2", "N2"):
        arm = arms_dir / name
        scope = "L1" if name == "L1" else "lane"
        status = read(arm / "status.txt").strip()
        meta = arm_meta(arm)
        metas[name] = meta
        gate(scope, f"{name} exit 0", status.startswith("exit=0"), status or "no status.txt")
        if meta is None:
            gate(
                scope, f"{name} arm.json", False, "missing: the engine did not finish (see run.log)"
            )
            continue
        sched = meta.get("scheduler", {})
        gate(
            scope,
            f"{name} scheduler",
            sched.get("max_num_batched_tokens") == 8192 and sched.get("async_scheduling") is True,
            json.dumps(sched),
        )
        bad = [p["label"] for p in meta["phases"] if p["generated_tokens"] != p["expected_tokens"]]
        gate(
            scope, f"{name} forced lengths", not bad, f"phases off: {bad}" if bad else "all phases"
        )
        if name[0] in "SL":
            routes = read(arm / "routes.txt")
            gemm = [line for line in routes.splitlines() if GEMM_ROUTE in line]
            lt_on = bool(gemm) and all("lt_cache=on" in line for line in gemm)
            want_lt = name == "L1"
            gate(
                scope,
                f"{name} strict routes",
                bool(gemm) and ATTN_ROUTE in routes and lt_on == want_lt,
                f"gemm route lines {len(gemm)}, lt_cache=on {lt_on} (want {want_lt})",
            )
            readback = list((arm / "readback").glob("*.json"))
            gate(scope, f"{name} readback", bool(readback), f"{len(readback)} files")
            probe = (meta.get("lt_probe") or {}).get("init") or []
            enabled = [r.get("lt_cache_enabled") for r in probe]
            gate(
                scope,
                f"{name} cached op enabled in every worker = {want_lt}",
                len(probe) == 4 and all(e is want_lt for e in enabled),
                f"per rank {enabled}",
            )

    # L1: CUDA-graph capture went through the cached op, and eager steps use it.
    meta = metas.get("L1")
    if meta is not None:
        probes = meta.get("lt_probe") or {}
        init = probes.get("init") or []
        plans = [r.get("plans", 0) for r in init]
        workspaces = [r.get("workspaces", 0) for r in init]
        gate(
            "L1",
            "L1 capture used the cached op",
            len(init) == 4
            and all(p >= MIN_PLANS_AFTER_CAPTURE for p in plans)
            and all(w >= 2 for w in workspaces),
            f"after init: plans {plans}, workspaces {workspaces} "
            f"(want >= {MIN_PLANS_AFTER_CAPTURE} plans and >= 2 workspaces per rank)",
        )
        warm = {r["rank"]: r.get("hits", 0) for r in probes.get("warm") or []}
        timed = {r["rank"]: r.get("hits", 0) for r in probes.get("timed") or []}
        grew = [timed.get(k, 0) - warm.get(k, 0) for k in sorted(warm)]
        gate(
            "L1",
            "L1 eager steps used the cached op",
            len(grew) == 4 and all(g > 0 for g in grew),
            f"cache hits during the timed phases per rank: {grew}",
        )
    else:
        log = read(arms_dir / "L1" / "run.log")
        err = re.findall(r"(?:RuntimeError|CUDA error|cuBLAS|CUBLAS)[^\n]{0,200}", log)
        gate("L1", "L1 engine init and capture", False, err[-1] if err else "see arms/L1/run.log")

    # Bits: S2 against S1 is the control; L1 against S1 is the gate.
    s1 = bits_requests(arms_dir / "S1")
    for name, scope in (("S2", "lane"), ("L1", "L1")):
        got = bits_requests(arms_dir / name)
        if s1 is None or got is None:
            gate(scope, f"{name} bits = S1", False, "bits.json missing")
            continue
        n = differing(s1, got)
        tokens = sum(len(r["tokens"]) for r in got)
        gate(
            scope,
            f"{name} bits = S1",
            n == 0,
            f"{n} of {len(got)} requests differ, {tokens} tokens",
        )
    n1, n2 = bits_requests(arms_dir / "N1"), bits_requests(arms_dir / "N2")
    if n1 is not None and n2 is not None:
        gates.append(
            {
                "scope": "info",
                "gate": "N2 bits = N1 (native, not gated)",
                "pass": differing(n1, n2) == 0,
                "detail": f"{differing(n1, n2)} of {len(n1)} requests differ",
            }
        )

    lane = all(g["pass"] for g in gates if g["scope"] == "lane")
    l1 = all(g["pass"] for g in gates if g["scope"] == "L1")
    verdict = {
        "lane": "PASS" if lane else "FAIL",
        "L1": "PASS" if l1 else "FINDING",
        "gates": gates,
    }
    (root / "gate.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(f"lane: {verdict['lane']}   L1: {verdict['L1']}")
    print()
    print("| scope | gate | pass | detail |")
    print("|---|---|---|---|")
    for g in gates:
        print(f"| {g['scope']} | {g['gate']} | {'yes' if g['pass'] else 'NO'} | {g['detail']} |")
    return 0 if lane else 1


if __name__ == "__main__":
    sys.exit(main())
