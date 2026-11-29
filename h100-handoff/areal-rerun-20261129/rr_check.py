"""Gate and summary for one run of the joint AReaL re-run (run on the cluster, before redaction).

Prints one JSON object and exits 0 only if the run can be used ("TRUSTED"):
  - the trainer exited 0 and stats.jsonl has one row per requested step (`verify run` exits 0 even
    when a native-only run fails, so its exit code is not used);
  - the probe saw 8 GPUs and the expected RL-Kernel tree on both nodes, and the driver imported it;
  - the actor ran on the expected node and vLLM on the other one (from the snapshots);
  - fused-RoPE native runs logged the patch, the TE THD check and path=fused_thd; other native runs
    logged none of them;
  - RL-Kernel sync runs have 0 mismatching tokens; RL-Kernel async runs 0 same-version mismatches.
Everything else (timings, cpusets, capture time, cache state, profile ranges) is reported only.

usage: python3 rr_check.py RUN_ROOT --actor-node head|worker --tree-id "round1 <sha>"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

FUSION_LINES = {
    "patched": "native RoPE fusion: TransformerConfig.__post_init__ patched",
    "model_check": "native model built with apply_rope_fusion=True, TE fused THD rope available",
}
FIRST_CALL = re.compile(r"native RoPE first call: path=(\w+)")


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _log_files(run: Path) -> list[Path]:
    return [
        p
        for p in run.rglob("*")
        if p.is_file() and p.suffix in (".log", ".txt") and p.stat().st_size < 2e9
    ]


def _snap_processes(text: str) -> dict:
    """Actor and vLLM process counts, PYTHONPATH heads and cpuset sizes in one snapshot file."""
    actor, vllm, heads, sizes = set(), set(), set(), set()
    pid = None
    for line in text.splitlines():
        if line.startswith("-- pid "):
            pid = line.split()[2]
            continue
        if pid and re.match(rf"^\s*{pid}\s", line):
            if "rpc_server" in line and re.search(r"--role[ =]actor\b", line):
                actor.add(pid)
            if re.search(r"--role[ =]rollout\b|areal_vllm_server|EngineCore|Worker_TP", line):
                vllm.add(pid)
        if line.startswith("env PYTHONPATH="):
            heads.add(line.split("=", 1)[1].split(":")[0])
        m = re.match(r"Cpus_allowed_list:\s*(\S+)", line)
        if m:
            n = 0
            for part in m.group(1).split(","):
                lo, _, hi = part.partition("-")
                n += int(hi or lo) - int(lo) + 1
            sizes.add(n)
    return {
        "actor_pids": len(actor),
        "vllm_pids": len(vllm),
        "pythonpath_heads": sorted(heads),
        "cpuset_sizes": sorted(sizes),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--actor-node", choices=("head", "worker"), required=True)
    ap.add_argument("--tree-id", required=True)
    ap.add_argument("--cpus", type=int, help="CPUs per node the steps were given (-c)")
    args = ap.parse_args()
    root: Path = args.root
    run = root / "run"
    problems: list[str] = []
    out: dict = {"run": root.name, "tree_id": args.tree_id, "actor_node": args.actor_node}

    spec = json.loads(_read(run / "spec.json") or "{}")
    arm_dirs = [d for d in (run / "native", run / "rlkernel") if d.is_dir()]
    if len(arm_dirs) != 1:
        problems.append(f"expected one arm directory, found {[d.name for d in arm_dirs]}")
        print(json.dumps({**out, "verdict": "NOT_TRUSTED", "problems": problems}, indent=1))
        return 1
    arm_dir = arm_dirs[0]
    arm = arm_dir.name
    steps = int(spec.get("steps", -1))
    out.update(
        arm=arm,
        mode=spec.get("mode"),
        steps=steps,
        native_rope_fusion=bool(spec.get("native_rope_fusion")),
        native_observe=bool(spec.get("native_observe")),
        profile_steps=spec.get("profile_steps"),
    )

    # 1. the run itself
    rj = json.loads(_read(arm_dir / "run.json") or "{}")
    rows = len([ln for ln in _read(arm_dir / "stats.jsonl").splitlines() if ln.strip()])
    out.update(returncode=rj.get("returncode"), stats_rows=rows)
    if rj.get("returncode") != 0:
        problems.append(f"trainer returncode {rj.get('returncode')}")
    if rows != steps:
        problems.append(f"stats.jsonl has {rows} rows, expected {steps}")

    # 2. tree on both nodes and in the driver
    probe = json.loads(_read(root / "probe.json") or "{}")
    out["probe"] = {
        "ok": probe.get("ok"),
        "gpus": probe.get("gpus"),
        "nodes": [
            {k: n.get(k) for k in ("host", "tree_id", "round1_fast_path", "c_ext")}
            for n in probe.get("nodes", [])
        ],
    }
    if not probe.get("ok"):
        problems.append("probe not ok")
    m = re.search(r"driver rl_engine: (\S+)", _read(run / "driver-import.txt"))
    driver_tree = None
    if m:
        tid = Path(m.group(1)).resolve().parents[1] / "RLK_TREE_ID"
        driver_tree = _read(tid).strip() or None
    out["driver_tree_id"] = driver_tree
    if driver_tree != args.tree_id:
        problems.append(f"driver imported tree {driver_tree!r}, expected {args.tree_id!r}")

    # 3. placement and cpusets
    snaps = {n: _snap_processes(_read(root / "snap" / f"node-{n}.txt")) for n in ("a", "b")}
    out["snapshots"] = snaps
    want, other = ("a", "b") if args.actor_node == "head" else ("b", "a")
    if not (snaps[want]["actor_pids"] >= 4 and snaps[other]["actor_pids"] == 0):
        problems.append(
            f"actor not seen on node-{want} only (a/b): "
            f"{snaps['a']['actor_pids']}/{snaps['b']['actor_pids']}"
        )
    if snaps[want]["vllm_pids"] != 0 or snaps[other]["vllm_pids"] == 0:
        problems.append(
            f"vLLM not seen on node-{other} only (a/b): "
            f"{snaps['a']['vllm_pids']}/{snaps['b']['vllm_pids']}"
        )
    heads = set(snaps["a"]["pythonpath_heads"]) | set(snaps["b"]["pythonpath_heads"])
    if len(heads) > 1:
        problems.append(f"processes use different PYTHONPATH heads: {sorted(heads)}")
    out["step_nproc"] = {
        s: (re.search(r"nproc (\d+)", _read(root / f"step-{s}.txt")) or [None, None])[1]
        for s in ("head", "worker", "driver")
    }
    if args.cpus and any(v != str(args.cpus) for v in out["step_nproc"].values()):
        problems.append(f"step nproc {out['step_nproc']} != {args.cpus} CPUs per node")

    # 4. fused RoPE evidence (native arm)
    counts: dict[str, dict[str, int]] = {}
    for f in _log_files(run):
        text = _read(f)
        c = {k: text.count(v) for k, v in FUSION_LINES.items()}
        for path in FIRST_CALL.findall(text):
            c[f"first_call_{path}"] = c.get(f"first_call_{path}", 0) + 1
        c = {k: v for k, v in c.items() if v}
        if c:
            counts[str(f.relative_to(run))] = c
    # Each actor rank logs once per file; actor.log and merged.log both carry all 4 ranks.
    # The largest per-file count is therefore the number of ranks seen.
    total: dict[str, int] = {}
    for c in counts.values():
        for k, v in c.items():
            total[k] = max(total.get(k, 0), v)
    out["fusion_lines"] = {"max_per_file": total, "per_file": counts}
    if arm == "native" and out["native_rope_fusion"]:
        if (
            total.get("first_call_fused_thd", 0) < 4
            or total.get("model_check", 0) < 4
            or not total.get("patched")
        ):
            problems.append(f"fused RoPE not shown on all 4 actor ranks: {total}")
        if any(k.startswith("first_call_") and k != "first_call_fused_thd" for k in total):
            problems.append(f"a rank took another RoPE path: {total}")
    elif total:
        problems.append(f"fusion lines in a run without --native-rope-fusion: {total}")
    role_line = any("Ray role resources" in _read(f) for f in _log_files(run))
    out["ray_role_resources_logged"] = role_line
    if not role_line:
        problems.append("no 'Ray role resources' line: actor placement not pinned")

    # 5. consistency
    summary = json.loads(_read(run / "summary.json") or "{}").get(arm, {})
    st = summary.get("steps", [])
    cons = {
        "compared": sum(s.get("n_valid") or 0 for s in st),
        "mismatch": sum(s.get("mismatch") or 0 for s in st),
        "same_version": sum(s.get("n_same") or 0 for s in st),
        "same_mismatch": sum(s.get("same_mismatch") or 0 for s in st),
        "max_abs_diff": max([s.get("abs_diff_max") or 0 for s in st], default=None),
    }
    vm = re.search(rf"^\| {arm} \| (\w+) \|", _read(run / "REPORT.md"), re.M)
    cons["verdict"] = vm.group(1) if vm else None
    out["consistency"] = cons
    if arm == "rlkernel":
        bad = cons["mismatch"] if spec.get("mode") == "sync" else cons["same_mismatch"]
        if cons["verdict"] != "PASS" or bad != 0 or not st:
            problems.append(f"RL-Kernel consistency not clean: {cons}")

    # 6. reported only
    perf = json.loads(_read(run / "perf.json") or "{}").get(arm, {})
    out["perf"] = {
        "means": perf.get("means"),
        "skip": perf.get("skip"),
        "startup_seconds": perf.get("startup_seconds"),
        "capture_seconds": (perf.get("vllm") or {}).get("capture_seconds"),
        "cudagraph_mode": (perf.get("vllm") or {}).get("cudagraph_mode"),
        "train_per_step": [
            s.get("timeperf/train_step") for s in perf.get("per_step", []) if isinstance(s, dict)
        ],
        "warnings": perf.get("warnings"),
    }
    prof = {}
    for p in sorted((arm_dir / "profile").glob("*.json")):
        d = json.loads(_read(p) or "{}")
        prof[p.stem] = {
            "device_kernel_s": d.get("device_kernel_s"),
            "wall_s": d.get("wall_s"),
            "ranges_device_s": {k: v.get("device_s") for k, v in (d.get("ranges") or {}).items()},
        }
    if prof:
        out["profile"] = prof
    out["fa4_cache"] = {
        "before": _read(root / "fa4-cache-before.txt").split("\n")[:2],
        "after": _read(root / "fa4-cache-after.txt").split("\n")[:2],
    }

    out["verdict"] = "TRUSTED" if not problems else "NOT_TRUSTED"
    out["problems"] = problems
    print(json.dumps(out, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
