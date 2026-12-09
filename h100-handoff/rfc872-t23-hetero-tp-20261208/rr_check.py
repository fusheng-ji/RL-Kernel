"""Gate and summary for one run of the task-23 heterogeneous-TP probe (run on the cluster, before
redaction).

Prints one JSON object and exits 0 only if the run can be used ("TRUSTED"):
  - the trainer exited 0 and stats.jsonl has one row per requested step (`verify run` exits 0 even
    when a native-only run fails, so its exit code is not used);
  - the probe saw 8 GPUs and the expected RL-Kernel tree on both nodes, and the driver imported it;
  - the actor ran on the expected node (at least train TP * CP ranks) and vLLM on the other one
    (from the snapshots);
  - the canonical TP / vocab variables reached the processes on both nodes exactly as the run asked
    (`--env`), and nowhere when the run did not ask for them;
  - every snapshotted process resolves `rl_engine` to the expected tree: the first PYTHONPATH entry
    that holds rl_engine/__init__.py (AReaL's rpc_server puts its own dirs before the tree, so the
    head itself is not used), any rl_engine/_C*.so it has mapped, and its working directory
    (sys.path[0] under `python -m`);
  - fused-RoPE native runs logged the patch, the TE THD check and path=fused_thd; other native runs
    logged none of them;
  - no Ray process carries a canonical layout in its base environment (probe).
The consistency result is compared with the run's expectation, reported as "expectation" and not
gated: clean = verdict PASS and 0 mismatching tokens (sync) / 0 same-version mismatches (async);
mixed = clean, and the async run has same-version tokens inside mixed-version sequences
(> 0, all equal);
diverge = the trainer exited 0 and mismatches > 0 (silent divergence); record = reported only.
Everything else (timings, cpusets, capture time, cache state, mixed-version counts) is reported
only.

usage: python3 rr_check.py RUN_ROOT --actor-node head|worker --tree-id "t23 <sha>" --expect clean
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

CANONICAL_KEYS = ("RL_KERNEL_STRICT_CANONICAL_TP", "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE")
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


def _tree_id_of(root: str) -> str | None:
    return _read(Path(root) / "RLK_TREE_ID").strip() or None


def _rl_engine_root(pythonpath: str) -> str | None:
    """The PYTHONPATH entry rl_engine is imported from: the first one with rl_engine/__init__.py.

    Entries are searched in order, before site-packages, so earlier entries without rl_engine
    (AReaL, examples/math, ray/thirdparty_files) do not matter, and an editable install in
    site-packages (its finder runs after the path finder) cannot win once an entry has rl_engine.
    The working directory (sys.path[0] under `python -m`) comes first; it is checked separately.
    None: no entry has it, so the process would import whatever the venv has installed.
    """
    for entry in pythonpath.split(":"):
        if entry and (Path(entry) / "rl_engine" / "__init__.py").is_file():
            return entry
    return None


def _snap_processes(text: str) -> dict:
    """Actor and vLLM process counts, PYTHONPATH heads and cpuset sizes in one snapshot file."""
    actor, vllm, heads, sizes = set(), set(), set(), set()
    pythonpaths, c_maps, cwds = set(), set(), set()
    canonical: dict[str, set[str]] = {k: set() for k in CANONICAL_KEYS}
    pid = None
    for line in text.splitlines():
        if line.startswith("-- pid "):
            pid = line.split()[2]
            continue
        if pid and re.match(rf"^\s*{pid}\s", line):
            # Actor ranks run AReaL's rpc_server directly or, when an adapter mode, the profiler or
            # native RoPE fusion is on, RL-Kernel's worker wrapper (launch.py WORKER_CMD).
            is_rpc = "rpc_server" in line or "orchestrators.areal.worker" in line
            if is_rpc and re.search(r"--role[ =]actor\b", line):
                actor.add(pid)
            if re.search(r"--role[ =]rollout\b|areal_vllm_server|EngineCore|Worker_TP", line):
                vllm.add(pid)
        if line.startswith("env PYTHONPATH="):
            pythonpaths.add(line.split("=", 1)[1])
            heads.add(line.split("=", 1)[1].split(":")[0])
        for key in CANONICAL_KEYS:
            if line.startswith(f"env {key}="):
                canonical[key].add(line.split("=", 1)[1].strip())
        if line.startswith("maps "):
            c_maps.add(line.split(" ", 1)[1].strip())
        if line.startswith("cwd "):
            cwds.add(line.split(" ", 1)[1].strip())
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
        "pythonpath_variants": len(pythonpaths),
        "rl_engine_roots": sorted({str(_rl_engine_root(v)) for v in pythonpaths}),
        "rl_engine_tree_ids": sorted(
            {str(_tree_id_of(r) if r else None) for r in (_rl_engine_root(v) for v in pythonpaths)}
        ),
        "c_ext_mapped": sorted(c_maps),
        "c_ext_tree_ids": sorted({str(_tree_id_of(str(Path(m).parents[1]))) for m in c_maps}),
        "cwd_rl_engine": {
            c: _tree_id_of(c) for c in sorted(cwds) if (Path(c) / "rl_engine").is_dir()
        },
        "cpuset_sizes": sorted(sizes),
        "canonical_env": {k: sorted(v) for k, v in canonical.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--actor-node", choices=("head", "worker"), required=True)
    ap.add_argument("--tree-id", required=True)
    ap.add_argument("--cpus", type=int, help="CPUs per node the steps were given (-c)")
    ap.add_argument("--expect", choices=("clean", "mixed", "diverge", "record"), required=True)
    args = ap.parse_args()
    root: Path = args.root
    run = root / "run"
    problems: list[str] = []
    out: dict = {
        "run": root.name,
        "tree_id": args.tree_id,
        "actor_node": args.actor_node,
        "expect": args.expect,
    }

    # rr_run.sh stopped the run (OOM, stall or time cap); fatal-lines.txt has the OOM lines.
    stopped = _read(root / "STOP.txt").strip()
    if stopped:
        problems.append(stopped)
        out["fatal_lines"] = _read(root / "fatal-lines.txt").splitlines()[:8]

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
        train_tp=spec.get("train_tp"),
        train_cp=spec.get("train_cp"),
        rollout_tp=spec.get("rollout_tp"),
        rollout_dp=spec.get("rollout_dp"),
        extra_env=spec.get("extra_env"),
    )

    # 1. the run itself
    rj = json.loads(_read(arm_dir / "run.json") or "{}")
    rows = len([ln for ln in _read(arm_dir / "stats.jsonl").splitlines() if ln.strip()])
    out.update(returncode=rj.get("returncode"), stats_rows=rows)
    if rj.get("returncode") != 0:
        problems.append(f"trainer returncode {rj.get('returncode')}")
        errors = [
            ln.strip()[:300]
            for f in sorted(arm_dir.glob("*.log"))
            for ln in _read(f).splitlines()
            if re.search(r"(Error|Exception|refus|CANONICAL)", ln)
        ]
        out["trainer_error_lines"] = errors[-10:]
    if rows != steps:
        problems.append(f"stats.jsonl has {rows} rows, expected {steps}")

    # 2. tree on both nodes and in the driver
    probe = json.loads(_read(root / "probe.json") or "{}")
    out["probe"] = {
        "ok": probe.get("ok"),
        "gpus": probe.get("gpus"),
        "nodes": [
            {k: n.get(k) for k in ("host", "tree_id", "round1_fast_path", "c_ext", "canonical_env")}
            for n in probe.get("nodes", [])
        ],
    }
    if not probe.get("ok"):
        problems.append("probe not ok (8 GPUs, tree, _C, no canonical layout in the Ray base env)")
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
    actor_ranks = int(spec.get("train_tp") or 4) * int(spec.get("train_cp") or 1)
    if not (snaps[want]["actor_pids"] >= actor_ranks and snaps[other]["actor_pids"] == 0):
        problems.append(
            f"actor not seen on node-{want} only (a/b): "
            f"{snaps['a']['actor_pids']}/{snaps['b']['actor_pids']}"
        )
    if snaps[want]["vllm_pids"] != 0 or snaps[other]["vllm_pids"] == 0:
        problems.append(
            f"vLLM not seen on node-{other} only (a/b): "
            f"{snaps['a']['vllm_pids']}/{snaps['b']['vllm_pids']}"
        )
    # The PYTHONPATH head differs by design (Ray processes: the tree; AReaL rpc_server workers:
    # AReaL's own dirs, then the tree), so the gate is where rl_engine resolves, not the head.
    for n in ("a", "b"):
        sn = snaps[n]
        if not sn["pythonpath_variants"]:
            problems.append(f"node-{n}: no PYTHONPATH in the snapshots")
        if sn["rl_engine_tree_ids"] != [args.tree_id]:
            problems.append(
                f"node-{n}: processes import rl_engine from trees {sn['rl_engine_tree_ids']} "
                f"({sn['rl_engine_roots']}), expected only {args.tree_id!r}"
            )
        if sn["c_ext_mapped"] and sn["c_ext_tree_ids"] != [args.tree_id]:
            problems.append(f"node-{n}: rl_engine._C mapped from {sn['c_ext_mapped']}")
        bad_cwd = {c: t for c, t in sn["cwd_rl_engine"].items() if t != args.tree_id}
        if bad_cwd:
            problems.append(f"node-{n}: a process runs in another dir with rl_engine: {bad_cwd}")
    # The canonical layout must reach the training side (actor node) and the rollout side (vLLM
    # node) exactly as asked: the same values on both, or on neither.
    asked = {k: (spec.get("extra_env") or {}).get(k) for k in CANONICAL_KEYS}
    out["canonical_asked"] = asked
    for n in ("a", "b"):
        seen = snaps[n]["canonical_env"]
        for key, value in asked.items():
            if seen.get(key, []) != ([value] if value is not None else []):
                problems.append(f"node-{n}: {key} seen as {seen.get(key)}, asked {value!r}")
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

    def _total(key: str) -> float | None:
        # None when no step measured it: plain sync native runs (no --native-observe) report
        # n_valid and abs diffs but no mismatch count, which is "not measured", not 0.
        vals = [s.get(key) for s in st if s.get(key) is not None]
        return sum(vals) if vals else None

    cons = {
        "compared": _total("n_valid"),
        "mismatch": _total("mismatch"),
        "same_version": _total("n_same"),
        "same_mismatch": _total("same_mismatch"),
        "max_abs_diff": max([s.get("abs_diff_max") or 0 for s in st], default=None),
        "mixed_same_version": _total("n_mixed_same"),
        "mixed_same_mismatch": _total("mixed_same_mismatch"),
    }
    vm = re.search(rf"^\| {arm} \| (\w+) \|", _read(run / "REPORT.md"), re.M)
    cons["verdict"] = vm.group(1) if vm else None
    out["consistency"] = cons
    if arm != "rlkernel":
        problems.append(f"task 23 runs the rlkernel arm only, found {arm}")
    bad = cons["mismatch"] if spec.get("mode") == "sync" else cons["same_mismatch"]
    if args.expect in ("clean", "mixed"):
        met = cons["verdict"] == "PASS" and bad == 0 and bool(st)
        # mixed (async): the run must also contain same-version tokens of mixed sequences
        if args.expect == "mixed":
            met = met and (cons["mixed_same_version"] or 0) > 0 and cons["mixed_same_mismatch"] == 0
    elif args.expect == "diverge":
        met = rj.get("returncode") == 0 and bad is not None and bad > 0
    else:
        met = None
    out["expectation"] = {True: "met", False: "NOT MET", None: "recorded"}[met]

    # 6. reported only
    # Actor memory from AReaL's own log line after the first backward (before the first gradient
    # sync; no Adam state yet) and from CUDA OOM messages, in GiB as the logs print them.
    step1, used, oom_in_use = [], [], []
    for f in sorted(arm_dir.glob("fileroot/**/actor.log")):
        text = _read(f)
        step1 += [
            float(v)
            for v in re.findall(
                r"before first gradient synchronization: memory allocated \(GB\): [0-9.]+,? "
                r"memory reserved \(GB\): ([0-9.]+)",
                text,
            )
        ]
        used += [
            float(v)
            for v in re.findall(
                r"before first gradient synchronization:.*?"
                r"device memory used/total \(GB\): ([0-9.]+)/",
                text,
            )
        ]
        oom_in_use += [
            float(v)
            for v in re.findall(
                r"CUDA out of memory\..*?this process has ([0-9.]+) GiB memory in use", text
            )
        ]
    out["memory"] = {
        "step1_reserved_gib_max": max(step1, default=None),
        "step1_device_used_gib_max": max(used, default=None),
        "oom_lines": len(oom_in_use),
        "oom_in_use_gib_max": max(oom_in_use, default=None),
    }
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
