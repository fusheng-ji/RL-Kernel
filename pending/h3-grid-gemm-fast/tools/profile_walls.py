import json, sys, statistics as st
from pathlib import Path
dirs = sys.argv[1:]
runs = ["profile_actor_tp4_cp2", "profile_actor_tp4_cp2_sp", "profile_rollout_tp4", "profile_rollout_tp4_sp"]
for run in runs:
    for ph in ["train", "forward"]:
        row = []
        for d in dirs:
            p = Path(d) / run / "run.log"
            if not p.exists(): row.append("-"); continue
            lines = [l for l in p.read_text().splitlines() if l.startswith("{")]
            if not lines: row.append("-"); continue
            s = json.loads(lines[-1]).get(ph)
            if s is None: row.append("-"); continue
            wall = st.median(s["wall_s_median"]); r0 = s["rank0"]
            tot = sum(r0.values())
            g = r0.get("gemm + lora", 0) + r0.get("gemm (base)", 0)
            row.append(f"{wall:.3f}s k{tot:.0f} g{g:.0f} n{r0.get('communication (NCCL)',0):.0f} ad{r0.get('adaln projection',0):.1f}")
        if any(x != "-" for x in row): print(f"{run:26s} {ph:7s} | " + " | ".join(row))
