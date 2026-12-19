#!/usr/bin/env python3
"""Recompute the numbers in README.md from the files next to this script (standard library only)."""
import gzip, json, pathlib, statistics
R = pathlib.Path(__file__).resolve().parent
for arm in ("native", "strict-v4"):
    bad = n = past = ctx = 0
    for l in gzip.open(R / "k31-13l-long-context" / arm / "logp-bits.jsonl.gz", "rt"):
        for s in json.loads(l)["samples"]:
            a, b, m = s["rollout_logp_bits"], s["trainer_logp_bits"], s["loss_mask"]
            assert len(a) == len(b) == len(m)
            ctx = max(ctx, s["prompt_len"] + len(m))
            for i, (x, y, k) in enumerate(zip(a, b, m)):
                if k:
                    n += 1; bad += x != y; past += s["prompt_len"] + i > 2048
    t = json.load(open(R / "k31-13l-long-context" / arm / "step-times.json"))
    print(f"K3.1 13L {arm}: {bad} / {n} tokens differ; {past} past position 2048; max context {ctx}; step s", [round(x["perf/step_time"], 1) for x in t])
for k in ("old", "new"):
    d = R / "inkling2-armc-decode-pair" / k
    e = json.load(open(d / "b200_strictC_10_e2e.json"))["step_metrics"]
    p = [x for x in json.load(open(d / "b200_strictC_10_perf.json"))["samples"] if 1 <= x["step"] <= 9]
    m = lambda key: statistics.mean(x[key] for x in p)
    print(f"Inkling {k}: {sum(x['bit_mismatches'] for x in e)} / {sum(x['selected_tokens'] for x in e)}, fallback_free {all(x['fallback_free'] for x in e)};",
          f"step {m('step_seconds'):.1f} rollout {m('perf/rollout_time'):.1f} train {m('perf/train_time'):.1f} decode_ms {m('decode_ms'):.1f}",
          f"tok/s {sum(x['generated_tokens'] for x in p) / sum(x['step_seconds'] for x in p):.0f} peak GiB {max(x['peak_memory_bytes'] for x in p) / 2**30:.1f}")
