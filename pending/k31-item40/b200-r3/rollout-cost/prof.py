"""Item 40 rollout cost attribution: one SGLang server per arm (TP2, 4-layer fixture).

Arms: native, strict-all, strict with one contract group switched back to native
(diagnostic override), strict with all six round-2 groups native. Per arm: decode
tok/s (16 x 128, return_logprob, after two warm rounds), prefill seconds (16 short
prompts concurrent with prompt logprobs; one 3,000-token prompt), and optionally a
torch-profiler trace of decode steps and of a prefill batch.
argv: --model M --out DIR --arms a,b,... [--eager] [--profile a,b]
"""

import argparse
import json
import os
import sys
import time
import urllib.request

REPO = os.environ["REPO"]
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
import kimi_k31_sglang_strict_check as chk  # noqa: E402
from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import rollout_env  # noqa: E402

V = "RL_KERNEL_KIMI_K31_"
NEW6 = ("ATTN_RES", "RMSNORM", "DSA_TOPK", "LOGP", "KDA_CONV", "KDA_NORM")
ARMS = {
    "native": ("native", {}),
    "strict-all": ("strict", {}),
    **{f"strict-no-{g.lower()}": ("strict", {f"{V}{g}_BACKEND": "native"}) for g in NEW6},
    "strict-no-new6": ("strict", {f"{V}{g}_BACKEND": "native" for g in NEW6}),
    "strict-only-logp": ("strict", {f"{V}{g}_BACKEND": "native" for g in NEW6 if g != "LOGP"}),
    "strict-no-kda": ("strict", {f"{V}KDA_BACKEND": "native"}),
    "strict-no-situ_glu": ("strict", {f"{V}SITU_GLU_BACKEND": "native"}),
}
_orig_env = rollout_env.server_env
OVERRIDES: dict = {}


def _server_env(mode, env):
    out = _orig_env(mode, env)
    out.update(OVERRIDES)
    return out


rollout_env.server_env = _server_env


def timed(fn, *a):
    t0 = time.time()
    r = fn(*a)
    return r, time.time() - t0


def wait_trace(d: str, n: int, t0: float) -> list:
    for _ in range(120):
        got = [f for f in os.listdir(d)] if os.path.isdir(d) else []
        got = [f for f in got if f.endswith((".json.gz", ".json")) and os.path.getmtime(os.path.join(d, f)) > t0]
        if len(got) >= n:
            time.sleep(10)
            return sorted(got)
        time.sleep(5)
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--profile", default="")
    ap.add_argument("--port", type=int, default=int(os.environ.get("K31_PORT", "33100")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ps = chk.prompts(3000)
    short = ps[:16]
    port = a.port
    for arm in a.arms.split(","):
        mode, ov = ARMS[arm]
        OVERRIDES.clear()
        OVERRIDES.update(ov)
        tag = arm + ("-eager" if a.eager else "-graph")
        ns = argparse.Namespace(mode=mode, readback=None, capture=None, capture_limit=0, model=a.model,
                                port=port, tp=2, eager=a.eager, extra=[], layers=4)
        port += 1
        res: dict = {"arm": arm, "mode": mode, "overrides": ov, "eager": a.eager}
        print("===", tag, time.strftime("%T"), flush=True)
        try:
            server = chk.Server(ns, os.path.join(a.out, f"server-{tag}.log"))
        except SystemExit as exc:
            res["error"] = str(exc)
            json.dump(res, open(os.path.join(a.out, f"res-{tag}.json"), "w"), indent=1)
            continue
        try:
            res["startup_s"] = server.startup_s
            chk.weight_update(server, 2, chk.fixture_init_tensors(4))
            args = [(server, short[i], 128) for i in range(16)]
            for _ in range(2):
                chk.run_many(chk.generate, args, 16)
            dts = []
            for _ in range(3):
                out, dt = timed(chk.run_many, chk.generate, args, 16)
                dts.append(dt)
            ntok = sum(len(g["tokens"]) for g in out)
            res["decode"] = {"tokens": ntok, "seconds": dts, "tok_s_best": ntok / min(dts),
                             "tok_s_median": ntok / sorted(dts)[1]}
            sargs = [(server, p) for p in short]
            chk.run_many(chk.score, sargs, 16)
            res["prefill16_s"] = [timed(chk.run_many, chk.score, sargs, 16)[1] for _ in range(3)]
            chk.score(server, ps[-1])
            res["prefill3000_s"] = [timed(chk.score, server, ps[-1])[1] for _ in range(2)]
            # rollout-like: 16 prompts, 128 sampled tokens, temperature 1, output logprobs
            def roll(server, ids, n):
                return server.post("/generate", {"input_ids": ids, "return_logprob": True,
                                   "sampling_params": {"max_new_tokens": n, "temperature": 1.0,
                                                       "ignore_eos": True}})
            chk.run_many(roll, args, 16)
            res["rollout16x128_s"] = [timed(chk.run_many, roll, args, 16)[1] for _ in range(3)]
            if arm in a.profile.split(","):
                # profile from the next step on, per stage (prefill and decode separately),
                # then send the batch: 16 prompts x 128 tokens
                d = os.path.join(a.out, f"trace-{tag}")
                os.makedirs(d, exist_ok=True)
                t0 = time.time()
                server.post("/start_profile", {"output_dir": d, "num_steps": 12, "profile_by_stage": True,
                                               "activities": ["CPU", "GPU"], "profile_prefix": tag})
                chk.run_many(chk.generate, args, 16)
                chk.run_many(chk.generate, args, 16)
                res["trace"] = wait_trace(d, 2, t0)
        except Exception as exc:  # report and go on with the next arm
            res["error"] = repr(exc)[:2000]
        finally:
            server.close()
            json.dump(res, open(os.path.join(a.out, f"res-{tag}.json"), "w"), indent=1)
            print(json.dumps({k: res.get(k) for k in ("arm", "decode", "prefill16_s", "prefill3000_s", "rollout16x128_s", "error")}), flush=True)


if __name__ == "__main__":
    main()
