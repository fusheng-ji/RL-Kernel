# RFC #872 task 19 on H100: 30-update re-times of B0 and B1, and B1 without the cached GEMM

The full comparison (task 20) runs every arm again on this tree. Before its long runs, two short ones
answer one question: **is native AReaL on this tree as fast as in pilot a?** The time limits of the full
comparison come from pilot a. A third run times strict without the cached GEMM.

| arm | what runs | judged on |
|---|---|---|
| B0 | native AReaL with fused RoPE | time per generated token against pilot a's seed-1 B0 |
| B1 | RL-Kernel strict, groups G1–G5 | the strict gate: zero same-version mismatches |
| B1-nocache | B1 with `RL_KERNEL_DET_GEMM_LT_CACHE=0` and nothing else changed | reported only |

Settings are pilot a's (Qwen3-8B-Base, DAPO-Math-17k, async, seed 1, 32 prompts × 8 samples, up to
8192 new tokens, a checkpoint every 10 updates, Megatron TP4 on node-a, vLLM TP4 on node-b). Only the
length differs: 30 updates, not 300. Nothing is evaluated, and quality is not judged.

**Rule, fixed before the runs.** For updates 2–30, divide B0's time per generated token by that of the
same update in pilot a. Mean of the 29 ratios inside [0.95, 1.05]: `KEEP`. Outside: `RERUN`. On
published runs, against the same reference: the stopped first launch of B0 gives 0.998, B0 seeds 2
and 3 give 0.991 and 1.012, and B1 gives 1.540. Single updates vary far more (0.57–1.27), so only
the mean is judged. Over these updates, all 12 ordered pairs of the four published B0 launches fall
in 0.99–1.03. The mean of ratios leans about 1 % high; `retime.md` also shows the ratio of the totals,
which does not. It is not judged.

**B1-nocache** answers a second question: how much of strict's cost does the cached cuBLASLt GEMM
(RL-Align/RL-Kernel#1070) take away in training? The launcher turns the cache on in B1 and B2. Pilot a's
B1 had neither it nor the faster all-reduce of #907 and the fast paths of #1665; here B1 has all of them, and
B1-nocache all but the cache. In an
offline rollout test on H100 the cache took 11 % off the asynchronous workload and gave the same bits. It
has not run in training before, so the strict gate of B1 matters. The arm runs last and has no part in the verdict. It is one
pair of runs: a difference from B1 below 3 % is no result, because launches of B0 differ by that much.

## Before you start

The smoke (`../rfc872-t19-smoke-20261225/`) must have ended with B0 and B1 `TRUSTED`; the scripts check
it. This package calls the smoke's scripts with other settings, so its README also applies here:
variables, imports, failures, what not to change.

One 2 × 4 H100 allocation for **3 hours**. It must be `--exclusive`: this is a timing run. Estimate:
build and prepare 10–15 min, B0 about 25 min, B1 and B1-nocache about 35 min each. An arm is stopped
after 75 min, and none starts with less than 50 min left. Use the node type of pilot a. Disk: about
150 GB (nine checkpoints).

It can follow the smoke in the same allocation if at least 3 hours are left. With 2 hours, B0 and B1
still fit and the queue usually leaves B1-nocache out; the verdict does not need it.

## Steps

Keep the smoke's variables, except `T19S_OUT`, which must be a new directory. Unset `T19S_TREE` and
`T19S_AREAL` if you set them.

```bash
export T19R_SMOKE_OUT="$T19S_OUT"         # the smoke's directory
export T19S_OUT=<new directory on the shared file system>
mkdir -p "$T19S_OUT/trees"
git clone -b handoff/h100-rfc872-t20-full-comparison-20261229 https://github.com/fusheng-ji/RL-Kernel.git "$T19S_OUT/trees/rlk-t19s"
git clone -b rl-kernel-pilot-b https://github.com/fusheng-ji/AReaL.git "$T19S_OUT/trees/areal-pilot-b"
cd "$T19S_OUT/trees/rlk-t19s/h100-handoff/rfc872-t19-retime-20261226"
bash t19r.sh build <JOB>      # build/build-check.txt ends with BUILD OK
bash t19r.sh prepare <JOB>    # PREPARE OK, then three lines "... spec against pilot a: EQUAL"
bash t19r.sh queue <JOB>      # B0, B1, B1-nocache, then the verdict
```

## Result

`$T19S_OUT/retime.md` holds the verdict and one table; `retime.json` has every update.

| verdict | exit code of `queue` | meaning |
|---|---:|---|
| `KEEP` | 0 | B0 is as fast as in pilot a: the full comparison's time limits hold |
| `RERUN` | 10 | B0's speed changed: report it before the full comparison starts. This is a result, not an error |
| `NO_RESULT` | 1 | B0's run cannot be judged; the reasons are in the file |

- Do not repeat a run because its ratio is outside the band, and do not choose between two runs. A
  repeat is only for a run that did not finish or is not `TRUSTED`; keep the first one in
  `not-green/` and report it.
- If something else used the nodes during B0, report it with the result.
- If the strict gate of B1 or B1-nocache fails, report it before the full comparison. It does not change
  B0's verdict. A failure of B1 alone points at the cache.
- B1 is `TRUSTED` only if the GEMM route lines of training and of rollout say `lt_cache=on`, B1-nocache
  only if none does. If B1-nocache is not, or did not run, the verdict stands. Do not rerun it without asking.

```bash
bash t19r.sh collect <JOB> <node-a>,<node-b>
```

It must end with `REDACTION OK`. After the usual second review, commit `$T19S_OUT/results` as
`h100-handoff/rfc872-t19-retime-20261226-results/` on `handoff/h100-rfc872-t19-retime-results-20261226`,
on top of this branch. Failed runs are included.
