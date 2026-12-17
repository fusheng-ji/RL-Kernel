# H100 handoff: INK-54 / INK-56, where strict SGLang decode spends its time (nsys, native vs strict)

A profiling run, not a gate. It asks: in one decode step of Inkling-2-Mini under SGLang, which kernels make
strict (`RL_KERNEL_INKLING2_STRICT=1`, `ARITH=v3`, decode CUDA graphs) slower than native, and how much is GPU
idle time or host synchronisation.

**Hardware: one idle H100. Expected wall time: 20 to 40 minutes** (an estimate, not measured: two server
starts of several minutes each, because SGLang captures its decode graphs at start, about 30 s of load
each, then nsys report export and summaries). Ask for a 1 h 30 limit.

## What runs

Code under test and prompts are those of `h100-handoff/ink56-sglang-binding/` (this branch is that handoff
plus this folder). Same image, checkpoint and server flags (`--mem-fraction-static 0.80`, plus
`--decode-log-interval 10`). For each of `native` and `strict`:

1. start the server under `nsys launch --trace=cuda --cuda-graph-trace=node`;
2. send 24 concurrent requests (first 24 distinct prompts, temperature 1, fixed seeds, `ignore_eos`,
   up to 2048 tokens) and wait until all 24 are decoding;
3. 5 s warm-up, then 15 s untraced (reference tokens/s);
4. `nsys start` (CUDA kernel, memcpy and sync tracing; CPU sampling and context switches), 8 s,
   `nsys stop`; abort the requests;
5. `summarize.py` reads the SQLite export.

`nsys launch` + `start` / `stop` is `nsys profile` split so that only the steady window is recorded.
`--cuda-graph-trace=node` is needed to see the kernels inside the decode graphs. It adds overhead: compare
native with strict, and read the traced step time next to the untraced tokens/s. Strict readback, routes and
weight verification are off (they write files every step), so strict speed is not comparable with S7 of the
base handoff to the percent.

## Weights, image, nsys

No token and no download. `<WORK>` is the same directory as in the base handoff:
`<WORK>/models/Inkling-2-Mini-bf16` and `<WORK>/images/miles-inkling2-mini.sqsh`
(`radixark/miles:inkling-2-mini`, `amd64 sha256:0a106222fae2ac646cbd8ca69b2d883dcd1da866b29d0b322e1bcbbbd8f789fa`).
Allow a few GB under `<WORK>/runs/` for the traces.

**Install nothing.** Whether the image contains `nsys` is not known. The script checks first and exits 97 if
not. Fallback: if the node (or a shared tool directory) already has Nsight Systems, submit with
`NSYS_DIR=<that version directory, the one that holds target-linux-x64/>`; it is mounted read-only. If there
is none, stop and report exit 97: the owner decides how to get one.

CPU sampling needs a permissive `perf_event_paranoid` (2 or lower). If `nsys status -e` says process-tree
sampling fails, the run continues without it, prints a warning and records `cpu_sampling=false`. Change no
system setting.

## Launch

Placeholders: `<REPO>` a clone of the fork; `<W>` the detached worktree; `<WORK>` as above.

```bash
cd <REPO>
# the branch is local to the machine it was written on: fetch it the way it was handed to you
git worktree add --detach <W> handoff/h100-ink56-sglang-decode-profile-20261217
sbatch <site partition/account/time options> --export=ALL,W=<W>,WORK=<WORK>,TAG=prof1 \
  <W>/h100-handoff/ink56-sglang-decode-profile/scripts/run_profile.sbatch
```

Inside an existing one-GPU step of the image:
`export THIS=<W>/h100-handoff/ink56-sglang-decode-profile; W=<W> WORK=<WORK> TAG=prof1 bash $THIS/scripts/profile.sh`

Output: `<WORK>/runs/ink56-sglang-decode-profile-<TAG>/`.

## Exit codes

| code | meaning | what to do |
|---|---|---|
| 0 | both modes summarised | send back the summaries |
| 2 | usage, output exists, or not exactly one GPU | fix the call, new `TAG` |
| 93 | server or workload failed (includes never reaching 24 running) | report `server.log` tail, redacted |
| 94 | no usable decode steps, also after the `CAPTURE=full` retry | report it |
| 95 | an nsys command failed | report the message |
| 96 | GPU not idle | idle GPU, new `TAG` |
| 97 | no nsys | see the fallback above |

Whether nsys reports the nodes of graphs that were captured before collection began has not been checked.
If a window capture gives no usable steps, the script keeps it as `<mode>-window-failed/` and retries with
`CAPTURE=full`: collection from server start (larger trace, slower export), the same window cut by wall-clock
time. In that case the "untraced" tokens/s is traced too; say so. If the KV pool cannot hold 24
requests (exit 93), report it; do not change `MEM` or the concurrency without saying so.

## Reading the summary

- A *step* is one decode graph launch; all times are per step.
- Families: attention, router, MoE expert GEMM, dense GEMM, AttnRes/norm/gate, conv cache gather/scatter,
  lm_head, logprob, other. They come from kernel names. A GEMM kernel shared by several operators is assigned
  from its neighbours (followed by sigmoid: router; followed by tanh: lm_head; next to SwiGLU/SiLU: MoE;
  else dense). This is a heuristic, written against the strict kernel names; native SGLang kernel names have
  not been seen in a trace. Check the top-kernel table and the size of `other`. The rules are `RULES` in
  `scripts/summarize.py`; a corrected copy can be re-run on the kept `trace.sqlite` without a GPU:
  `python3 summarize.py summary <mode>/trace.sqlite <mode>/meta.json <out dir>`.
- Family times are summed kernel durations. GPU busy is the union of kernels, memcpy and memset.
- Inter-graph gap: end of one graph's last kernel to the start of the next graph's first kernel.
- Host sync calls: `*Synchronize*` and blocking `Memcpy` CUDA API calls of the engine process.

## What to send back

A **local** commit only. Do not push, open a PR or comment. The raw `*.nsys-rep`, `trace.sqlite`,
`server.log` and `triton-cache/` stay on the H100 machine.

```bash
cd <REPO>
git worktree add <R> -b handoff/h100-ink56-sglang-decode-profile-results-20261217 \
  handoff/h100-ink56-sglang-decode-profile-20261217
python3 <W>/h100-handoff/ink56-sglang-decode-profile/scripts/summarize.py collect \
  <WORK>/runs/ink56-sglang-decode-profile-<TAG> <R>/h100-handoff/ink56-sglang-decode-profile/results/<TAG>
cd <R>
git add -f h100-handoff/ink56-sglang-decode-profile/results/<TAG>
git commit -s -m "[INK-54] H100 results: SGLang decode nsys profile (<TAG>)"
```

`collect` copies only the text and JSON summaries, with paths replaced by `<PATH>`, IPs by `<IP>` and GPU
UUIDs by `<GPU>`. Read the files before committing: no user, host, job, account or partition names. Add a
short `SUMMARY.md` next to them (exit codes, wall time, whether CPU sampling and `CAPTURE=full` were used,
every deviation) and tell the owner the commit SHA.

## Re-run with the per-step temperature read removed

This branch adds one change under `rl_engine/`: the strict sampler hook no longer reads
`sampling_info.temperatures` back on every decode step. Run the same launch line with `TAG=prof2`
on one idle H100 (the first run took 13 min). Return `results/prof2/` the same way, as a local commit
on `handoff/h100-ink56-sglang-decode-profile-fix-results-20261217`. Compare against `prof1`: host sync
calls per step (strict was 2, native 1), the inter-graph idle and strict untraced tokens/s (462.3).
