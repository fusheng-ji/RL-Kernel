# H100 handoff: RFC #642 Task 46, SGLang rollout adapter for Qwen3.6, TP1 + TP2 (2026-12-02)

## Round 3 (2026-12-04): the four adapter commits made after round 2

Round 2 (results `36c6ee7af`) passed. Its one open item, 48 forwards where this README said 49, is
B200-only: on SM100 SGLang's default MoE runner is FlashInfer TRT-LLM, whose autotune runs one extra
forward at startup; on H100 the default is Triton fused MoE, with no autotune. **48 is the H100
value.** Round 3 checks four commits on top of tree `A`, as tree `C` = `d94c10077`:

| Commit | What | Checked by |
| --- | --- | --- |
| `7fe53d3af` | the fixture entry point: `run` checks the checkpoint against `fixture.json` before the engine starts and records it in `run.json` | S1 + both runs |
| `f8de475a0` | `_C` host C++ is `-std=c++20` for torch 2.14 and later (rounds 1 and 2 patched the flag by hand) | S2: **unpatched** build |
| `01019a6aa` | the SGLang pin (`configs/integrations/engines/rollout/sglang-qwen3_6.json`) and `check-sglang` | S3a |
| `d94c10077` | `check-sglang` writes only its JSON result to stdout | S3a |

**Resources.** 2 H100 on one node (any two: NV6 between every pair), 16 CPU cores, 64 GB, **1 h**
(B200 dry run: about 5 min of work). It fits in any 1 x 4 or 2 x 4 holder; the other GPUs stay free.
Not exclusive; the two GPUs must be idle (S0 stops with rc 96, or rc 95 with fewer than 2 GPUs).

**Prepare.** Keep round 1's `<SGL>` (full checkout at `297e54fd`) and `<FIX>` (the slice; it is
read, not rebuilt). `<A>`, `<B>` and `<CKPT>` are not used. In `<REPO>`:

```bash
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc642-sglang-20261202
git -C <H> checkout --detach FETCH_HEAD                         # this README + scripts
git worktree add --detach <C> d94c10077 && git -C <C> log -1 --format='%H %s'   # d94c10077…
mkdir -p <OUT>                                                  # a NEW <OUT>
```

**Run.** As round 2, with `run_r3.sh` and its variables:

```bash
sbatch --job-name=exp --nodes=1 --ntasks=1 --gres=gpu:h100:2 --cpus-per-task=16 --mem=64G --time=01:00:00 \
  --output=<OUT>/job.log --wrap "srun --container-image=<MILES_IMAGE_SQSH> --container-mounts=<WORK>:<WORK> \
  --no-container-mount-home --container-writable --container-workdir=/root \
  bash -c 'export HOME=/root C=<C> SGL=<SGL> FIX=<FIX> OUT=<OUT> TMPDIR=<OUT>/tmpwork/tmp; mkdir -p \$TMPDIR; \
  bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/run_r3.sh'"
```

Stages:

- **S0:** environment, heads, `git status` of `C`, idle check.
- **S1:** `qwen3_5_moe_fixture.load(<FIX>, verify_weights=True)` → `S1/fixture-load.json`.
- **S2:** `rl_engine._C` built from an unpatched export of `C` (`S2/build.log`, `S2/std-flags.txt`),
  copied into `C` as an untracked, git-ignored file; `_C` import check; unit tests of `C`
  (`tests/integrations/engines/rollout/sglang`, `tests/validation/models/test_qwen3_5_moe_fixture.py`,
  `tests/build`). **No `pip install`.**
- **S3a:** `check-sglang` on the `<SGL>` overlay and on the image's own SGLang
  (`/sgl-workspace/sglang/python/sglang`), stdout and stderr in separate files. If the overlay
  check fails the round stops with rc 97 before any engine starts.
- **S3b:** `tp1-partial` (with `--verify-fixture-weights`) and `tp2-partial`, exactly round 2's
  runs, then `S3/summary.json`.
- **Verdict:** `scripts/compare_r3.py` checks every must-hold item below against
  `reference/h100-r2-summary.json` (round 2's H100 `S3/summary.json`, copied unchanged) and writes
  `S3/verdict.json`; `"all_must_hold": true` is a pass.

**Must hold** (each is one entry in `S3/verdict.json`):

- S1: weights verified, `model_safetensors_sha256` `c407f1df…`, 3 GDN + 1 full-attention layers.
- S2: `build rc=0` with host `-std=c++20` and **no** `-std=c++17`; `_C available True`; tests with
  no failure or error (B200: 72 passed, 4 skipped).
- S3a: both `check-sglang` stdout files parse as JSON on their own; the overlay gives rc 0,
  `matches_pin` true, digest `8a300d05…`; the image's SGLang gives rc 1, `matches_pin` false,
  digest `17e5b35b…`.
- Both runs: `pass`; readback clean on every rank; **48 forwards** per rank; the same
  `implementations` and site counts as round 2; `batch_repeat` 64/64; `TritonAttnBackend` on every
  rank; `run.json` records the fixture (`c407f1df…`, diagnostic topology); `tp1-partial` verified
  the weights; `tp2-partial` captures identical across ranks.

**Reported, not pass/fail:** `S3/verdict.json` `reported` lists every summary value that differs
from round 2 (timing excluded). The code paths of these two runs did not change, so we expect none
or almost none; report whatever is there.

**Redaction and return.** As round 2, with `C` in place of `A`/`B`:

```bash
C=<C> H=<H> SGL=<SGL> FIX=<FIX> OUT=<OUT> WORK=<WORK> \
  bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/redact.sh <OUT>/job.log <RES>/results/T46r3
bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/check_binaries.sh <RES> HEAD results/T46r3
```

Fix every hit in `redaction-leftovers.txt` by hand and do not commit that file. Binary files must
come back byte for byte (`check_binaries.sh` before and after the push; this round normally writes
none). Return `results/T46r3/` (S0, S1, S2 without the full build log, S3 with `verdict.json`,
`job.log`, `binaries.sha256`) as a new commit on top of `36c6ee7af` on
`handoff/h100-rfc642-sglang-results-20261202`. Rules unchanged: detached worktrees, change and
install nothing, failures reported as they are, push only the results branch, `git commit -s`, no
AI lines.

## Round 2 (2026-12-03): rerun S3 with the Triton attention backend pinned

Round 1 (results `bfa34de51`) passed S0, S1 and S2, but no engine started in any S3 run.

- **Why it failed.** On SM90, SGLang's default full-attention backend is FA3, and the miles image
  has no FA3 module: `sgl_kernel.flash_attn` is missing from sglang-kernel 0.4.11, and so is
  `sgl_fa3`.
- **What B200 used.** B200 never used FA3. On its own (`attention_backend` unset) it picked:
  - `TritonAttnBackend` with the radix cache on (9 runs);
  - `TRTLLMHAAttnBackend` with it off (10 runs, every GDN-bound run included).

  TRT-LLM MHA exists only on SM100.
- **The change.** Round 2 passes `attention_backend="triton"` to every run (`ATTN` in
  `scripts/run_h100.sh`), so both GPUs run the same attention backend. Nothing else changed: the
  same trees A and B, slice, `_C`, tests and 19 runs.
- **Two preflights before the 19 runs** (`scripts/run_h100.sh`, S3). Either one stops the round
  with a clear message, so a bad environment costs minutes, not 19 failed runs.
  - **Gate preflight** (`scripts/preflight_gate.py`, rc 97, `S3/preflight-gate.txt`). The image's
    pip metadata says `sglang 0.5.24.dev105+g6840aa6` whatever is on `PYTHONPATH`, and the
    adapter does not use that string. The preflight checks that the `sglang` Python imports is
    the `<SGL>` overlay, and that its 15 seam files hash to the validated `297e54fd` digest
    (`8a300d05…`).
  - **Engine preflight** (rc 98, `S3/preflight-engine.{txt,log}`). One TP1 observe engine with the
    pinned backend must start and serve 2 tokens.
- **Why the pinned backend does not change what the round shows.** In every mode, full attention
  is a family the adapter leaves to SGLang (`attention`, Tasks 15/16: a native fallback in
  partial, refused in strict). The adapter checks the same things whichever native backend runs:
  - readback;
  - strict refusals;
  - the source gate;
  - the RoPE and GDN bindings;
  - the independent logprob capture;
  - run-to-run determinism.

  Triton is the only backend that exists on both GPUs in this image: no FA3 on H100, no
  TRT-LLM MHA off SM100. Round 2 pins it on B200 too. `reference/b200-summary.json` is now that
  B200 run, with Triton in all 19 runs. The round-1 reference, with backends chosen on their own,
  is kept as `reference/b200-auto-*`. Installing FA3 would change the image.
- **Checked on B200.** A full dry run of round 2 on 2 x B200 passed:
  - both preflights;
  - all 19 runs, `pass` true, with `TritonAttnBackend` on every rank;
  - `redact.sh` (0 leftovers) and `check_binaries.sh`.

  That run is the new `reference/b200-*`. Compared with the round-1 reference, only the radix-off
  runs changed: their backend changed from TRT-LLM to Triton.

How to rerun:

- Keep round 1's `<A>`, `<B>`, `<SGL>`, `<FIX>` and `<CKPT>`. The slice and `_C` are already
  there, so S1 and the build are skipped. The unit tests run again (under a minute).
- Move `<H>` to this branch's new head: `git -C <H> fetch <fork> handoff/h100-rfc642-sglang-20261202 && git -C <H> checkout --detach FETCH_HEAD`.
- Use a **new** `<OUT>`.
- **Binary files byte for byte.** The GDN round's PNGs came back corrupt. Copy results only with
  `redact.sh`: it seds text files only and copies everything else with `cp`. It also writes the
  sha256 of every binary file to `binaries.sha256`. Never open, convert or re-save a binary file.
  Before pushing, and again after fetching the pushed branch, run:
  `bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/check_binaries.sh <RES> HEAD results/T46r2`.
  It must print `all binary files intact`. It also stops if `.gitattributes` converts files there.
  This round normally writes no binary files, so an empty list is fine.
- Return everything under `results/T46r2/` on the same results branch, as a new commit on top of
  `bfa34de51`.

Resources are unchanged: 2 H100 for 1 h 30 min, or `TPS=1` on one H100 first.

## Why

RFC #642 Task 46 adds RL-Kernel's adapter for SGLang's own Qwen3.5-MoE model, which serves
`Qwen/Qwen3.6-35B-A3B`. The code is in `rl_engine/integrations/engines/rollout/sglang/`. The
adapter:

- installs itself in every SGLang TP worker through a `sglang.srt.plugins` entry point;
- binds the families that have an RL-Kernel operator (partial RoPE, and the GDN conv/gates/
  recurrence/state where `rl_engine.ops.linear_attn` is importable);
- reads back which implementation ran at every numerical site of every forward;
- refuses in `strict` mode while any family is unbound;
- captures raw target logprobs with RL-Kernel's Triton linear-logprob, independently of SGLang's
  sampler.

So far every result comes from 2 x B200. The RFC names Hopper as the first baseline. This round runs
**exactly the B200 set** on H100: 19 engine runs on a 4-layer slice of the pinned checkpoint, at
TP1 and TP2, plus the unit tests. Each check compares H100 with itself (readback, refusals,
run-to-run repeat, rank identity, batch vs single). Bits may differ from B200, and that is not a
failure. `reference/` holds the B200 values to compare with.

## Resources (please read first)

The H100 side cannot get cards right now and the 2 x 4 queue is busy. This round needs **much
less**. Please ask for the smallest allocation that covers TP2:

| What | Value |
| --- | --- |
| GPUs | **2 H100 on one node** (the H100 nodes are NV6 between every pair, so any two work) |
| CPUs / memory | 16 cores, 128 GB |
| Time | **1 h 30 min** (B200: about 15 min for build + tests + 19 runs) |
| Disk under `<WORK>` | about 30 GB: downloads 11 GB, slice 9 GB, build and Triton cache 5 GB |
| Exclusive node | not needed; the GPUs must be idle (S0 stops with rc 96 otherwise) |

The tool runs each SGLang engine in its own process group and kills only that group. Nothing
`pkill`s, so other jobs on the node are safe.

**If only one H100 is free,** run with `TPS=1` on 1 GPU (about 45 min, 10 runs). Later run `TPS=2`
on 2 GPUs (about 1 h, 9 runs) with the same `<OUT>`. S1 and S2 are skipped when already done.
This round needs nothing from the 2 x 4 queue and can go in any free 1-GPU or 2-GPU slot.

## Trees

| Tree | Commit | What |
| --- | --- | --- |
| `A` | `FETCH_HEAD~2` = `3a1675b4a` | the adapter (5 commits on `test-qwen36-miles` `09f2cd967`). The B200 round ran at `f9e74e5c0`; `3a1675b4a` only adds docs and the chart tool, with no runtime change |
| `B` | `FETCH_HEAD~1` = `8b2098047` | `A` plus the GDN operators (`rl_engine/ops/linear_attn`, `rl_engine/backends/shared/triton/linear_attn`, `rl_engine/contracts/operators/gdn.py`) from `feat/rfc642-gdn-ops` `c7094a661`. This is exactly the overlay the B200 GDN rows used |

`rl_engine._C` (needed by the TP2 logprob capture) is built in S2, in a throwaway export of `A`.
It is built with `-std=c++20`: RL-Kernel builds with C++17, and torch 2.14.1 needs C++20. The
B200 round built it the same way. The built `.so` is copied into both worktrees as an untracked,
git-ignored file, so neither worktree changes. **No `pip install`.**

## Environment

- **Image:** the miles image already imported for the miles Inkling-2 round
  (`radixark/miles:inkling-2-mini`, digest `sha256:0a106222…`). It has SGLang
  `0.5.24.dev105+g6840aa6` in `/sgl-workspace/sglang` (the miles round recorded that checkout as
  `99f0be56`), sglang-kernel 0.4.11 without FA3, torch `2.14.1+cu130`, and the CUDA 13.0 driver
  requirement. Change nothing in it.
- **SGLang under test:** `sgl-project/sglang` branch `sglang-miles`, commit
  `297e54fd105e974cdf401e5b4d20253a22c16f90`. It is put **in front of** the image's SGLang through
  `PYTHONPATH=<SGL>/python`, not installed. The adapter checks the SHA-256 of 15 SGLang source
  files and accepts only this commit (`8a300d05…`). The last run checks that the image's own
  SGLang is refused.
- **Weights:** `Qwen/Qwen3.6-35B-A3B` at revision `345d467b117d1fd5eda9b879a5988de9ae5f47a7`,
  shards 1, 2, 3 and 26 plus configs and tokenizer. S1 checks the index and every shard against
  `configs/models/qwen3_6_35b_a3b.json` before slicing.

## Prepare (login / CPU node with internet, outside the image)

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc642-sglang-20261202
git worktree add --detach <A> FETCH_HEAD~2 && git -C <A> log -1 --format='%H %s'    # 3a1675b4a…
git worktree add --detach <B> FETCH_HEAD~1 && git -C <B> log -1 --format='%H %s'    # 8b2098047…
git worktree add --detach <H> FETCH_HEAD                                            # this README + scripts
git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git <SGL>
git -C <SGL> checkout 297e54fd105e974cdf401e5b4d20253a22c16f90   # a full checkout, not sparse
bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/fetch.sh <CKPT> > <OUT>/fetch.sha256
```

All of `<A> <B> <H> <SGL> <CKPT> <FIX> <OUT>` must be under `<WORK>` (mounted in the container).
So must `<REPO>`, because the worktrees point back to it. `<FIX>` is an empty directory name for
the slice. `mkdir -p <OUT>` first.

`<SGL>` must be a full checkout. A sparse one, with only `python/sglang/srt`, makes every engine
fail at start with `No module named 'sglang.srt.utils.device'`. The B200 dry run hit this.

## Run (1 node, 2 H100; or 1 H100 with `TPS=1`)

Same launch pattern as the miles round (pyxis/enroot, home not mounted). Example:

```bash
sbatch --job-name=exp --nodes=1 --ntasks=1 --gres=gpu:h100:2 --cpus-per-task=16 --mem=128G --time=01:30:00 \
  --output=<OUT>/job.log --wrap "srun --container-image=<MILES_IMAGE_SQSH> --container-mounts=<WORK>:<WORK> \
  --no-container-mount-home --container-writable --container-workdir=/root \
  bash -c 'export HOME=/root A=<A> B=<B> SGL=<SGL> FIX=<FIX> CKPT=<CKPT> OUT=<OUT> TPS=\"1 2\" TMPDIR=<OUT>/tmpwork/tmp; mkdir -p \$TMPDIR; \
  bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/run_h100.sh'"
```

Use your own partition and account lines. Unset any inherited `SLURM_CPUS_*` in the launching shell,
as in the miles round. `TMPDIR` must be short: vLLM/SGLang IPC socket paths fail on long `TMPDIR`s.
If `<OUT>` is long, use a node-local short path for `TMPDIR` instead.

`run_h100.sh` runs these stages:

- **S0:** environment, `nvidia-smi`, `topo -m`, and both worktree heads and `git status`. It stops
  with rc 96 if a visible GPU already uses more than 1 GiB. On a network filesystem, the first
  `git status` of a fresh worktree can take a few minutes.
- **S1:** the slice (only if `<FIX>/fixture.json` is missing).
- **S2:** the `_C` build, `_C` import check, unit tests in `A` and in `B`.
- **S3:** the engine runs, then `scripts/summarize.py` writes the path-free `S3/summary.json`.

Then run the redaction:

```bash
A=<A> B=<B> SGL=<SGL> FIX=<FIX> CKPT=<CKPT> OUT=<OUT> \
  bash <H>/h100-handoff/rfc642-sglang-20261202/scripts/redact.sh <OUT>/job.log <RES>/results/T46r2
```

Read `<RES>/results/redaction-leftovers.txt`, fix every hit by hand, and do not commit that file.
Then run the coordinator's scanner over the results commit.

## Rules (unchanged)

- Detached worktrees. `git status --porcelain --untracked-files=no` of `A` and `B` must be empty
  before and after (S0 records both).
- Change no file, test or bound. Install nothing. Pass only the arguments written here.
- Report failures as they are, with logs, in `<OUT>/not-green-attempts/` (copied by `redact.sh`).
  A rerun gets a new `<OUT>`.
- Push only the results branch. No PR, no comment.
- Redact cluster, job, node, user, environment name, paths, IPs, PCI ids, GPU UUIDs, UID/GID and
  email. `git add -f` the logs. `git commit -s`, no AI lines.

## Expected

**S0.** Torch `2.14.1+cu130`, 2 (or 1) x H100, `A` = `3a1675b4a…`, `B` = `8b2098047…`,
`SGL` = `297e54fd…`. Both status lines empty, before and after.

**S1.** `fixture.json` must equal `reference/b200-fixture.json`:

- `tensors` 405;
- `tensor_names_sha256` `92509ac7…`;
- `model_safetensors_sha256` `c407f1df…`.

The slice copies tensor bytes, so the hashes must be identical. If not, stop and report.

**S2.**

- `build rc=0` and `_C available True`.
- `tests-A.txt`: 39 passed, 3 skipped. The skips are the GDN GPU tests, because `A` has no GDN
  operators.
- `tests-B.txt`: 42 passed.
- B200 got the same counts. Any failure is a finding; keep the log.

Round 1's runbook passed a full dry run on 2 x B200 (fresh worktrees and slice, `_C` build,
tests, 19 runs, `redact.sh`). Round 2's dry run produced the current `reference/b200-*` (Triton
pinned).

**S3.** 19 runs (10 with `TPS=1`, 9 with `TPS=2`). Compare `S3/summary.json` with
`reference/b200-summary.json`. `reference/b200-runs.md` and `reference/b200-coverage.md` are the
same B200 runs as tables, and `reference/b200-coverage.png` is the chart.

These must hold on H100. Otherwise it is a failure; keep the logs:

- **Round 2 preflights.**
  - `S3/preflight-gate.txt` has `imported_from_overlay: true`, `digest` `8a300d05…` and
    `refusal: null`.
  - `S3/preflight-engine.txt` has `engine_started: true` and `full_attn_backend_class`
    `TritonAttnBackend`.

- every run has `checks.pass` = `true`, and no run is listed in `S3/missing.txt`;
- the non-refused runs have:
  - readback clean on every rank;
  - 49 forwards;
  - 59 sites for observe and 61 for partial;
  - the same `implementations` counts as B200 (e.g. `tp1-partial-gdn`: GDN operator 3, RoPE
    operator 1, `native: FusedMoE…` 4);
- `engine_config.full_attn_backend_class` is `TritonAttnBackend` on every rank of every
  non-refused run, as on B200;
- `batch_repeat` is 64/64 bitwise in every run (H100 is deterministic run to run);
- at TP2, `capture_identical_across_ranks` is `true`;
- the strict runs refuse:
  - `tp*-strict` names `gdn_recurrence (Task 23, 24…`;
  - `tp*-strict-gdn` no longer lists the GDN families but names `projection (Task 12…`;
- `tp1-observe-image-sglang` is refused with `source digest 17e5b35b… is not a validated
  revision`.

Report these as they come. They are measurements, not pass/fail:

| Value | B200 |
| --- | --- |
| RoPE shadow vs SGLang's fused QK-norm/RoPE/gate kernel, bitwise q / k / gate out of 49 calls | TP1 43 / 47 / 49, GDN TP1 41 / 46 / 49, TP2 47 / 49 / 49, GDN TP2 45 / 49 / 49; differences at most 1 BF16 ulp. TP1 q was 42 or 43 in different B200 jobs |
| Captured logprob vs SGLang sampler, bitwise out of 144 | 0, max abs diff about 0.03 (SGLang's sampler uses BF16 logits) |
| `batch_vs_single` (request 0 alone vs in the batch of 4, bitwise rows out of 16) | native TP1 16 (all observe/partial variants), native TP2 0, GDN TP1 4 (same tokens with Triton; different tokens with TRT-LLM MHA in round 1), GDN TP2 0 with different tokens |

The GDN TP1 row is the open finding from B200. A per-request trace put the batch dependence in
the `b` input of the GDN. `b` comes from SGLang's native `in_proj_ba` BF16 GEMM, which is not
batch-invariant between M=1 and M=4. SGLang's own GDN rounds beta to BF16, which hides this;
the FP32-beta profile shows it. Whether H100's GEMM shows the same, more or less is the result we
want from this row.

## Return

Branch `handoff/h100-rfc642-sglang-results-20261202` on the fork, redacted as above, with
everything under `results/T46r2/` for round 2 (round 1 is `results/T46/`):

- `S0/` (`env.txt`, `status-after-*.txt`);
- `S1/` (`fixture.json`, `slice.log`);
- `S2/` (`build.tail.log`, `so.sha256`, `c_check.txt`, `tests-A.txt`, `tests-B.txt`);
- `S3/summary.json`, `S3/preflight-gate.txt`, `S3/preflight-engine.txt`, `S3/preflight-engine.log`,
  plus `S3/missing.txt` if it exists;
- `binaries.sha256` (from `redact.sh`), with `check_binaries.sh` passing before and after the push;
- `job.log`, plus `fetch.sha256` (copy it in by hand);
- `not-green-attempts/` if any.
