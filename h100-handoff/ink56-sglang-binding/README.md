# This round: TAG `p1192-r1` (RL-Align/RL-Kernel#1192): bit check of the strict SGLang rollout on H100

Read this section first; it overrides the `p1029-r1` text below wherever they differ. The scripts, stages,
pass rules and redaction rules are unchanged.

**Why.** #1192 removes the per-decode-step temperature read-back. Its bit check against the `forward_full`
recompute has run on B200 (S0-S7 `ALL_PASS`, 0 bit mismatches; S7 405.6 tok/s before, 433.3 after) but not on H100.

**Tree.** Code under test: `6ac506b81` (the parent of this handoff commit; it changes only this folder).
Comparison tree for the S7 "before" run: `ec352e334` (its ancestor, fetched with it). Make it a second detached
worktree `<Wb>` and copy this folder into it untracked: `git worktree add --detach <Wb> ec352e334` then
`cp -r <W>/h100-handoff <Wb>/`.

**Runs** (4 x H100, one card per slot, nothing else on those cards; about 1 h, ask for 2 h; substitute
`p1192-*` for `p1029-r1` everywhere):

1. From `<W>`: `run_parallel.sbatch S0+S1+S6:0 S2:1 S3+S4:2 S5:3` with `W=<W>`, `TAG=p1192-r1`.
2. Then, alone, one after the other on the same node and the same card:
   `run_parallel.sbatch S7:0` with `W=<Wb>`, `TAG=p1192-b1` (before), and with `W=<W>`, `TAG=p1192-a1` (after).
   `THIS_DIR` is the folder inside the worktree of that run.

**Pass.** S0: `CHECKPOINT_IDENTICAL` and 48 visits. S1-S6 (TAG `p1192-r1`) and both S7 runs: `gate.txt` ends
`ALL_PASS` (bit_mismatch 0, token_mismatch_rows 0 in every recompute set of the strict stages). Report the two
S7 `INFO throughput` tok/s values; they are not gated.

**Send back.** A local results branch `handoff/h100-ink56-sglang-p1192-results-20261217` with everything under
`results/ink56-sglang/p1192-r1/` (the S7 pair as `S7-before/` and `S7-after/`), same file list as below plus
`SUMMARY.md`. `git commit -s`, no AI lines. **Do not push** until the coordinator says so.

---

# H100 handoff: INK-54 / INK-56 P3, strict SGLang rollout for Inkling-2-Mini, rerun on the strict-model PR (TAG `p1029-r1`)

**This round: `TAG=p1029-r1`.** Every output path is derived from it: run directories
`<WORK>/runs/ink56-sglang-<stage>-p1029-r1/`, results under `results/ink56-sglang/p1029-r1/<stage>/`.
The previous round (`TAG=r1`, results `results/ink56-sglang/S0` … `S7`, handoff `c75ebf46f`) was green on
every stage; this one reruns the same stages, unchanged, on the binding rebased onto the strict-model PR head
(see Tree). A rerun of a stage in this round gets `p1029-r2`, and so on.

## Why

RFC #736 INK-56 needs the rollout-side and training-side selected-token logprobs to be bitwise equal. On the
rollout side, SGLang (the Miles image: SGLang `99f0be56` + Miles' partial-load patch, one TP1 engine per GPU)
must serve Inkling-2-Mini with the shared strict model (`rl_engine.models.inkling2.strict`). No SGLang or Miles
source is changed: SGLang loads `rl_engine.integrations.engines.rollout.sglang.inkling2_strict` through its own
`SGLANG_EXTERNAL_MODEL_PACKAGE`, and `RL_KERNEL_INKLING2_STRICT=1` turns strict on. The engine flags are the ones
Miles passes, except `--mem-fraction-static` (below).

This round shows on Hopper (SM90) that:

- **S1** the package is inert when strict is off: `passthrough` (package loaded, native model) gives the same
  bits as stock SGLang;
- **S2** in strict mode the logprobs SGLang returns (prefill scores, and sampled tokens one at a time and 16
  concurrent, before and after a Miles-style `update_weights_from_tensor`) equal the strict model's
  `forward_full` recompute of the whole sequence **bit for bit**, every forward reports 48 logical visits, all
  `fallback_free`, and the 694 weight views SGLang hands the strict model equal the checkpoint bits;
- **S3** the same holds when every prompt is prefilled in 512-token chunks (extends that continue a cached
  prefix).

All bitwise checks compare H100 with H100.

| Stage | What | Hardware | Time (B200) | Time limit to ask |
|---|---|---|---|---|
| **S0** | versions, checkpoint identity, imports | 1 H100 | 3 min | 20 min |
| **S1** | native vs passthrough, same flags | 1 H100 | about 10 min | 1 h |
| **S2** | strict probe (16 prompts × 64 tokens) + `forward_full` recompute | 1 H100 | 40 min | 3 h |
| **S3** | strict with 512-token prefill chunks (4 prompts × 16 tokens) + recompute | 1 H100 | 10 min | 1 h |
| **S4** | as S2 under `ARITH=v2` (tensor-core GEMM, Triton attention and MoE) | 1 H100 | 10 min | 1 h |
| **S5** | as S4 with SGLang's decode CUDA graphs (`RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH=1`) | 1 H100 | 6 min | 1 h |
| **S6** | as S2 under `ARITH=v3` (v2 + fused tree norms, full-table LM-head logprob) | 1 H100 | 10 min | 1 h |
| **S7** | as S6 with decode CUDA graphs | 1 H100 | 6 min | 1 h |

One idle H100 per stage, nothing else on that GPU. No 1×4 or 2×4 allocation is needed. S2 and S3 run the
strict model's v1 kernels (correct, slow: about 120× below native throughput on B200). Speed is reported, not
gated.

## Tree

Code under test: `pr/ink56-sglang-binding` (`a7f27a938`); the commit after it changes only this folder. It is
the strict-model PR head `258306da1` (RL-Align/RL-Kernel#1029, on the ops, WS1-kernels and strict-attention PR
heads) plus the binding: the same binding files as the previous round's `08f7506c8`, a type annotation, and
readback lines that now name the strict kernel ids (`kernels`). Against the previous round's strict model
(`2fbdf156c`) the PR head changes the MoE kernel id (it follows the MoE arithmetic contract, so a
`torch._grouped_mm` reuse tag shows up in it) and names the attention PR code in the attention kernel id; no
gate compares a kernel id string, the gates report them (`INFO kernel ids`) and require one set per stage. Every strict
stage sets `RL_KERNEL_INKLING2_ARITH` explicitly (S2/S3 `v1`, S4/S5 `v2`, S6/S7 `v3`) for the engine and the
recompute alike; the contract's default is `v2`. The trainer side (Miles FSDP2 + EP8) is another handoff; the runbook loads
this package with `SGLANG_EXTERNAL_MODEL_PACKAGE` directly and does not need the trainer's bootstrap.

**B200 reference**: this handoff's dry run on this tree (one 4-GPU step, `MEM=0.80`, the commands below),
inside the Miles image: Python 3.12.16, torch 2.14.1+cu130, Triton 3.8.0, SGLang `99f0be56` + partial-load
patch, Miles `1e1d3fe8`. The strict kernels' bits depend on the Triton version; the gates hold for the image's
toolchain, which is the one H100 uses too. `env.txt` (S0) must show Triton 3.8.0; if not, report it as a
deviation.

| Stage | ARITH | Result | Generated tok/s (16 × 64) | Time |
| --- | --- | --- | --- | --- |
| S0 | – | `CHECKPOINT_IDENTICAL`, package loads, 48 visits | – | 1 min |
| S1 | – | `ALL_PASS` (native vs passthrough single requests bitwise) | native 909, passthrough 915 | 6 min |
| S2 | v1 | `ALL_PASS`, 8 recompute sets + 3 solo-vs-concurrent sets 0 bit mismatches, 2,281 forwards fallback-free | 8.2 | 33 min |
| S3 | v1, 512-token chunks | `ALL_PASS`, 8 sets 0 bit mismatches, 62 chunk batches | (4 × 16) 3.4 | 9 min |
| S4 | v2 | `ALL_PASS`, 11 sets 0 bit mismatches | 104 | 9 min |
| S5 | v2, decode graph | `ALL_PASS`, 11 sets 0 bit mismatches, 2,205 graph replays | 293 | 7 min |
| S6 | v3 | `ALL_PASS`, 11 sets 0 bit mismatches | 124 | 9 min |
| S7 | v3, decode graph | `ALL_PASS`, 11 sets 0 bit mismatches, 2,205 graph replays | 398 | 6 min |

Kernel ids the readback recorded (one set per stage; S5 = S4, S7 = S6; the `ptxas=` part is B200's, H100
reports Triton's own SM90 ptxas):

- v1: `attention=rl_engine.inkling2.strict_attention.reference[tile64,det_gemm_fp32 qk/pv,pair-tree denom]`,
  `moe=rl_engine.inkling2.strict_moe.reference[expert_rows via det_linear]`,
  `gemm=rl_engine.triton.det_gemm_fp32[64x64x32,no-split-k,ieee]`;
- v2 and v3: `attention=rl_engine.triton.inkling2_attention[ebbf10913,varlen+paged,bf16-out,fused-sink-gate]`,
  `moe=rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge+bf16-experts=torch._grouped_mm[cutlass,no-split-k]`,
  `gemm=rl_engine.triton.inkling2_rowwise_tc_gemm[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order;cast-in-epilogue]+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]`.

On SM90 the `torch._grouped_mm` tags may differ (the library path is chosen per architecture); the gates do not
compare ids, report what `INFO kernel ids` prints.

`stage.sh` itself is dry-run on B200 before the push (see the end of this README).

## Rules

- Detached worktree. `git status --porcelain --untracked-files=no` must be empty before and after. Change no file.
- **Install nothing.** Everything runs inside the Miles image already imported for the miles handoff
  (`<WORK>/images/miles-inkling2-mini.sqsh`, from `radixark/miles:inkling-2-mini`
  `amd64 sha256:0a106222fae2ac646cbd8ca69b2d883dcd1da866b29d0b322e1bcbbbd8f789fa`, checked in that handoff's H0).
  `PYTHONPATH` points at the worktree; no `pip install`, no `setup.py` build (`rl_engine._C` is not used; the
  strict kernels are Triton and compile for SM90 on first use, into the run directory).
- Each stage on its own GPU (one job per stage, or several pinned stages in one step, see Setup). `stage.sh`
  refuses to start if its GPU holds more than 1 GiB (exit 96: not a result; rerun on an idle GPU with a new `TAG`).
- **Report failures as they are.** Change no script, bound or size. Move a failed run's directory unchanged to
  `results/ink56-sglang/p1029-r1/not-green-attempts/<stage>-<TAG>/`, then rerun only with a new `TAG`.
- Push only the results branch. No PR, no comment.

## H100 differences from B200

- **Memory**: B200 runs used `--mem-fraction-static 0.55` (the Miles flag). On 80 GB that does not even hold the
  50 GB BF16 weights, so every probe here appends `--mem-fraction-static 0.80` (the value the miles H100
  baseline used, `MEM` in `stage.sh`), for native, passthrough and strict alike. This is a deviation of one
  argument; report it. The strict model reads SGLang's weights in place (no second copy), so 0.80 leaves about
  15 GB for the reference kernels' temporaries. An out-of-memory error is a result: report it, change nothing.
  The `forward_full` recompute runs after the server has stopped, packing at most 8,192 tokens per call.
- **Attention backend**: Inkling2's native SGLang model asserts the `fa4` backend; the miles H100 handoff ran the
  same image with `--attention-backend fa4` on these GPUs. S1 records whether native/passthrough start on SM90.
  Strict mode does not call FA4 (the strict model has its own attention), but SGLang still builds the backend.
- **Triton**: first SM90 compile of the strict kernels inside SGLang (det_gemm FP32 tile, row RMSNorm,
  batch-invariant logprob, reference attention/MoE). The ink56-strict-model handoff checks the model alone.
- **TP**: TP1 only (Inkling2 SGLang TP > 1 needs NVLink multicast, absent on these nodes; the binding is TP1).

## Setup

Placeholders: `<REPO>` a clone of the fork; `<W>` the detached worktree; `<WORK>` the miles handoff's work
directory (`models/Inkling-2-Mini-bf16`, `images/miles-inkling2-mini.sqsh`, room for about 2 GB of outputs);
`<THIS_DIR>` = `<W>/h100-handoff/ink56-sglang-binding`.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git <handoff branch>
git worktree add --detach <W> FETCH_HEAD
cd <W> && git log -3 --format='%H %s'
SB="sbatch <site partition/account/time options>"
```

Each stage needs one GPU. Two ways to run them (both use the same `scripts/stage.sh`; outputs go to
`<WORK>/runs/ink56-sglang-<stage>-<TAG>/`, `stage.log` holds everything printed):

- **One GPU per job**: `$SB --export=ALL,W=<W>,WORK=<WORK>,TAG=p1029-r1 <THIS_DIR>/scripts/run_stage_1gpu.sbatch <stage>`.
- **Several stages in one multi-GPU step** (a 1×4 or 2×4 allocation; no `--overlap`):
  `$SB --gres=gpu:4 --export=ALL,W=<W>,WORK=<WORK>,TAG=p1029-r1 <THIS_DIR>/scripts/run_parallel.sbatch S0+S1+S6:0 S2+S7:1 S3+S4:2 S5:3`.
  `<stages>:<slot>` runs those stages one after another on the slot-th GPU of the step (`+` chains them); the
  slots run in parallel. `run_parallel.sh` pins each stage with `CUDA_VISIBLE_DEVICES=<physical index>`
  (`CUDA_DEVICE_ORDER=PCI_BUS_ID`), so SGLang, the probe and the recompute use only that GPU, and gives each GPU
  its own SGLang port (`31000 + 211 × index`). Inside an existing step the same works by hand:
  `CUDA_VISIBLE_DEVICES=<index> W=... WORK=... THIS=... TAG=... bash <THIS_DIR>/scripts/stage.sh <stage>`.

`stage.sh` refuses to start (exit 96, not a result: rerun on an idle GPU with a new `TAG`) if its GPU already
holds more than 1 GiB; with a pinned GPU only that GPU is checked (`nvidia-smi -i <index>`), and torch must see
exactly one device. The probe prompts are `reference/prompts.json`: the first 32 distinct prompts of a native
Miles GRPO rollout (B200 baseline step 0), tokens and response lengths only.

## S0: environment, checkpoint, imports

**Expected** (`stage.log`, `env.txt`): an H100 with compute capability 9.0; `sglang 99f0be56…` with the
partial-load patch as the only local change (`sglang-local.diff`, one file `python/sglang/srt/models/inkling2.py`);
`miles 1e1d3fe8…`; `CHECKPOINT_IDENTICAL`; `package ['Inkling2LoopForConditionalGeneration'] visits 48`.
If the checkpoint differs or an import fails, **stop and report**.

## S1: native vs passthrough

Two probes on the same GPU (stock SGLang, then the package with `RL_KERNEL_INKLING2_SGLANG_MODE=passthrough`),
then `compare`. Each probe: 16 prompts scored one at a time and 16 concurrent, 16 sampled continuations
(temperature 1, fixed `sampling_seed`, 64 tokens) one at a time and 16 concurrent, a 16-request throughput run,
one Miles-style weight update (pause, flush, `begin_weight_update`, a `flattened_bucket` update of five tensors
including a packed `qkvr` shard and an AttnRes query, one bucket per tensor, `end_weight_update`, continue), then scores and samples again.

**Pass** (`gate.txt` ends with `ALL_PASS`):

- `passthrough package active` in the server log;
- **bitwise**, native vs passthrough: `prefill_solo`, `gen_solo`, `prefill_solo_upd`, `gen_solo_upd` all
  `bit_mismatch 0`, `token_mismatch_rows 0`;
- every weight-update call succeeded in both probes.

Information only: the concurrent rows (`prefill_conc16`, `gen_conc16*`). Native SGLang's concurrent batches
depend on request arrival, so they differ run to run: on B200 two native runs differed from their own solo
scores in 1,302 and 5,938 of 93,358 values. Throughput of both probes.

## S2: strict

The same probe with `RL_KERNEL_INKLING2_STRICT=1`, plus `RL_KERNEL_INKLING2_SGLANG_VERIFY_WEIGHTS` (weight views
vs checkpoint), `RL_KERNEL_INKLING2_SGLANG_ROUTES_DIR` (per-forward `[rows, 48, 8]` routes) and
`RL_KERNEL_INKLING2_READBACK_DIR` (one JSON line per forward). Then `recompute` runs `forward_full` on every
probed sequence (the trainer's whole-sequence recompute; on the checkpoint, and on the checkpoint with the same
five rescaled tensors for the post-update sets) and counts FP32 bit mismatches against what SGLang returned.

**Pass** (`gate.txt` ends with `ALL_PASS`):

- `strict package active`, `CUDA graphs disabled`, no scheduler exception;
- `weight views == checkpoint`: 694 tensors checked, none mismatched;
- readback: every forward `logical_visits 48`, `complete`, `fallback_free`; every line's `arith` is the
  staged one; every line names its kernel ids (`kernels`) and the stage has one set of them (printed as
  `INFO kernel ids`);
- **bitwise**, all 8 recompute sets (`prefill_solo`, `prefill_conc16`, `gen_solo`, `gen_conc16`, `gen_tput`,
  `prefill_solo_upd`, `gen_solo_upd`, `gen_conc16_upd` vs `forward_full`): `bit_mismatch 0`,
  `token_mismatch_rows 0`;
- **bitwise**, strict solo vs 16 concurrent (prefill, sampling, sampling after the update);
- every weight-update call succeeded; routes were written.

Information only: throughput and per-phase seconds (`INFO` lines), peak memory (the closing `nvidia-smi` line).

## S4, S5: ARITH v2, eager and with decode CUDA graphs

The S2 probe and recompute under `ARITH=v2`. S5 also keeps SGLang's decode CUDA graphs
(the Miles flags capture them; the strict decode is graph-capturable), so most decode
steps are graph replays whose readback lines are written outside the graph.

**Pass**: as S2, plus for S5 `decode CUDA graphs replayed` (readback lines with
`graph_replay`). Information: throughput (B200 dry run on this tree: v2 eager 104 tok/s,
decode graph 293 tok/s, native 909 tok/s).

Nothing extra is pinned on H100: the binding's ptxas pin concerns Blackwell
(`TRITON_PTXAS_BLACKWELL_PATH`) only; the engine and the recompute both use Triton's own
ptxas for SM90.

## S6, S7: ARITH v3, eager and with decode CUDA graphs

As S4/S5 under `ARITH=v3`. **Pass**: as S4/S5. The v3 message gate's output norm is
ptxas-sensitive (an ops-kernels hardening is pending): within this stage the engine and
the recompute use the same ptxas (on SM90 Triton's own for both), which is all the gate
needs. Report the kernel id's `ptxas=` build from `server_strict.log` / `readback/`.

## S3: chunked prefill

Strict, 4 prompts × 16 tokens, with `--chunked-prefill-size 512` appended, so every prompt runs as several
extends whose later chunks continue a cached prefix (KV pages and conv state carried between forwards).

**Pass**: as S2 for the recompute rows, readback, weight views and update; plus `prefill ran in 512-token chunks`.

## What to send back

Results branch `handoff/h100-ink56-strict-results-20261204` (shared by every INK-56 handoff), everything under
`results/ink56-sglang/p1029-r1/` and nowhere else (the previous round's files stay as they are). Redact everything: cluster, job, node, partition, account, user,
`/home/...`, `/data/...` and `<WORK>` paths, IPs, PCI ids, GPU UUIDs, UID/GID, email; hosts become `node-a`. Copy
binary files byte for byte and check that they still load (`torch.load`). `git add -f`, `git commit -s`, no AI lines.

- `results/ink56-sglang/p1029-r1/S0/`: `stage.log`, `env.txt`, `gpu.txt`, `sglang-local.diff`, `checkpoint.diff` (empty
  if identical).
- `results/ink56-sglang/p1029-r1/S1/`: `stage.log`, `gate.txt`, `compare.json`, `native.pt`, `passthrough.pt`,
  `server_native.log`, `server_passthrough.log`.
- `results/ink56-sglang/p1029-r1/S2/`: `stage.log`, `gate.txt`, `recompute.json`, `self_compare.json`, `strict.pt`,
  `server_strict.log`, `readback/`, `routes/` (if over 200 MB, send the first and last 20 files and the count).
- `results/ink56-sglang/p1029-r1/S3/`: `stage.log`, `gate.txt`, `recompute.json`, `strict.pt`, `server_strict.log`,
  `readback/`.
- `results/ink56-sglang/p1029-r1/S4/` … `results/ink56-sglang/p1029-r1/S7/`: as S2.
- Never send `triton-cache/` or `tmp/`. With `run_parallel.sbatch`, also send each stage's
  `ink56-sglang-<stage>-<TAG>.console` next to its `stage.log`.
- `results/ink56-sglang/p1029-r1/not-green-attempts/<stage>-<TAG>/`: any failed run, unchanged apart from redaction.
- `results/ink56-sglang/p1029-r1/SUMMARY.md`: versions; pass/fail per stage and gate; S1/S2/S3 throughput and seconds;
  peak memory; how the stages were placed (one job each, or slots of one step); every deviation from this README
  (at least `--mem-fraction-static 0.80`).

## Checked before handoff

- Dry run of S0-S7 on this tree (`a7f27a938` + this folder) in one 4-GPU B200 step, from a detached worktree,
  `MEM=0.80`, `TAG=p1029-dry1`, `run_parallel.sbatch S0+S1+S6:0 S2+S7:1 S3+S4:2 S5:3`: every stage `ALL_PASS`
  (the table above), 39 min in all; each stage on its own GPU and port (31000 + 211 × index). On B200 the
  binding pins CUDA 13.0's ptxas for the engine and the recompute.
- CPU tests of the package (`tests/integrations/inkling2/test_sglang_strict_package.py`) 7 passed; pre-commit
  and mypy clean on the binding's files.
- Previous round (binding `08f7506c8` on strict model `2fbdf156c`, handoff `c75ebf46f`): B200 dry run and H100
  S0-S7 all `ALL_PASS` (H100 tok/s: native 523, v1 6.0, v2 58.5 / 241.8 graph, v3 72.8 / 302.3 graph).
