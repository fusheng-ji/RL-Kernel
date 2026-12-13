# H100 handoff: RFC #642 Task 25, GDN backward and state gradients, 1 H100 (2026-12-13)

## Why

RFC RL-Align/RL-Kernel#642 Task 25 (*Backward and state-gradient correctness*): the
convolution, gate and recurrence backward of the Gated DeltaNet layers of
Qwen3.6-35B-A3B must pass an independent reference and boundary tests. The forward
operators are Tasks 21-23 (PR #919, head `715cb65e0`). This tree adds the backward on
top of that head:

* `gated_delta_rule_recurrent`, `gdn_gates` and `gdn_qk_l2norm` become differentiable
  (`mixed_qkv`, `a`, `b`, `A_log`, `dt_bias` and the state bank, including the gradient of
  the final state and the pass-through for empty sequences and unused slots). The conv
  backward is Task 21's and is unchanged.
* No atomics. The forward kernel is unmodified; the backward replays from FP32 state
  checkpoints taken every 32 tokens and reverses with the state gradient in registers.
* The reference is a per-token FP64 PyTorch recurrence differentiated by autograd.

The operators are pure Triton: **no `setup.py` build and no `rl_engine._C`**. Every result so
far is from B200. This round qualifies the same code on one H100. All checks compare the
kernels with themselves, an FP64 oracle or the CPU reference **on the same device**. Bits may
differ from B200; that is not a failure.

**Code.** `<W>` is RL-Kernel at the parent of this README's commit,
`bad377ceff8683b3a4d2cde3cd514306d7612072`: #919's head `715cb65e0` plus two commits (the
backward, then its docs and the evidence script).

**Shape: 1 H100.** One card is enough and nothing needs the 2 x 4 queue. Any free single-GPU
slot works, including one GPU of a 4-GPU node shared with other work. The GPU must be idle
when the run starts (the script stops with rc 96 otherwise).

| Task | What | Hardware | Time |
|---|---|---|---|
| **T0** | environment, pin check, idle check | 1 H100 | 1 min |
| **T1** | `tests/ops/linear_attn` + `tests/reference/linear_attn` (273 tests) | 1 H100 | 3 min (B200: 1.5 min) |
| **T2** | `gdn_backward_check.py`: oracle, bitwise checks, edges, real-weight layers 0 and 1, timings up to 16384 tokens | 1 H100 | 3 min (B200: 35 s) |
| **T3** | comparison with the B200 reference (CPU) | any | seconds |

Whole run: about 10 minutes on a warm node, **30 minute limit**, 8 CPU cores, 64 GB host
memory. Peak GPU memory is below 10 GiB.

## Rules

* Detached worktree. `git status --porcelain --untracked-files=no` must be empty before and
  after (the script records both). Change no file.
* Report failures as they are: keep the logs in `not-green-attempts/`. Change no test, bound
  or tolerance. Install nothing.
* **Stop rules:** pin mismatch (rc 97) or a busy GPU (rc 96): stop and report, do not work
  around it. A failing T1 or T2 does not stop the run; T2 and T3 still run so the whole picture
  comes back. One retry is allowed only for an infrastructure error (node, container, network
  fetch of the weights); a test or gate failure is a result, never retried.
* Push only the results branch. No PR, no comment.
* Redaction: nothing pushed may contain host names, node numbers, job ids, user names, the
  cluster, partition or account names, absolute paths, IP addresses, PCI ids, GPU UUIDs or the
  hostname md5 prefix. Replace absolute paths with `<W>`, `<H>`, `<OUT>`, `<WEIGHTS>` or
  `<HOME>`. `redact.sh` does this and scans for leftovers; fix every hit by hand.
* Commit with `git commit -s`. No AI attribution lines.

## Environment and data

`<E>` = any environment with torch >= 2.13 and Triton >= 3.5 (the one of the earlier GDN
rounds is fine; B200 reference: torch 2.13.0+cu130, Triton 3.7.1, Python 3.12). Record what it
has (`T0/env.txt` does). vLLM, SGLang and fla are **not** needed. With vLLM 0.30.0 absent,
exactly one T1 test skips (`test_vllm_packed_decode_kernel_agrees_bitwise`) and 272 pass.

**Weights (T2 real-weight layers).** `Qwen/Qwen3.6-35B-A3B` at revision
`345d467b117d1fd5eda9b879a5988de9ae5f47a7`. Only `config.json`, `model.safetensors.index.json`
and shards `00001` and `00002` (5.3 GB) are needed; they hold the GDN tensors of layers 0 and
1. Use an existing copy (the earlier GDN rounds fetched the same files) or:

```bash
REV=345d467b117d1fd5eda9b879a5988de9ae5f47a7
for f in config.json model.safetensors.index.json model-00001-of-00026.safetensors model-00002-of-00026.safetensors; do
  curl -sSfL -o <WEIGHTS>/$f https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/$REV/$f; done
sha256sum <WEIGHTS>/model-0000[12]-of-00026.safetensors
# adee7bcb930aed22e0677e58d4873b48dadb1ed8001cb5c6a0487286eadb3478  model-00001-of-00026.safetensors
# 88f2dfd2b9e73e4b70be533dbf61bcfa3c9a0003758900fcbc9d9b96f5751d4b  model-00002-of-00026.safetensors
```

Without `WEIGHTS`, T2 skips the layer checks. That is a partial run: say so in the results.

## Checkout and run

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-rfc642-task25-20261213
git worktree add --detach <H> FETCH_HEAD                    # this README and the scripts
git worktree add --detach <W> FETCH_HEAD~1
git -C <W> log -1 --format=%H     # expect bad377ceff8683b3a4d2cde3cd514306d7612072
mkdir -p <OUT>
```

Run on the H100 node with one idle GPU visible (for example `CUDA_VISIBLE_DEVICES=<i>`), inside
the Python environment `<E>`:

```bash
W=<W> H=<H> OUT=<OUT> WEIGHTS=<WEIGHTS> PIN=bad377ceff8683b3a4d2cde3cd514306d7612072 \
  bash <H>/h100-handoff/rfc642-task25-20261213/run_task25.sh 2>&1 | tee <OUT>/job.log
```

The script writes `<OUT>/T0..T3`, uses a node-local, run-unique Triton cache (recreated per
run; a cache on a shared file system can race), and prints each stage's return code.

Stages:

* **T0:** `env.txt` (versions, device, `nvidia-smi`), `status-before.txt` / `status-after.txt`
  of `<W>`, the pin and idle checks.
* **T1:** `python -m pytest -v tests/ops/linear_attn tests/reference/linear_attn`.
  `test_gdn_backward.py` (32 tests) is the new part: FP64-autograd oracle at the Qwen3.6
  geometry and K = 48 / V = 40, BF16 and BF16-state, checkpoint-interval independence,
  packing independence, split-call handoff, empty sequences and unused slots, saturated gates,
  the conv -> gates -> recurrence chain, the checkpoint pass against the forward's states.
* **T2:** `benchmarks/operators/linear_attn/gdn_backward_check.py --long --weights <WEIGHTS>
  --layers 0 1` writes `T2/report.json` (`must_hold` flags, errors, sha256 values, timings).
* **T3:** `compare_b200.py` writes `T3/verdict.json` against `reference/b200-task25.json`.

## Pass gate

**Must hold** (each is a flag in the JSON, and the script's own exit status):

* T0: pin matches, GPU idle, clean tree before and after.
* T1: 0 failed. Expected 273 passed (272 passed + 1 skipped without vLLM 0.30.0).
* T2 `all_must_hold: true`, which is the AND of:
  * `oracle`: relative error against the FP64 autograd oracle below 2e-4 in FP32 and 1.5e-2 in
    BF16, for `dmixed_qkv`, `da`, `db`, `dA_log`, `ddt_bias` and `dstate`;
  * `determinism`: 5 repeated runs, checkpoint intervals 1 / 7 / 64 / 4096 against 32, a sequence
    packed versus alone, and a sequence split into three calls versus one are **bitwise** equal
    (input and state gradients; the split `dA_log` / `ddt_bias` agree within 1e-5 relative);
  * `edges`: empty sequences and unused slots return the incoming state gradient bit for bit;
    a zero-token call returns zero gradients;
  * `layers[0]` and `layers[1]`: real-weight chain gradients (hidden states, `in_proj_{qkv,a,b}`,
    conv weight, `A_log`, `dt_bias`, both initial states) within 1e-3 of FP64.
* T3 `verdict.json` has `"all_must_hold": true` (it repeats T2's flag).

**Reported, not pass/fail:**

* `flag_diffs_vs_reference` (empty if every flag matches the B200 reference);
* `tensor_bits_equal_to_reference`: whether the gradient / output / bank sha256 values equal
  B200's (they did across two separate B200 jobs; across devices they need not);
* the actual relative errors, and the timings (`perf_ms_reference_vs_this`).

A failed bitwise flag on H100 would be a real finding (for example a different reduction
layout between the forward and the replay kernels on SM90): keep the log, change nothing.

## B200 reference

Dry run of exactly these scripts at `bad377ceff8…` on one B200 (torch 2.13.0+cu130, Triton
3.7.1, CUDA 13.0): `273 passed in 93 s`; T2 `all_must_hold: true` in 34 s, all flags true.
Reference file: `reference/b200-task25.json`.

| Check | B200 |
|---|---|
| FP64 oracle, FP32 inputs, max relative error over the 6 gradients | 2.7e-7 |
| FP64 oracle, BF16 inputs and parameters | 2.9e-3 (output rounding) |
| Layers 0 / 1 real weights, max relative error over 9 gradients | 1.7e-6 / 1.8e-6 |
| 5 repeats, 4 checkpoint intervals, packing, split handoff | all bitwise |
| Split `dA_log` / `ddt_bias` vs one call | 7e-8 / 9e-8 relative |

Timings (ms; interval 32; peak = max allocated):

| Shape | forward | forward + backward | peak |
|---|---|---|---|
| 1 x 2048 | 4.5 | 27.8 | 0.8 GiB |
| 4 x 512 | 1.3 | 8.3 | 1.1 GiB |
| 1 x 16384 | 35.5 | 224.0 | 5.4 GiB |
| 4 x 4096 | 9.1 | 65.4 | 5.7 GiB |

Forward + backward is about 6 times the forward: the backward walks every token serially
(like the forward) and starts with one state-only pass for the checkpoints. It is a correctness
baseline; a chunked-scan backward matched to Task 24 is separate work.

## What only H100 can check

* That the bitwise properties hold on SM90 (same kernels, different compiler back end and
  schedule). The replay kernel and the forward kernel must pick the same reduction layout there
  too; at K = V = 128 they do on B200.
* The H100 timings and peak memory at 16384 tokens.
* That the real-weight chains stay within the oracle bound on SM90.

**Not covered:** the gated RMSNorm and projection GEMM backward (other tasks), a chunked-scan
backward for Task 24's forward, CP boundary-state transfer (Task 41), multi-GPU.

## Return

Redact, then push to `handoff/h100-rfc642-task25-results-20261213` (`<RES>` = a worktree of that
branch; create the branch from this one's tip if it does not exist yet):

```bash
W=<W> H=<H> OUT=<OUT> WEIGHTS=<WEIGHTS> WORK=<WORK> \
  bash <H>/h100-handoff/rfc642-task25-20261213/redact.sh <OUT>/job.log <RES>/results
```

* `results/T0` (env.txt, status files), `T1/tests.txt` and `rc.txt`, `T2/report.json`, `run.log`,
  `rc.txt`, `T3/verdict.json`, `job.log`, and `not-green-attempts/` if any.
* Fix every hit in `redaction-leftovers.txt` by hand and do not commit that file. Logs are
  force-added with `git add -f` where `.gitignore` hides them.
* `results/RESULTS.md`: one table with the columns task, status, pass/fail counts or the flag,
  and the first error line of anything not green; plus the H100 timing table in the shape of the
  B200 one above.
* `git commit -s`, no AI attribution lines. Push only the results branch.
