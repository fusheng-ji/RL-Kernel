# H100 handoff: Kimi-K3.1 pipeline parallel (PP2/PP4/PP8), SM90 cells (2026-12-08)

## Why

RFC RL-Align/RL-Kernel#924 item 33 (`pp2_pp4_pipeline`, draft PR #1006). A Kimi-K3.1 decoder is split into
pipeline stages. Each stage boundary carries the hidden state plus the AttnRes block state
`block_residual [T, k, H]`.

The check: every split must give the same bits as the unsplit model (PP1). That covers:

* eval, train and post-update selected-token logp;
* every LoRA gradient;
* the updated adapters and the adapter-sync digests.

This is done on B200, on one node and on two. This handoff repeats the matrix on H100.

* H100 bits are their own qualification. Compare H100 cells only with H100 PP1, never with B200 bits.
* No SM90-only kernel is involved. The strict kernels (AttnRes #935, KDA #930, SiTU-GLU #931, LoRA #968,
  checksum #970) are plain CUDA, built for the visible GPU. No SM90 build flag is needed.

**Code:** `<RLK>` = RL-Kernel at this README's commit. Its parent is the PR head `k31/pp2-pp4-pipeline`
(3d2befc49), which carries merges of the open PRs it builds on (#930, #931, #935, #953, #967, #968, #970).

**Scripts:** use only these:

* `h100-handoff/k31-33-pp-20261208/run.sh`, which wraps the following;
* `tools/validation/distributed/ws2_k31_pp_matrix.py` and `ws2_k31_pp_compare.py`;
* `h100-handoff/k31-33-pp-20261208/redact.py`.

| Task | What | Hardware | Time (est.) |
|---|---|---|---|
| **H0** | build `<RLK>`; `_C` check; pipeline tests + the strict-kernel tests | 1 H100, node-a | 25 min (build 15-20) |
| **H1** | one-node matrix: PP1, PP2, PP4, 25-layer PP3/PP4, 6 negative controls | 4 H100, node-a | 25 min |
| **H2** | two-node matrix: PP2 (1 GPU/node), PP4 (2/node), PP8 (4/node), 25-layer PP4/PP8 | 2 x 4 H100, exclusive | 15 min |

Order: H0 -> H1 -> H2 (H2 needs H1's PP1 as its reference). H0 and H1 need only node-a, so they fit a
single-node slot. Each cell is capped at 900 s by `run.sh`. The whole run takes about 70 min.

**Memory (80 GB):** the largest cell here peaked at 60 GiB per GPU on B200: `pp2_block_gpipe` and
`pp3_l25_block`. The B200 cell `pp2_l25_mid` (GPipe, 89 GiB) is left out on purpose. Do not add it.

**Not covered:**

* PP x TP: TP is not on this branch (item 31 = #1005);
* the real 93-layer checkpoint (item 29);
* routed MXFP4 experts.

## Rules

Same as the other handoffs:

* Clean tree before and after. GPUs idle at start. Install nothing. Use the RL-Kernel H100 env (torch
  2.13.0+cu130, Triton 3.7.1); the Miles image is not needed.
* `run.sh` sets node-local, run-unique `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR`, plus
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` and `RL_KERNEL_REQUIRE_EXT=1`. Set no other variables.
* NCCL:
  * the code sets `NCCL_RUNTIME_CONNECT=0` for PP > 1 (#874), so do not override it;
  * for H2, pinning the interface (`NCCL_SOCKET_IFNAME`) is allowed. On B200 the first 2-node attempt failed
    in NCCL bootstrap with "No route to host" until the interface was pinned.
* Report failures as they are: keep the log, change nothing.
* Push only the results branch `handoff/h100-k31-33-pp-results-20261208`.
* Redaction as before. Nothing pushed may contain host names, node numbers, job ids, user names, absolute
  paths, PCI ids or GPU UUIDs.
* Commit with `git commit -s`. No AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-33-pp-20261208
git worktree add --detach <RLK> FETCH_HEAD
git -C <RLK> log -2 --format='%H %s'
```

`<OUT>` must be on a filesystem that both nodes see. In H2, the stages on node-b write their rank files next
to node-a's, and the comparison reads both.

## H0: build and tests (node-a, 1 GPU)

Build on the H100 node with ninja on `PATH`; `setup.py` targets the visible GPU.

```bash
cd <RLK>
MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/H0-build.log 2>&1
CUDA_VISIBLE_DEVICES=0 bash h100-handoff/k31-33-pp-20261208/run.sh H0 <OUT> > <OUT>/H0.log 2>&1
```

**Pass:**

* `H0/env.txt` says `_C inside <RLK>: True | missing ops: none`, and the device is an H100 with cc (9, 0).
* `pp tests rc=0`: 53 tests (20 CPU stage-map tests + 33 single-GPU split tests). The split tests run
  every stage in one process and are bitwise against the unsplit model.
* `kernel tests rc=0`.

**B200 reference:** 53 pp tests passed. Kernel tests: 456 passed and 2 skipped (that set also includes the
hybrid-cache test, which is not run here).

## H1: one-node matrix (node-a, 4 GPUs)

```bash
cd <RLK>
bash h100-handoff/k31-33-pp-20261208/run.sh H1 <OUT> > <OUT>/H1.log 2>&1
```

The run covers these cells:

* 13 layers, all against `pp1`:
  * `pp1_repeat`;
  * PP2 cut at the block boundary 12, and PP2 cut mid-block at 6;
  * PP4 with cuts 3,7,12, and PP4 with cuts 4,8,11 (all mid-block);
  * each split in both GPipe and 1F1B.
* 25 layers, against `pp1_l25`:
  * PP3 with cuts 12,24;
  * PP4 with cuts 6,13,18 (1F1B). Here the `block_residual` gradient crosses the boundaries with k = 2.
* Controls on PP4 with cuts 3,7,12. Each perturbation is one BF16 step on one row.

**Pass:** every line of `H1.log` reads `<cell> rc=0 N ranks done`, and `H1/cmp` / `H1/cmp25` print:

| Cell | Expected |
|---|---|
| every `pp*` cell (incl. `pp1_repeat`) | `BITWISE`. All logp mismatch counts are 0, `LoRA grads unequal` 0, `adapters unequal` 0, `sync digests = PP1` True. |
| `ctl_wire_hidden` | `DIFF/REFUSED`, eval refused: `HandoffError ... forward 1<->2` |
| `ctl_wire_grad` | eval agreed with 0 logp mismatches; train refused: `HandoffError ... backward 2<->3` |
| `ctl_wire_dtype` | refused before any send: `WireSpecError ... hidden sent torch.float32 != expected torch.bfloat16` |
| `ctl_drop_state` | refused: `WireSpecError ... entries sent 0 != expected 1` |
| `ctl_stage_hidden` | handoffs agreed; `first_drift_eval` = `layer.7`, row 5 |
| `ctl_stage_grad` | handoffs agreed; eval/train logp 0 mismatches; `first_drift_train` = `layer.11.grad`, row 3 |

A control reports `rc=0`: refusals are recorded, not raised.

Also check `H1/cells/pp1/rank0.json`: `step.grad_norm` should be finite and `step.sync_roundtrip_equal`
should be true. The large post-update logp mismatch of the `ctl_stage_*` cells shows that the AdamW update
reaches the logp.

**B200 reference:** every `pp*` cell is BITWISE, and the controls behave exactly as in the table.

## H2: two-node matrix (2 x 4 H100)

Start the same command on both nodes at the same time. The cells run in the same order on each node, and
each cell uses `<PORT> + i` with a static rendezvous on node-a.

```bash
# node-a
cd <RLK> && H2_NODE_RANK=0 H2_MASTER=<NODE_A> H2_PORT=<PORT> \
  bash h100-handoff/k31-33-pp-20261208/run.sh H2 <OUT> > <OUT>/H2.node0.log 2>&1
# node-b
cd <RLK> && H2_NODE_RANK=1 H2_MASTER=<NODE_A> H2_PORT=<PORT> \
  bash h100-handoff/k31-33-pp-20261208/run.sh H2 <OUT> > <OUT>/H2.node1.log 2>&1
# afterwards, on node-a
cd <RLK> && bash h100-handoff/k31-33-pp-20261208/run.sh H2cmp <OUT> > <OUT>/H2cmp.log 2>&1
```

Cells:

| Cell | Layout |
|---|---|
| `x2_pp2_mid` | 1 GPU per node, cut 6 |
| `x2_pp4_a_{gpipe,1f1b}` | 2 per node, cuts 3,7,12 |
| `x2_pp8_even_{gpipe,1f1b}` | 4 per node, cuts 2,4,6,8,10,11,12 |
| `x2_pp4_l25_mid` | 25 layers, 2 per node, 1F1B |
| `x2_pp8_l25_even` | 25 layers, 4 per node |

The 13-layer cells compare against H1's `pp1`, and the 25-layer cells against H1's `pp1_l25`.

**Pass:** every cell has `rc=0` on both nodes, and every line of `H2cmp.log` reads `BITWISE`.

If NCCL init fails with "No route to host", or a cell hangs at init, rerun H2 with the interface pinned on
both nodes: `NCCL_SOCKET_IFNAME=<iface>` in front of the command. Keep the first attempt's logs under
`not-green-attempts/H2-<n>/`.

**B200 reference:** all six two-node cells run there are BITWISE, at 1, 2 and 4 GPUs per node.
`x2_pp8_l25_even` is new here.

## Return

```bash
python h100-handoff/k31-33-pp-20261208/redact.py <OUT> <RESULTS>/results
```

The script copies these, with absolute paths replaced and no `.pt` files:

* `H0/*.txt`;
* every `rank*.json`;
* every `summary.{json,md}` of H1/H2.

It then prints any string that still looks like a path, host or address. Fix those, then add:

* the tails of `H0.log`, `H1.log`, `H2.node*.log` and `H2cmp.log`, stripped of host names;
* the build log tail.

Push to `handoff/h100-k31-33-pp-results-20261208`. Commit with `git commit -s`.
