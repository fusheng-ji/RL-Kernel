# H100 handoff: Kimi-K3.1 full-checkpoint per-layer cells on 4 H100 (2026-12-09)

## Why

RFC RL-Align/RL-Kernel#924 item 38 (`ws2_full_model_closeout`, draft PR RL-Align/RL-Kernel#1041).

Item 38 checks the real Kimi-K3.1-Pro checkpoint (`moonshotai/Kimi-K3.1-Pro` @
`80aff651e9b2d2f5b9f70f92a0a7a77054418e16`, 1.56 TB) across the TP/EP/CP/PP layouts of items
31/32/33/37. On B200 the full 93-layer model is done:

- a one-GPU streamed TP1 reference;
- 2 x 8 GPUs (8 strict cells) and 4 x 8 GPUs (7 strict cells), all bitwise vs the reference;
- 1 x 4 GPUs per-layer cells on layers 0/1/3/11/12/91/92 (77/77 strict cells bitwise).

No H100 node holds the checkpoint, so Hopper gets the per-layer cells only. The B200 reference
dumped the input of seven layers: the hidden state, the AttnRes blocks and the targets. Each
H100 cell reads one dump, loads that layer's real weights, runs the layer in one layout, and
compares it bit for bit with the TP1 cell of the same run. Layers 3/11/91/92 are DSA layers, so
they also run the SM90 strict DSA path (#956 `gated_mla_qkv_proj` and the #957 FP8 indexer
kernels) next to the portable one. Layer 92 also runs the output head and the selected logp.

H100 bits are their own qualification. The H100 TP1 cell is the reference, computed in the same
run on the same node. The distance to the B200 dump is **reported, not a gate**.

**Code:** `<RLK>` = RL-Kernel at `9d4c61c559431b29c1784b451ddc530770b1772d`. That is PR #1041's head
`9d4c61c55`, branch `k31/item38-full-ws2`. The branch carries local merges of the open K3.1 PRs it
builds on (items 31/32/33/35/37/39/40, #976, #991).

**Scripts:** use only these:

- `benchmarks/kimi_k31_full_model_closeout.py` (per-layer mode: `--layer-cells`)
- `tests/validation/distributed/test_k31_full_model_cells.py`
- `tests/ops/attention/test_gated_mla_k31.py`
- `tests/ops/attention/test_dsa_indexer_k31.py`

**Environment:** the H100 RL-Kernel env (torch 2.13.0+cu130, Triton 3.7.1), the same one items
31 and 35 used. The Miles image is not needed.

| Stage | What | Hardware | Cap |
|---|---|---|---|
| **D** | download 8 checkpoint shards (100 GiB) and the 8 layer dumps (2.2 GB), check SHA-256 | no GPU (login or any node) | 60 min |
| **S0** | build `<RLK>` with `KERNEL_ALIGN_DET_GEMM_SM90=1`; env check; tests | 4 H100, node-a | 35 min |
| **S1** | per-layer cells, `--dsa-impl both`, on 4 GPUs | 4 H100, node-a | 60 min |
| **S1b** | S1 again on another node; SHA-256 of every cell output on both nodes, compared | 4 H100, node-b (+ a CPU read of node-a's S1 output) | 75 min |

Order: D, then S0, then S1. S1b is an addendum (added after S1 started): it needs S0's build
and D's inputs, and can run while S1 is still running, on its own node. D can run before the allocation. S0 and S1 need one node only.
If a stage hits its cap, stop it, keep the logs, and report it as not finished. Do not rerun it
with other settings.

## Rules

Same as the other handoffs:

- Clean tree before and after. GPUs idle at start. Install nothing.
- No NCCL variables.
- Triton and Inductor caches must be node-local and unique to each run (below).
- Report failures as they are: keep the log, change nothing.
- Push only the results branch `handoff/h100-k31-38-layers-results-20261209`.
- Redaction as before. Nothing pushed may contain:
  - host names, node numbers, job ids or user names;
  - numeric UIDs/GIDs;
  - absolute paths, PCI ids or GPU UUIDs.
- Commit with `git commit -s`. No AI attribution lines.

## Checkout

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-38-layers-20261209
git worktree add --detach <RLK> 9d4c61c559431b29c1784b451ddc530770b1772d
git -C <RLK> log -1 --format='%H %s'
git show FETCH_HEAD:h100-handoff/k31-38-layers-20261209/README.md > <OUT>/README-k31-38.md
```

The line printed by `log -1` must be
`9d4c61c559431b29c1784b451ddc530770b1772d docs(kimi-k31): record the item 29 semantics anchor distance (RFC #924 item 38)`.

Caches, per stage. `<RUN>` is a fresh name for every stage, for example `s1-$(date +%s)`:

```bash
export TRITON_CACHE_DIR=<NODE_LOCAL_TMP>/k31l-<RUN>/triton
export TORCHINDUCTOR_CACHE_DIR=<NODE_LOCAL_TMP>/k31l-<RUN>/inductor
```

Remove them after the stage.

## D: inputs (no GPU)

**Checkpoint shards.** Only the eight shards that hold layers 0/1/3/11/12/91/92 and the output head
are needed (100 GiB, not the 1.56 TB release). The directory name must end in
`Kimi-K3.1-Pro-80aff651`: the runner refuses a directory that does not carry the pinned commit.
Put it on node-local NVMe or the shared FS, whichever the node reads faster. The repo is not gated.

```bash
mkdir -p <CKPT_PARENT>/Kimi-K3.1-Pro-80aff651
cd <RLK>
python - <<'EOF' > <OUT>/D/download.txt 2>&1
from huggingface_hub import hf_hub_download
for i in (1, 2, 4, 12, 13, 92, 93, 94):
    f = f"model-{i:05d}-of-000096.safetensors"
    hf_hub_download("moonshotai/Kimi-K3.1-Pro", f,
                    revision="80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
                    local_dir="<CKPT_PARENT>/Kimi-K3.1-Pro-80aff651")
    print("ok", f, flush=True)
EOF
python - <<'EOF' > <OUT>/D/shards-sha256.txt
import hashlib, json, os
d = "<CKPT_PARENT>/Kimi-K3.1-Pro-80aff651"
m = json.load(open("rl_engine/models/kimi_k31/checkpoint_manifest.json"))
for s in m["shards"]:
    p = os.path.join(d, s["path"])
    if not os.path.exists(p):
        continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    print(s["path"], "OK" if h.hexdigest() == s["sha256"] else "MISMATCH", os.path.getsize(p))
EOF
```

**Gate D (shards):** `shards-sha256.txt` lists exactly these eight files, each `OK`:

| shard | holds | bytes |
|---|---|---|
| `model-00001-of-000096.safetensors` | layer 0 | 2341216112 |
| `model-00002-of-000096.safetensors` | layer 1 | 16990911504 |
| `model-00004-of-000096.safetensors` | layer 3 | 16582379656 |
| `model-00012-of-000096.safetensors` | layer 11 | 16582385056 |
| `model-00013-of-000096.safetensors` | layer 12 | 16990916912 |
| `model-00092-of-000096.safetensors` | layer 91 | 16582385056 |
| `model-00093-of-000096.safetensors` | layer 92 | 16582385056 |
| `model-00094-of-000096.safetensors` | output norm, AttnRes, lm_head | 4697664072 |

**Layer dumps** (from the B200 reference). They are assets of the fork release
`k31-item38-layer-dumps-20261209`:

```bash
mkdir -p <DUMPS> && cd <DUMPS>
B=https://github.com/fusheng-ji/RL-Kernel/releases/download/k31-item38-layer-dumps-20261209
for f in SHA256SUMS head.pt layer00.pt layer01.pt layer03.pt layer11.pt layer12.pt layer91.pt layer92.pt; do
  curl -fsSLO "$B/$f"
done
sha256sum -c SHA256SUMS > <OUT>/D/dumps-sha256.txt
```

**Gate D (dumps):** `dumps-sha256.txt` reads `OK` for all eight files. Expected SHA-256:

```
2e7e13ce94228e6fae05787572fd946244f9e4330e3e341300f5cd025798b406  head.pt
c3dd4ac2514022c54dd6abd14874769a78351eae370879dd18fd148dc751ff0c  layer00.pt
b582b88d9c92e837f3784173628d0aba6ae692f7bd7c1f98927653ffc504e4c2  layer01.pt
fb6acbc7ade6a468c4905ce4d52429e4ec07c42053d9edbe62bf523b8aa3460e  layer03.pt
f91db11d01eb1271d4a8c36d5bdd005a19c8a0837248180116781e4ace9be5c0  layer11.pt
0f23f715fcb71fbe02223798e1e512a9325a3389363e6c3357050490e8d897b7  layer12.pt
a9e2e00d95edfc7a00b24ff55dc95fc9859e3253047903be40a22266ab124f85  layer91.pt
4438fe6e22f824d21a079a76193932baafd9b773321c8861bb8c09279f330e92  layer92.pt
```

The runner also re-checks each dump's internal digests on load. If D fails, stop and report.

## S0: build, env check and tests (4 GPUs of node-a)

`setup.py` targets the visible GPU's architecture, so build on the H100 node with ninja on
`PATH`. `KERNEL_ALIGN_DET_GEMM_SM90=1` adds the sm_90a gencode. Do not use
`KERNEL_ALIGN_FORCE_SM90=1` instead: with it, `det_gemm_sm90_compiled()` stays False.

```bash
cd <RLK>
KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=32 python setup.py build_ext --inplace > <OUT>/S0/build.log 2>&1
python -c "import torch, triton; from rl_engine import _C; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(), _C.__file__, _C.det_gemm_sm90_compiled())" > <OUT>/S0/env.txt
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=<RLK> python -m pytest -v -p no:cacheprovider -rfEs \
  tests/validation/distributed/test_k31_full_model_cells.py \
  tests/ops/attention/test_gated_mla_k31.py \
  tests/ops/attention/test_dsa_indexer_k31.py > <OUT>/S0/tests.txt 2>&1
```

Leave `K31_CHECKPOINT_DIR` unset: `test_released_headers_match_inventory` needs all 96 shards and
skips without it.

**Gate S0:**

- `env.txt`: `_C.__file__` is inside `<RLK>`, `det_gemm_sm90_compiled()` prints `True`, and
  torch / Triton are 2.13.0+cu130 / 3.7.1.
- Every test in `tests.txt` passes or skips. The only expected skip in the item 38 file is
  `test_released_headers_match_inventory`. In the two op files, the Hopper-marked tests must run
  (not skip) on H100.

If S0 fails, stop and report. S1 needs its build.

## S1: per-layer cells (4 H100 of node-a)

```bash
cd <RLK>
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) \
  torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_full_model_closeout.py \
  --checkpoint <CKPT_PARENT>/Kimi-K3.1-Pro-80aff651 \
  --layer-cells <DUMPS> --dsa-impl both --out <OUT>/S1/layers > <OUT>/S1/run.log 2>&1
```

Each layer runs eleven strict layouts on the 4 GPUs: TP1 (two repeats), TP2, TP4, CP2, CP4, EP2,
EP4, TP2 x EP4, TP4 x EP4, and TP2 x CP2 x EP4 (contiguous and `reverse_local`). The DSA layers
run them twice, once with `portable` and once with `sm90`. A one-bit fault in layer 1 `o_proj` on
TP rank 1 is the control.

On B200 (portable only) this took 12.5 min, with 24.5 GiB peak per GPU and 78 GiB host memory.

**Gate S1:**

- `run.log` has no traceback and prints `[k31-38 layers] strict cells 121, all pass: True`
  (7 layers x 11 portable + 4 DSA layers x 11 sm90).
- In `summary_layers.json`, every `cells` row with `strict` true has:
  - `status` `ran`;
  - `pass` true and `bitwise_equal_all` true;
  - `ledger.checkpoint_revision_ok`, `ledger.complete` and `ledger.dump_agree` true;
  - `ledger.experts_kernel` `["rlk_k31_ckpt_mxfp4_dequant_bf16_grouped_situ_v1"]`.
- `sm90` rows exist for layers 3, 11, 91 and 92 only, and their `dsa_impl` is `sm90`.
- The control row (layer 1, `nc_fault_bitflip`, portable) has `pass` true, `bitwise_equal_all`
  false, and `first_drift.op` `layers.1.self_attn.o_proj.weight_t`, with `owner.tp` 1.
- Layer 92 rows carry a selected logp, and the TP1 rows' `vs_dump.selected_logp` is filled.

Reported, not a gate:

- `vs_dump` (`h_out`, `selected_logp`): H100 vs the B200 dump. On B200 the replay equals the dump
  bit for bit. Expect a distance on H100, because the kernels change by architecture.
- `sm90` vs `portable` on the same H100: compare the two `vs_dump` columns of the DSA layers.
- `peak_gib_max_rank` (must stay under the card's memory; it was 24.5 GiB on B200).

If a cell fails with an error (not a drift), keep the log and report it. Do not change
`--dsa-impl`, `--layers` or `--only` to get past it.

## S1b: cross-node repeat (4 H100 of another node, node-b)

Same code, same inputs, same command as S1, on a node that did not run S1. The question is
whether the per-layer cells are bitwise equal across two H100 nodes, not only within one.

Prerequisites on node-b:

- `<RLK>` with S0's build. If `<RLK>` is on a shared FS, reuse it. Otherwise check out the same
  commit there and rebuild exactly as in S0.
- D's shards and dumps, read from where D put them. If node-b cannot read them, repeat D on
  node-b; both SHA-256 gates must pass again.
- The digest script, which is in this README's commit (not in `<RLK>`):
  ```bash
  git fetch https://github.com/fusheng-ji/RL-Kernel.git handoff/h100-k31-38-layers-20261209
  git show FETCH_HEAD:h100-handoff/k31-38-layers-20261209/cell_digests.py > <OUT>/cell_digests.py
  git show FETCH_HEAD:h100-handoff/k31-38-layers-20261209/README.md > <OUT>/README-k31-38.md
  ```

On node-b, with fresh node-local caches (`<RUN>` = `s1b-...`):

```bash
cd <RLK>
python -c "import torch; from rl_engine import _C; print(torch.cuda.get_device_name(), _C.__file__, _C.det_gemm_sm90_compiled())" > <OUT>/S1b/env.txt
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=<RLK> RLK_GIT_SHA=$(git rev-parse HEAD) \
  torchrun --standalone --nproc-per-node 4 \
  benchmarks/kimi_k31_full_model_closeout.py \
  --checkpoint <CKPT_PARENT>/Kimi-K3.1-Pro-80aff651 \
  --layer-cells <DUMPS> --dsa-impl both --out <OUT>/S1b/layers > <OUT>/S1b/run.log 2>&1
```

After S1 **and** S1b have finished (any node, no GPU needed; `<OUT>` of both must be readable):

```bash
cd <RLK>
PYTHONPATH=<RLK> python <OUT>/cell_digests.py <OUT>/S1/layers  > <OUT>/S1/digests.txt  2> <OUT>/S1/digests.count
PYTHONPATH=<RLK> python <OUT>/cell_digests.py <OUT>/S1b/layers > <OUT>/S1b/digests.txt 2> <OUT>/S1b/digests.count
cmp <OUT>/S1/digests.txt <OUT>/S1b/digests.txt; echo "cmp exit $?" > <OUT>/S1b/cmp.txt
diff <OUT>/S1/digests.txt <OUT>/S1b/digests.txt | head -40 >> <OUT>/S1b/cmp.txt
```

If S1's `layers/layer_cells` was on node-local storage of node-a, run the first digest line on
node-a before that storage is cleared.

**Gate S1b:**

- `S1b/env.txt` names an H100, `_C` inside `<RLK>`, `det_gemm_sm90_compiled()` `True`.
- `S1b/run.log` meets every S1 gate on its own (121 strict cells, all pass; the control as in S1).
- `S1/digests.count` and `S1b/digests.count` show the same number of files.
- `S1b/cmp.txt` starts with `cmp exit 0`: every saved tensor (`h_out`, `blocks_out`,
  `selected_logp`, `lse`) and every boundary fingerprint of every cell, replica and repeat is
  bitwise equal across the two nodes. This includes the control cell, whose drift must also be
  the same on both nodes.

If `cmp` differs, keep both digest files and report the first differing lines. Do not rerun.

## Return

Push to `handoff/h100-k31-38-layers-results-20261209` under `results/`:

- `README-k31-38.md`;
- `D/shards-sha256.txt`, `D/dumps-sha256.txt` (file names only, no paths);
- `S0/env.txt` (path of `_C` replaced by `<RLK>/...`), `S0/tests.txt` and the last 60 lines of
  `S0/build.log`;
- `S1/layers/summary_layers.json`, `S1/run.log`;
- S1b: `S1b/env.txt` (path of `_C` replaced by `<RLK>/...`), `S1b/layers/summary_layers.json`,
  `S1b/run.log`, `S1/digests.txt`, `S1b/digests.txt`, both `digests.count`, `S1b/cmp.txt`;
- per stage: start/end times, exit codes, `git status` before and after, and the launch
  environment.

Do not push the checkpoint shards, the dumps or `layers/layer_cells/**/*.pt` (per-rank tensors);
the summary holds their digests and comparisons.

Strip host names and paths first. Torch deprecation warnings print the site-packages path, so
drop those lines or replace the prefix with `<ENV>`.
