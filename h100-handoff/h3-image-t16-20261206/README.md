# H100 handoff T16: `final_e2e_h3_image_cuda` with the strict arms on FA4, one node of 4 H100 (2026-12-06)

## Why

T14 ran the RFC #738 row `final_e2e_h3_image_cuda` (#895) on H100 with every strict arm on the `h3_full` attention. All of it was green except two gate entries, which T14b traced to two causes; T14c and T14d check one fix each.

With `h3_full` the strict transformer is 15 to 97 times slower than the runtime's own (B200, T14). The final E2E can now run its strict arms on FlashAttention 4 with the deterministic backward (`--attention fa4`, the grid's attention from T15). On B200 that brings the strict transformer to 2 to 4 times the runtime's own, and the gate and verify pass (`reference/b200/`).

T16 is T14 with that one option, at a head that also carries both fixes. H100 matters for three reasons:
- **FA4 has to load in all three venvs on the H100 cluster.** T15 ran FA4 there in the grid tools only. Here it runs inside the Diffusers process, inside the SGLang worker and inside the vLLM-Omni workers. `fa4_probe.py` checks this in the first minutes, before the long stages.
- **The strict arms replay across two torch builds.** The Diffusers and SGLang venvs are torch 2.13 with vLLM 0.30's FA4 build, the vLLM-Omni venv is torch 2.14 with vLLM 0.33's. On B200 the two give the same bytes (`reference/b200/fa4-probe.json`, and the gate's cross-build replay). On SM90 this has not been run.
- **On SM90 the strict path binds rows that B200 runs as interim**, as in T14.

T16 does not depend on the results of T14c or T14d: its code contains both fixes. If one of them does not hold on H100, T16 fails at the same gate entry as T14. Run it after them if they are already queued.

## Code

Head: `diag/h3-image-t16` at `3027f36e286fb806f8628fa256c9797fdefae5ac` (tree `4dd29a4334d856dd1ab971e3fcde654d1911cc0c`, `reference/tree.txt`). It is #895 (`41ad5617c`, the T14 head) plus:
- the T14d fix: the vLLM-Omni text encoder runs without cuDNN SDPA;
- the image grid's FA4 commits from the performance closeout (T15) and the `--attention` option of the tool;
- one fix found on B200: loading FA4 from vLLM's build turned cuDNN SDPA off for the whole process, so the Diffusers P arms ran another attention backend than in T14. The loader now restores PyTorch's SDPA backends, and the Diffusers process records them at its start and end;
- the T14c fix: the FP32 chunk merge in a fixed, compensated order.

```bash
cd <REPO>
git fetch https://github.com/fusheng-ji/RL-Kernel.git diag/h3-image-t16
git rev-parse FETCH_HEAD        # must be 3027f36e286fb806f8628fa256c9797fdefae5ac
git worktree add --detach <W16> FETCH_HEAD
git worktree add --detach <W16V> FETCH_HEAD
git -C <W16> rev-parse HEAD^{tree}    # must be 4dd29a4334d856dd1ab971e3fcde654d1911cc0c
```

Use two worktrees of the same commit, as in T14: `t16.sh` builds `_C` in `<W16>` with `<E1>` (torch 2.13, for Diffusers and SGLang) and in `<W16V>` with `<VO>` (torch 2.14, for vLLM-Omni). Build on the allocated H100 node; the build targets the visible GPU. Detached clean worktrees, change no file.

## Environment and weights

Nothing new. T16 uses the same environments, weights and variables as T14 (`../h3-image-t14-20261130/README.md`); `t16.sh` still calls the two worktrees `W14` and `W14V`:

| `t16.sh` variable | What | From |
|---|---|---|
| `E1` | torch 2.13 build env | T6 (`<E1>`) |
| `V` | Diffusers `875373ac` venv | T13-a (`<V>`) |
| `V13C` | SGLang `7716b0de` venv with sgl-fa3 | T13-c (`<V13c>`) |
| `VO` | vLLM-Omni `6039984e` venv | T13-b (`<VO>`) |
| `IMG` | MiniMax-H3-Image download | T6 (`<IMG>`) |
| `IMGV` | vLLM-Omni serving view of `IMG` | T13-b (`<IMGV>`) |
| `M` | SGLang model folder | T13-c (`<M>`) |
| `CKPT` | MiniMax-H3 checkpoint (text encoder) | T4 (`<CKPT>`) |
| `CUDA13` | CUDA 13.0 toolkit | T13-b |
| `W14`, `W14V` | the two worktrees above (`<W16>`, `<W16V>`) | this task |
| `OUT` | `<OUT>/T16` | this task |
| `THIS_DIR` | this folder | this task |

FA4 comes from the vLLM package each venv already has (`vllm.vllm_flash_attn.cute.interface`), as in T15. Install nothing. If a venv has no FA4, the probe stage stops the run: report that, do not install into the venv.

**Never set `PYTORCH_CUDA_ALLOC_CONF`**, and in particular not `expandable_segments:True` (T12). `t16.sh` unsets it. No NCCL variables are needed: nothing crosses nodes.

## Hardware and time

**One node with 4 idle H100**, exclusive.

`t16.sh` runs a short probe and then T14's three phases:

| Phase | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| probe | FA4 in the Diffusers venv | FA4 in the SGLang venv | FA4 in the vLLM-Omni venv | |
| A | Diffusers, all 16 arms | SGLang lane `t2i_upscaled` (8 processes) | SGLang lane `edit_two_refs` (8 processes) | the final E2E and FA4 attention test files in the three venvs |
| B | vLLM-Omni TP4: observe (P/P, R/P) x2, then strict (P/R, R/R) x2 | (same) | (same) | (same) |
| C | replay of the SGLang strict arms (stack, torch 2.13) | replay of the vLLM-Omni strict arms on `Grid(1, 1)` (torch 2.14) | the Diffusers strict arms in the vLLM-Omni build (torch 2.14) | the stack's VAE decode of every engine arm |

Then, on the CPU: merge (gate and seal), verify, and `start_diff.py`.

**Memory per GPU on B200, with ballast leaving 93.00 GiB free per card** (`reference/b200/memory-and-time.txt`):
- Diffusers: 75.7 GiB;
- SGLang: 90.5 GiB on the T2I lane, 90.1 GiB on the edit lane;
- vLLM-Omni TP4: 87.3 GiB per GPU;
- the replays: 73.3 GiB.

These are within 1.6 GiB of T14's peaks (74.1 / 90.5 / 91.7 / 87.3 GiB): FA4 does not change what has to fit.

Nothing ran out of memory. As in T14, the four SGLang arms that decode with the runtime's own VAE on the edit fixture log one allocator warning (`memory allocation failed with OOM ... while trying to allocate 989855744 bytes`) and continue: PyTorch frees its cache and retries. That line alone is not a failure. An arm that exits non-zero with an out-of-memory error is the main finding: send it with `smi.csv` and the log.

**Host memory.** As in T14: the two SGLang lanes together pin about 125 GiB of host memory. If the node has less, run `SGL_LANES=1 bash t16.sh`: both lanes then run one after the other on GPU 1.

**Time.** On B200 the whole run took 59 min (T14: 95 min); the SGLang lanes took 39 and 41 min. Estimate about 2 h on H100 and ask for `--time=04:00:00`. Budget: one node, 4 hours, 16 GPU-hours.

## Commands

On the allocated node (any directory works; the script changes into each worktree itself):

```bash
export W14=<W16> W14V=<W16V> OUT=<OUT>/T16 THIS_DIR=<THIS_DIR>
export IMG=<IMG> IMGV=<IMGV> M=<M> CKPT=<CKPT>
export E1=<E1> V=<V> V13C=<V13c> VO=<VO> CUDA13=<CUDA13>
bash <THIS_DIR>/t16.sh > <OUT>/T16.log 2>&1
```

To resume after a failure, run only the remaining stages: for example `STAGES="replay merge" bash <THIS_DIR>/t16.sh`. Each stage reads the files of the stages before it. The stages are `build probe test diffusers sglang vllm replay merge`.

`ATT` selects the strict attention and defaults to `fa4`. Do not change it for this task.

## Expected

The B200 values are in `reference/b200/`.

- **Builds.** All three lines of `ext.txt` read `ext True h3-cuda-strict-v1`: torch `2.13.0+cu130` for the Diffusers and SGLang venvs, `2.14.0+cu130` for vLLM-Omni.
- **Probe.** `fa4-probe.exit` reads 0 and `fa4-probe.json` has `fa4_loaded_everywhere`, `sdpa_backends_unchanged`, `repeats_equal` and `equal_across_files` true, with `differ` empty. The digests need not equal B200's (`reference/b200/fa4-*-venv.json`); report whether they do.
  - If `fa4_loaded_everywhere` is false, the run stops there. Send `fa4-probe.json` and the three `fa4-*-venv.log` files.
  - If only `equal_across_files` is false, the run also stops: FA4 differs between the two builds on SM90, so the cross-build replay cannot pass. Send the same files.
- **Tests.** `tests.summary` shows `71 passed, 9 skipped` (B200, about 65 s each) in each of the three venvs. The FA4 attention tests that need more than one GPU skip here (T15 ran them).
- **Exits.** Every `*.exit` reads 0: `fa4-probe`, `diffusers`, the 16 `sglang-*` lines, `vllm-tp4-observe`, `vllm-tp4-strict`, the three replays, `decode`, `merge`, `verify` and `start_diff`.
- **Gate.** `merge.log` ends `gate True seal <digest>`; `final.json` has `gate.ok` true and `profile` `vllm-omni-tp4`. The seal digest depends on the hardware and differs from B200 (`fcb62ca199eacba6…`). Within `gate`:
  - `missing_arms` is empty for both fixtures in `fixtures` and in `topology_fixtures`;
  - every `matched_inputs`, `observe_repeats`, `strict_repeats`, `pr_replay` and `rr_across_runtimes` entry is true, with `first_drift` null;
  - every `topology_replays` entry has `equal` true with calls `[0..5]`;
  - every entry in `arms` and `topology_arms` has `ok` true;
  - `attention` has `ok` true and `attention` `fa4`, with 36 records.
- **Verify.** `verify.log` ends `verify True`; `verify.json` has `ok`, `gate_ok`, `gate_recomputed_equal`, `bundles_ok`, `rehash_ok` and `seal_ok` true, and all 48 `rehash` lists are empty.
- **Process settings.**
  - `diffusers/process.json`: `sdpa_backends.at_start` equals `sdpa_backends.at_end` (B200: all four backends on), and `attention` is `fa4`.
  - `vllm_omni_tp4/process-*.json`: every rank's `text_encoder_cudnn_sdp` is false (the T14d fix).
- **Reported, not gates:**
  - **The runtimes' own arms against T14.** The P/P and R/P arms run no strict transformer, so their `final_rows_sha256` should equal those of `results/T14/` on the same hardware. On B200 they do for Diffusers, SGLang and the vLLM-Omni R/P arms (`reference/b200/native-vs-t14.json`). The vLLM-Omni P/P arms differ on purpose: their prompt embeddings come from the text encoder, which now runs without cuDNN SDPA.
  - **Rows bound on SM90.** The strict arms' provenance, as in T14: report every row whose status differs from B200 (`reference/b200/final.json`).
  - **Time.** The transformer seconds per arm in `final.json` `timing`. B200, repeat 1, T2I / edit:

    | Runtime | Its own transformer (P/P) | Strict on FA4 (R/R) | Strict on `h3_full` (T14) |
    |---|---|---|---|
    | Diffusers | 1.6 s / 6.9 s | 3.2 s / 17.8 s | 39.7 s / 507.7 s |
    | SGLang | 1.7 s / 5.2 s | 5.8 s / 19.7 s | 40.5 s / 497.9 s |
    | vLLM-Omni TP4 | 0.9 s / 2.3 s | 2.1 s / 8.8 s | 12.0 s / 165.2 s |

  - `starts.json` from `start_diff.py`: each runtime's own preprocessing against the R bundle.

## Sending results back

Add `results/T16/` on top of `handoff/h100-h3-image-results-20261123`. Fetch its tip first and never force-push.

Include:
- `T16.log`;
- every `*.exit`, `*.log` and `*.json` at the top of `<OUT>/T16`;
- `tests.summary`, `pytest-*-venv.txt`, `ext.txt`, `dirty.txt`, `phases.txt`, `peak-memory.txt`, `smi.csv`, `nvidia-smi.txt`, `host-memory.txt`;
- the probe's `fa4-probe.json`, `fa4-*-venv.json` and `fa4-*-venv.log`;
- `diffusers/process.json`, `sglang/process-*.json`, `vllm_omni_tp4/process-*.json` and the `arms/*.json` of `diffusers/`, `sglang/` and `vllm_omni_tp4/` (16 records each on B200).

Leave out the `.pt` and `.safetensors` tensors and `bundles/`, but list them with their sizes in `results/T16/tensors.txt`.

Add one line to `SUMMARY.md`. Redact as in T12: no user name, project id, node name or number, IP, GPU UUID, PCI id or absolute path in any file, logs and tracebacks included; check that every JSON still parses. If the run fails or is blocked, report it as it is. Push only that branch. No PR, no comment.
