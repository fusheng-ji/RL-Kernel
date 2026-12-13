# H100 handoff: RFC #1103 snapshot export, 3 arms on 1 x H100 (2026-12-13)

## Why

RFC #1103 (cross-architecture operator contract testing) proposes bitwise snapshots (raw-byte SHA-256) compared
across architectures. Its prototype ran on one consumer GPU (sm120). `snapshot.py` here is a small stand-in exporter
for `silu`, `swiglu`, `rms_norm` and `rope` (bf16 and fp32, 8 cases): per case the SHA-256 of the forward output and of
every gradient, repeat determinism, a row-local invariance probe (row 0 at batch 1, 7 and 64), and a provenance block
(torch, Triton, CUDA, ptxas, compute capability). `reference/b200/` has the same three arms on one B200 (sm100) at the
same tree. This handoff adds sm90.

## Code and environment

- RL-Kernel: any checkout whose `rl_engine/` tree is `98fc68e322a39d648006310b55a905758f49d00a` (upstream `main` at
  `16515290b`, file `pinned-rl_engine-tree.txt`); `run.sh` checks the tree and that it is clean.
- `PY`: a python with torch and Triton 3.8.0 and a GPU torch. Nothing is installed or built; the extension `_C` is not
  needed (the log line "Core binary extension (_C) unavailable" is expected).
- `PY2` (optional): a second python with another Triton version (for example 3.7.1), to compare Triton versions on the
  same GPU. Skip it if there is none; do not install one.

## Run

One H100, any node, about 5 minutes, `--time=00:30:00`.

```bash
export RLK=<RL-Kernel checkout> PY=<python> OUT=<empty folder>   # optional: PY2=<python with another Triton>
bash <this folder>/run.sh
```

Arms (each with its own node-local Triton cache): `gpu_triton_bundled` (Triton's own ptxas), `gpu_torchref` (plain
torch reference on the GPU), `gpu_triton_sysptxas` (`TRITON_PTXAS_PATH` set to the newest CUDA toolkit `ptxas` on the
node; skipped if none), and `gpu_triton_py2` if `PY2` is set. `compare.txt` has the pairwise comparisons.

## Gate

- `arms.txt`: every arm exit 0, and each `*.log` ends with `repeat/row-invariance failures: none` for the Triton arms.
- Reported, not gated: whether `gpu_triton_bundled` equals `gpu_triton_sysptxas` (and `gpu_triton_py2`), and the H100 vs B200 compare against
  `reference/b200/triton_bundled.json`. Expected from B200: bundled = sysptxas in all 8 cases (ptxas 13.3 vs 13.0);
  the torch reference fails row invariance for `rms_norm/float32`, which is not a failure of the run.
- `compare` refuses to pair different backends, and prints "NOT-COMPARABLE(toolchain)" next to a mismatch if the Triton
  or ptxas differs between the two files.

## Stop rules

On any failure stop, change nothing, do not retry, and report which arm and the last lines of its `.log`.

## Results

`handoff/h100-rfc1103-snapshot-results-20261213`, `results/rfc1103/`: everything in `<OUT>` (`env.txt`, `arms.txt`,
`compare.txt`, per arm `.json` and `.log`). Grep the folder for the user name, the project name, absolute paths,
hostnames and PCI addresses before pushing; the provenance records the ptxas and python paths only as given by `PY`/`SYS`.
Report the SHA before pushing.

## B200 reference

`reference/b200/`: `run.sh` on one B200, torch 2.14.0, Triton 3.8.0, at the same tree. Bundled ptxas 13.3, system ptxas 13.0:
all 8 cases identical between the two; Triton arms repeat-deterministic and row-invariant; the torch reference
`rms_norm/float32` is not row-invariant (x gradient of row 0 at batch 7).
