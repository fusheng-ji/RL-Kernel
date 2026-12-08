# RFC #924 item 37: Kimi-K3.1 single-node to multi-node layout matrix (B200 and H100 evidence)

Homogeneous 8x B200 nodes (driver 580.126.20), torch 2.13.0+cu130, NCCL 2.29.7,
sm_100a det_gemm TMA. Code: `k31/item37-multinode` at commit
`265891fea76fab0625c9a06facb9e0970974619c` (`commit.txt`), with `rl_engine._C` built
from that tree on a B200 node. Paths, host names and job ids are removed.

| Folder | What |
|---|---|
| `b200-1node/` | `torchrun --nproc-per-node 8 benchmarks/kimi_k31_multinode_matrix.py --out OUT1`: 69 strict cells bitwise, 6 controls detected or rejected. `reference/*.json` = SHA-256 of the reference logp / LSE and every boundary digest; the multi-node runs compare with the reference tensors written by this run |
| `b200-2node/` | `--nnodes 2 ... --reference OUT1`: 44 strict cells bitwise, 5 controls detected |
| `b200-4node/` | `--nnodes 4 ... --reference OUT1`: 30 strict cells bitwise, 1 control detected |
| `b200-pytest/` | `pytest -q tests/validation/distributed/test_k31_multinode_matrix.py` on one B200: 55 passed |
| `figs/` | PR charts; `python plot_kimi_k31_multinode_matrix.py . ../b200-1node/summary.json ../b200-2node/summary.json ../b200-4node/summary.json` |
| `h100-1node/` | H100, 4 GPUs per node, code `dcf4b6634ec3998790eb46950889bdff2ea1e35d` (`commit-h100.txt`), `--routed-ffn 1024`: 48 strict cells bitwise, 6 controls detected or rejected, peak 23.4 GiB per rank. `summary.json`, `run.log`, `reference/*.json` |
| `h100-2node/` | 2 x 4 H100, `--reference` the 1-node run, `--routed-ffn 1024`: 40 strict cells bitwise, 5 controls detected. `summary.json`, `run-node-a.log`, `run-node-b.log`, `launch_env.txt` (interface names masked) |
| `h100-pytest/` | the test file on one H100: 61 passed, none skipped; `env.txt` (torch 2.13.0+cu130, Triton 3.7.1, `det_gemm_sm90_compiled() = True`) |
| `h100-figs/` | H100 charts, drawn with the plot script at `fc8baed2d` from the two H100 summaries |
| `h100-RESULTS.md` | the H100 run's own results table (stage times, controls) |

Each `b200-*node/` folder has:

* `summary.json`: per cell the layout, placement, which groups cross nodes, every DP replica's comparison, the first drift and its owner, provenance checks and the #977 trace comparison, plus `rejected_layouts`;
* `run-table.txt`: the runner's per-cell table;
* `gpus.txt`, `env.txt`.

Totals: B200 143 strict cells, 955 replica runs; H100 88 strict cells, 250 replica runs; 0 mismatched bits. H100 bits are their own qualification and are not compared with B200.
