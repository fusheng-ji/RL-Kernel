# Rows 53 / 57 on B200: what #992, #994 and #995 did with real runs

Eight matched cells ran on 8 x B200 at one RL-Kernel revision: 4 and 13 layers, on 1 and on 2
nodes, each with the recipe's `score_centering` and with Miles' `policy_loss` in both arms. Each
cell has a native Miles arm and a Miles + RL-Kernel strict arm (items 39 + 40). Both arms use
Miles e48b551, the same image, data and seeds, row 54's fixtures, 6 steps, and a cold JIT cache of
their own. #992, #994 and #995 were used as written; none of their code was changed.

1. **#992 scope pins reject every reduced or B200 run.** `model_revision` (Hub revision),
   `H200 / 4 nodes / 8`, and the TP4 PP4 CP2 EP8 / TP32 EP32 ADP4 layouts are fixed in the
   checker. Row 55 wraps `compare` in a labelled mode. The mode first requires both arms to carry
   identical values for those fields. It then replaces only those fields, in copies, and runs
   `compare` again. Every other check passed on all eight cells: revision pins, workload,
   sampling, W4A16, seeds, steps and run IDs. A `scope` argument in #992 itself would make the
   wrapper unnecessary; this is a suggestion only.
2. **All four `score_centering` cells are `comparison-check.v1`.** With #1003 `8cd0b3d32` the
   strict arm records `logp:cuda`, `independent_logp: true` and zero fallbacks on 1 node and on
   2 nodes (TP8 + SP, EP8), and #992 accepts it in the labelled scope mode. The four
   `policy_loss` cells also substitute `algorithm` (#992 pins `score_centering`), so they are
   conditions-only records by construction; their real strict provenance passes #992's checks in
   all four.
3. **`cuda-bundle.v1`: only row 54's consistency report is missing, and no matching one exists.**
   - #994's CLI accepted all four `comparison-check.v1` records and wrote `performance.json`
     (`perf-report.v1`) and `performance.png`.
   - #995's `create` refused on every cell with `Missing required CUDA evidence files`. The one
     missing file is `strict/consistency.json`: a `kimi-k31.multiupdate-report.v1` whose `run_id`
     is this strict run's, with `pass` true and 0 mismatched tokens. Row 54 confirmed that no
     such report exists for any of these 8 strict runs: its reports cover its own runs only (all
     `pass: false` so far), and its checker needs per-step token captures that row 55's arms do
     not record. None was synthesized; each cell's `bundle-create-refusal.txt` says so. A full
     `cuda-bundle.v1` needs one strict run that records both row 54's captures and row 55's
     probe.
   - The message does not name the missing files. Naming them would help; this is a small
     suggestion.
   - `create-probe` + `verify` work on the redacted full-run artifacts: 41 / 41 / 59 / 59
     (`score_centering` 4L-1n / 13L-1n / 4L-2n / 13L-2n) and 39 / 39 / 57 / 57 (`policy_loss`)
     artifacts, all verified.
4. **#994 host memory.** Inside the Pyxis container, `/proc/self/cgroup` resolves to the node's
   root cgroup. Its v1 usage is mostly shared-FS page cache, and read about 1.9 TB per node. Row
   55 records node-wide `MemTotal - MemAvailable` instead, together with the co-tenant job count.
   The #994 doc's "RSS/cgroup" wording may need a note about this.
5. **Measurement traps for anyone running #994 on Miles.** Arms that run one after the other
   need separate JIT caches (a shared cache hands the second arm the first arm's compiles), and
   the caches belong on node-local storage (on the shared filesystem a fresh Inductor cubin
   intermittently failed to load). An earlier round with one shared cache is kept under
   `shared-cache/`, marked not comparable.
6. **Already-aligned arm.** SGLang deterministic inference refuses the `dsa` attention backend,
   so no already-aligned rollout arm runs for K3.1 on this image. The attempt is recorded as
   `shared-cache/l4-n1/aligned-sgldet/UNSUPPORTED.json`.

Each cell folder (`l4-n1/`, `l4-n1-policy/`, `l4-n2/`, ... `l13-n2-policy/`) contains
`comparison.json`, the native and strict `run.json`, `command.txt`, `runtime.log`, `launch.json`,
`perf.jsonl`, the raw traces, `bundle-probe.json` and `bundle-create-refusal.txt`; the four
`score_centering` cells also have `performance.json` / `.png`. All files are redacted.

## The same tools on H100 (`h100/`)

Four 4-layer cells ran on H100 with 4 GPUs per node, on the fixed #1008 head `4577efc9b`: 1 x 4 and 2 x 4, each with
`score_centering` and with `policy_loss`. #992, #994 and #995 behaved exactly as on B200:
* #992 accepted both `score_centering` cells in the labelled scope mode, now `h100-reduced-fixture-scope-substituted`,
  as `comparison-check.v1`. The two `policy_loss` cells are conditions-only, with their strict provenance accepted.
* #994 wrote `perf-report.v1` and `performance.png` for both `score_centering` cells.
* #995 `create` refused every cell with the same `Missing required CUDA evidence files`, because there is still no
  row 54 consistency report for these runs. `create-probe` + `verify` passed on the redacted bytes: 32 and 42
  artifacts (`score_centering`, 1 and 2 nodes), 30 and 40 (`policy_loss`).

One measurement trap to add for #994 on 2 nodes: in both 2-node cells the native arm's train phase moved between 36 s
and 70-110 s from step to step, while strict stayed flat. A median of 5 steps can then show a train "speedup" that is
only native noise (0.52x and 0.85x here). Reading `perf.jsonl` per step shows it.
