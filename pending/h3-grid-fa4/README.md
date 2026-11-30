# H3 grid on FA4 deterministic attention (RFC #420 `cuda_perf_closeout`): evidence (2026-11-29)

Code: `feat/h3-grid-fa4` @ `d22291c3a` (three commits on #881's head `6ff9e7b1f`). Hosts are `node-a`; paths are
placeholders (`<E>` torch 2.13 env, `<E-G6>` torch 2.14 + vLLM 0.33 env, `<PROVIDER>`, `<FORK>`, `<DATA>`, `<TMP>`).

| Folder | What |
|---|---|
| `charts/` | `g6-step.png`, `attention-candidates.png`, their tables (`tables.md`), the script and its inputs |
| `b200/attention-candidates/` | `h3_attention_candidates.py --seq 4296` on one B200 (report, log, env) |
| `b200/profile-before-h3full/` | `h3_grid_profile.py` on #881's head (attention `h3_full`): actor TP4 x CP2 ring and Ulysses, rollout TP4 |
| `b200/profile-after-fa4/` | the same with `--attention fa4 --cp-mode ulysses` |
| `b200/model-fa4/` | `h3_parallel_full_model.py --attention fa4 --cp-mode ulysses`: TP4 x CP2, TP8, PP2 x TP4 at 925 with LoRA, block inject |
| `b200/g5-fa4/` | `h3_grid_train_step.py --attention fa4 --cp-mode ulysses`, five rows (control included) |
| `b200/g6-rr-fa4/` | G6 R/R with the actor on `attention=fa4, cp_mode=ulysses`: one metrics line per step (`gate-lines.txt`), `smi.csv` |
| `b200/tests-torch213/` | the H3 GPU test set in the standard environment (torch 2.13), this PR |
| `tests-cpu/` | CPU suite with GPUs hidden (torch 2.14 env), this PR (`head-3.txt`) and #881's head (`base-3.txt`); `test_h3_visual_vae.py` and `test_h3_omni_model.py` run on their own (`vv-*.txt`, `omni-head-alone.txt`) |
| `b200/tests-torch214/` | the H3 GPU test set in the G6 environment, this PR vs #881's head, and the FA4 + ring files alone |

The G6 R/R run of #881's head (the "before" row) is in `pending/h3-grid-rope-row/b200/g6-rr-this-pr/` on this branch;
P/P is the same day's stock run. H100 results are on the fork's H100 results branches (linked from the PR).
