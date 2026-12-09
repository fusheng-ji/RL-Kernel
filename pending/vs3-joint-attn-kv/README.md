# vs3-joint-attn-kv: evidence for RFC #1015 rows 11-14

- `charts/`: prior-art survey charts (rendered at c522d934d from `b200/survey-d9805d6db/prior_art.json`).
- `b200/gate-84bf20714/`: 1x B200 at commit 84bf20714. `joint_attention.json` (rows 11/12), `kv_cache.json` (row 13), `streaming_replay.json` (row 14, run with `--weights`: 88 runs incl. the real-weight Avatar Mini layers 0-1 arm), their logs, `pytest.log` (tests/models/vidu_s3), `env.txt`, `gpus.txt`. The real-weight runs keep counts and verdicts only; their `final_latent` digests are removed.
- `b200/survey-d9805d6db/`: 1x B200 at commit d9805d6db. `prior_art.json` (12 arms x 10 cases), `priorart.log`, `env.txt`, `gpus.txt`.
- `h100/`: copies of `results/s1-r1/` files from commit e89f67d7d (handoff f43e3ff7e, 1x H100 94 GB): `row11_12`, `row13`, `row14` JSON/log, `verdict.txt`, `env.txt`. Row 14 there ran without `--weights` (80 runs, no real-weight arm).

Paths are masked as `<ENV>` (base env), `<VENV>` (prior-art venv) and `<RLK>` (source tree).
