# RFC #924 row 03 `native_miles_baseline`: 4 x 8 B200 native run

Upstream Miles Kimi-K3.1 W4A16 text-only LoRA RL recipe (32xH200 layout, arguments unchanged), run on
4 x 8 B200 against `moonshotai/Kimi-K3.1-Pro` @ `80aff651`, image `radixark/miles:kimi-k31`
(`sha256:7b640c2b…3962`; Miles `921999cc0`, SGLang `35708f76`, Megatron-LM `eb547f33e`),
`--num-rollout 2`, seed 42. Observation-only additions: `--save-interval 1` and Miles' rollout dump.

| File | Content |
| --- | --- |
| `manifest.json` | `kimi-k31.native-run.v1`: commits, image digest, checkpoint identity, dataset SHA-256, topology, gates |
| `evidence.json` | gates N1-N4 (all pass) |
| `plan.json` | resolved launcher plan (recipe argv) |
| `identity.json` | in-image commits and dirty flags, torch / CUDA / Triton |
| `gpu.txt` | GPU inventory (32 x B200) |
| `checkpoint.json` | #953 full checkpoint report (96/96 shards) |
| `probe_tokens.json`, `probe.jsonl.gz` | fixed probe tokens and per-window FP32 logprobs from both engines |
| `native.log.gz` | Miles launcher log |
| `nodes/` | tails of the per-node logs |

All files are redacted (run directory `<RUN>`, other paths `<path>`, addresses `<ip>`, host and user
names `<redacted>`), and a residue scan over every file, gzip included, is clean.
