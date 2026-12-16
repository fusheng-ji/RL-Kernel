# H100 results: TC, `h3_image_lora_gradient_gate` (#882, RFC #738) TP4 x CP2 ring on 2 x 4 H100, handoff `510b28ff0`

Code `a1ca4b230` (LG's clean checkout), compared with LG's H100 canonical digests (`../LG/canonical/canonical.json`, sha256 `29a48f05…`). The run used a copy of that file (`canonical-used.json`, same sha256, `canonical-used.sha256`); it is not repeated here. `check.txt` is the handoff's gate check, `launch.txt` how the run was started.

| Task | Exit codes | Headline |
|---|---|---|
| TC | build 0; capture 0; `tp4-cp2-ring` 0; `check` 0 | PASS: `ok` True, 8 steps x 8 ranks x 8 flags = 512 rank checks true, `first_differing` empty, 671 gradients per step; extension `True h3-cuda-strict-v1 3.7.1` on both nodes; layout 4 + 4; LG canonical sha256 `29a48f05…`; inputs equal LG's |

Step-5 seconds and peak memory (rank 0): `t2i_upscaled` 8.9 s, 65.8 GiB (B200 6.3 s, 65.7 GiB); `edit_two_refs` 100.6 s,
74.0 GiB (B200 82.6 s, 73.7 GiB). `load_seconds` 96.2. SM90 rows in readback: `o_gemm`, `gate_up_gemm`, `down_gemm` True.
Run inside an allocation already held (`TC/launch.txt`); no NCCL exception, step f not run. `inputs/*.safetensors` not sent.
