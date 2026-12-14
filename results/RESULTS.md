# RFC #954 rows 18-21 + 23 (GDN at Qwen3.8-27B size) on H100 (2026-12-14)

Pin `25c15884067089d81a2e7d7179def781b1c24741` (handoff `43967d25a`), `run.sh` as written, one H100 (GPU idle: 0 MiB of
95,830 MiB used before the start). torch 2.13.0+cu130, Triton 3.7.1; pure Triton, `CUDA_HOME` not set, `LD_LIBRARY_PATH` empty
(no libcudart on it); see `launch.txt`. Tree clean before and after.

| Step | passed | skipped | failed | time |
|---|---|---|---|---|
| S0 environment | capability `(9, 0)`, operators and FP64 oracle importable | - | - | - |
| S1 rows 21 + 23 (backward, state) | 18 | 0 | 0 | 75 s (B200 53 s) |
| S2 rows 18-20 (forward invariances) | 22 | 0 | 0 | 15 s (B200 12 s) |
| S3 other GDN tests | 273 (40 deselected: the S1 / S2 files) | 0 | 0 | 129 s cold cache (B200 92 s) |

No failure and no skip: vLLM 0.30.0 is installed in the environment, so the one allowed skip (the audited vLLM decode kernel)
did not occur and that test ran and passed.

**`-s` report lines:**

S1:
```
[bwd-vs-fp64] lengths=[33] out=1.85e-07 bank=2.38e-07 dqkv=2.14e-07 da=2.29e-07 db=1.62e-07 dA_log=2.62e-07 ddt_bias=3.26e-07 dstate=5.07e-09
[bwd-vs-fp64] lengths=[17, 1, 9] out=2.00e-07 bank=1.21e-07 dqkv=1.54e-07 da=1.75e-07 db=1.58e-07 dA_log=1.88e-07 ddt_bias=2.63e-07 dstate=1.00e-07
[bwd-l1] tokens=8192 fwd_bwd_ms=2852.4 peak_extra_mib=2957
```
(B200: `[bwd-l1]` 2035 ms, 2957 MiB extra.)

S2:
```
[gates-vs-fp64] max_abs_g_err=2.302e-05 max_abs_beta_err=9.106e-08
[softplus-form] kernel_form=log(1+exp) g(-20)=-0.0000e+00 naive=-0.0000e+00 log1p=-2.0612e-09
[rec-vs-cpu] rel_state_err=2.093e-07 max_abs_out_err=3.052e-05
```

Redaction: paths replaced with `<RLK>`, `<OUT>`, `<ENV>`, `<HOME>`, `<TMP>` (escaped in `junit.xml`, which still parses);
host names removed.
