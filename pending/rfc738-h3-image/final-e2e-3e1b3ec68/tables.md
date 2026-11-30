### Gate

Row gate **true**; verifier: seal yes, gate recomputed equal yes, step tensors re-hashed yes, bundles yes.

| Gate item | `t2i_upscaled` | `edit_two_refs` |
|---|---|---|
| 1. matched inputs (P/P = P/R by digest, R arms = bundle) | yes (9 checks) | yes (9 checks) |
| 2-4. six evaluations, heads 0-5, provenance and hashes, finite metrics (per arm) | yes (24 checks) | yes (24 checks) |
| 5a. each engine's P/R = its replay | yes (3 checks) | yes (3 checks) |
| 5b. R/R across runtimes (directly, every torch build) | yes (5 checks) | yes (5 checks) |
| 5c. strict repeats bitwise | yes (6 checks) | yes (6 checks) |
| no missing arm | yes | yes |
| TP4 strict arms = their `Grid(1, 1)` replay | yes (4 checks, both fixtures) | |
| fixture gate | yes | yes |

### Strict path exactness

| Check | `t2i_upscaled` | `edit_two_refs` |
|---|---|---|
| R/R: sglang R/R = diffusers R/R | yes | yes |
| R/R: sglang R/R = stack loop in 2.13.0+cu130 | yes | yes |
| R/R: stack R/R final = bundle chain | yes | yes |
| R/R: vllm_omni R/R = diffusers R/R | yes | yes |
| R/R: vllm_omni R/R = stack loop in 2.14.0+cu130 | yes | yes |
| P/R = replay: Diffusers | yes | yes |
| P/R = replay: SGLang | yes | yes |
| P/R = replay: vLLM-Omni | yes | yes |
| repeat, strict: diffusers P/R | yes | yes |
| repeat, strict: diffusers R/R | yes | yes |
| repeat, strict: sglang P/R | yes | yes |
| repeat, strict: sglang R/R | yes | yes |
| repeat, strict: vllm_omni P/R | yes | yes |
| repeat, strict: vllm_omni R/R | yes | yes |
| repeat, observe (reported): diffusers P/P | yes | yes |
| repeat, observe (reported): diffusers R/P | yes | yes |
| repeat, observe (reported): sglang P/P | yes | yes |
| repeat, observe (reported): sglang R/P | yes | yes |
| repeat, observe (reported): vllm_omni P/P | yes | yes |
| repeat, observe (reported): vllm_omni R/P | yes | yes |

### Across torch builds (distances; the gate checks R/R equality above)

| Pair | Fixture | step-0 velocity rel L2 | step-5 latent rel L2 | decoded PSNR |
|---|---|---|---|---|
| vLLM-Omni R/R (torch 2.14) vs Diffusers R/R (torch 2.13) | `t2i_upscaled` | 0 | 0 | 49.6 dB |
| vLLM-Omni TP4 R/R (torch 2.14) vs Diffusers R/R (torch 2.13) | `t2i_upscaled` | 0.0108 | 0.113 | 26.7 dB |
| vLLM-Omni R/R (torch 2.14) vs Diffusers R/R (torch 2.13) | `edit_two_refs` | 0 | 0 | 51.8 dB |
| vLLM-Omni TP4 R/R (torch 2.14) vs Diffusers R/R (torch 2.13) | `edit_two_refs` | 0.028 | 0.0922 | 30.0 dB |

### Arm distances to the runtime's own R/R

Relative L2 of the target-row velocity at step 0 and of the latent after step 5; decoded PSNR against that runtime's R/R output. P/P vs R/P isolates the preprocessing.

| Runtime | Fixture | Pair | step-0 velocity | step-5 latent | decoded PSNR |
|---|---|---|---|---|---|
| Diffusers | `t2i_upscaled` | P/P vs R/R | 0.0138 | 0.174 | 22.8 dB |
| Diffusers | `t2i_upscaled` | R/P vs R/R | 0.0138 | 0.174 | 22.8 dB |
| Diffusers | `t2i_upscaled` | P/R vs R/R | 0 | 0 | bitwise |
| Diffusers | `t2i_upscaled` | P/P vs R/P | 0 | 0 | bitwise |
| Diffusers | `edit_two_refs` | P/P vs R/R | 0.0274 | 0.0932 | 30.2 dB |
| Diffusers | `edit_two_refs` | R/P vs R/R | 0.0274 | 0.0932 | 30.2 dB |
| Diffusers | `edit_two_refs` | P/R vs R/R | 0 | 0 | bitwise |
| Diffusers | `edit_two_refs` | P/P vs R/P | 0 | 0 | bitwise |
| vLLM-Omni | `t2i_upscaled` | P/P vs R/R | 0.0204 | 0.282 | 18.4 dB |
| vLLM-Omni | `t2i_upscaled` | R/P vs R/R | 0.0214 | 0.333 | 17.0 dB |
| vLLM-Omni | `t2i_upscaled` | P/R vs R/R | 0.0142 | 0.181 | 22.7 dB |
| vLLM-Omni | `t2i_upscaled` | P/P vs R/P | 0.0128 | 0.216 | 20.6 dB |
| vLLM-Omni | `edit_two_refs` | P/P vs R/R | 1 | 0.786 | 12.1 dB |
| vLLM-Omni | `edit_two_refs` | R/P vs R/R | 0.0344 | 0.109 | 28.8 dB |
| vLLM-Omni | `edit_two_refs` | P/R vs R/R | 1 | 0.773 | 11.9 dB |
| vLLM-Omni | `edit_two_refs` | P/P vs R/P | 1 | 0.786 | 12.1 dB |
| SGLang | `t2i_upscaled` | P/P vs R/R | 0.0177 | 0.161 | 23.8 dB |
| SGLang | `t2i_upscaled` | R/P vs R/R | 0.0184 | 0.195 | 22.0 dB |
| SGLang | `t2i_upscaled` | P/R vs R/R | 0.0149 | 0.155 | 23.9 dB |
| SGLang | `t2i_upscaled` | P/P vs R/P | 0.0152 | 0.226 | 21.0 dB |
| SGLang | `edit_two_refs` | P/P vs R/R | 0.998 | 0.752 | 12.3 dB |
| SGLang | `edit_two_refs` | R/P vs R/R | 0.0303 | 0.146 | 26.8 dB |
| SGLang | `edit_two_refs` | P/R vs R/R | 0.997 | 0.744 | 12.5 dB |
| SGLang | `edit_two_refs` | P/P vs R/P | 0.999 | 0.75 | 12.4 dB |
| vLLM-Omni TP4 | `t2i_upscaled` | P/P vs R/R | 0.0206 | 0.27 | 18.5 dB |
| vLLM-Omni TP4 | `t2i_upscaled` | P/R vs R/R | 0.0139 | 0.137 | 25.5 dB |
| vLLM-Omni TP4 | `edit_two_refs` | P/P vs R/R | 1 | 0.782 | 11.6 dB |
| vLLM-Omni TP4 | `edit_two_refs` | P/R vs R/R | 0.996 | 0.737 | 12.6 dB |

### Each runtime's own preprocessing (P start, last repeat) vs the R bundle

| Fixture | Runtime | text tags equal | text states rel L2 | reference rows rel L2 | target noise rows rel L2 |
|---|---|---|---|---|---|
| `t2i_upscaled` | Diffusers | yes | 0 | – | 0 |
| `t2i_upscaled` | vLLM-Omni | yes | 0.00299 | – | 0 |
| `t2i_upscaled` | SGLang | yes | 0.00297 | – | 0 |
| `edit_two_refs` | Diffusers | yes | 0 | 0 | 0 |
| `edit_two_refs` | vLLM-Omni | yes | 0.445 | 0.0516 | 1.41 |
| `edit_two_refs` | SGLang | yes | 0.442 | 0.0516 | 1.41 |

### Timing split (seconds, last repeat of each arm)

`t2i_upscaled`

| Runtime | Arm | text | VAE enc | transformer | comm | scheduler | VAE dec | resize | transformer per call (steady) | request total |
|---|---|---|---|---|---|---|---|---|---|---|
| Diffusers | P/P (r1) | 0.12 | 0.00 | 1.48 | 0.00 | 0.00 | 1.25 | 0.47 | 0.248 | 4.7 |
| Diffusers | R/P (r1) | 2.29 | 0.00 | 1.49 | 0.00 | 0.00 | 1.30 | 0.05 | 0.249 | 5.2 |
| Diffusers | P/R (r1) | 0.12 | 0.00 | 40.01 | 0.00 | 0.00 | 1.25 | 4.61 | 6.67 | 47.4 |
| Diffusers | R/R (r1) | 2.29 | 0.00 | 40.01 | 0.00 | 0.00 | 1.31 | 0.05 | 6.67 | 43.8 |
| vLLM-Omni | P/P (r1) | 0.03 | 0.00 | 1.04 | 0.00 | 0.03 | 0.29 | 0.00 | 0.175 | 1.4 |
| vLLM-Omni | R/P (r1) | 0.03 | 0.00 | 1.03 | 0.00 | 0.03 | 0.29 | 0.00 | 0.173 | 1.4 |
| vLLM-Omni | P/R (r1) | 0.04 | 0.00 | 40.00 | 0.00 | 0.03 | 0.28 | 0.00 | 6.67 | 40.4 |
| vLLM-Omni | R/R (r1) | 0.04 | 0.00 | 40.00 | 0.00 | 0.03 | 0.28 | 0.00 | 6.67 | 40.4 |
| SGLang | P/P (r1) | 0.05 | 0.00 | 0.96 | 0.00 | 0.44 | 0.03 | 0.00 | 0.162 | 1.5 |
| SGLang | R/P (r1) | 0.05 | 0.00 | 0.96 | 0.00 | 0.60 | 0.03 | 0.00 | 0.162 | 1.6 |
| SGLang | P/R (r1) | 0.04 | 0.00 | 39.89 | 0.00 | 0.45 | 0.03 | 0.00 | 6.65 | 40.4 |
| SGLang | R/R (r1) | 0.04 | 0.00 | 39.89 | 0.00 | 0.60 | 0.03 | 0.00 | 6.65 | 40.6 |
| vLLM-Omni TP4 | P/P (r1) | 0.05 | 0.00 | 0.56 | 0.21 | 0.03 | 0.16 | 0.00 | 0.0951 | 1.8 |
| vLLM-Omni TP4 | P/R (r0) | 0.16 | 0.00 | 14.23 | 0.48 | 0.07 | 0.58 | 0.01 | 2.02 | 23.1 |
| vLLM-Omni TP4 | R/R (r0) | 0.05 | 0.00 | 11.53 | 0.42 | 0.04 | 0.16 | 0.00 | 1.98 | 19.4 |

`edit_two_refs`

| Runtime | Arm | text | VAE enc | transformer | comm | scheduler | VAE dec | resize | transformer per call (steady) | request total |
|---|---|---|---|---|---|---|---|---|---|---|
| Diffusers | P/P (r1) | 0.72 | 1.01 | 6.94 | 0.00 | 0.00 | 1.40 | 0.00 | 1.16 | 12.3 |
| Diffusers | R/P (r1) | 1.66 | 1.02 | 6.96 | 0.00 | 0.00 | 1.47 | 0.00 | 1.16 | 11.8 |
| Diffusers | P/R (r1) | 0.72 | 1.01 | 502.59 | 0.00 | 0.00 | 1.40 | 0.00 | 83.8 | 507.9 |
| Diffusers | R/R (r1) | 1.66 | 1.02 | 502.56 | 0.00 | 0.00 | 1.48 | 0.00 | 83.8 | 507.5 |
| vLLM-Omni | P/P (r1) | 0.78 | 1.05 | 5.43 | 0.00 | 0.06 | 0.30 | 0.00 | 0.901 | 7.7 |
| vLLM-Omni | R/P (r1) | 0.75 | 1.08 | 5.43 | 0.00 | 0.08 | 0.31 | 0.00 | 0.901 | 8.0 |
| vLLM-Omni | P/R (r1) | 0.73 | 1.05 | 501.43 | 0.00 | 0.08 | 0.30 | 0.00 | 83.6 | 503.7 |
| vLLM-Omni | R/R (r1) | 0.75 | 1.06 | 501.43 | 0.00 | 0.08 | 0.31 | 0.00 | 83.6 | 503.9 |
| SGLang | P/P (r1) | 0.77 | 1.06 | 5.05 | 0.00 | 0.89 | 0.06 | 0.00 | 0.844 | 7.9 |
| SGLang | R/P (r1) | 0.79 | 1.05 | 5.07 | 0.00 | 1.36 | 0.06 | 0.00 | 0.846 | 8.3 |
| SGLang | P/R (r1) | 0.77 | 1.02 | 501.25 | 0.00 | 0.89 | 0.06 | 0.00 | 83.5 | 504.0 |
| SGLang | R/R (r1) | 0.78 | 1.02 | 501.26 | 0.00 | 1.30 | 0.06 | 0.00 | 83.5 | 504.4 |
| vLLM-Omni TP4 | P/P (r1) | 0.60 | 0.71 | 1.89 | 0.47 | 0.06 | 0.16 | 0.00 | 0.313 | 4.6 |
| vLLM-Omni TP4 | P/R (r0) | 0.74 | 0.34 | 169.72 | 1.61 | 0.07 | 0.16 | 0.00 | 28.3 | 194.0 |
| vLLM-Omni TP4 | R/R (r0) | 0.55 | 0.30 | 170.02 | 1.61 | 0.07 | 0.73 | 0.00 | 28.4 | 195.1 |

### Peak device memory (nvidia-smi, MiB; vLLM-Omni and SGLang include the engine's pre-allocated pool)

| GPU role | peak MiB |
|---|---|
| Diffusers (all four arms) | 75238 |
| vLLM-Omni observe TP1, then TP4 rank 0 | 121866 |
| vLLM-Omni strict TP1 | 125856 |
| SGLang observe, then strict | 126628 |
| pytest (new tests and the image suite) | 69452 |
| vLLM-Omni TP4 rank 1 | 88822 |
| vLLM-Omni TP4 rank 2 | 88822 |
| vLLM-Omni TP4 rank 3 | 88822 |

### Tests

- new-img: 35 passed in 69.09s (0:01:09)
- new-sgl: 35 passed in 56.88s
- new-vllm: 35 passed in 53.20s
- suite-img: 710 passed, 26 skipped in 676.40s (0:11:16)
