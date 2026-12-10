# INK-54/56 SGLang strict binding S0-S7 on H100, p1029-r1: SUMMARY

Handoff `handoff/h100-ink56-sglang-binding-20261210` at `c08a8d8a7` (code `a7f27a938`), `TAG=p1029-r1`, TP1, Miles image, Inkling-2-Mini-bf16.

## Versions (S0 `env.txt`)

- Python 3.12.16, torch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0 (line 1, field 4), NVIDIA H100 (9, 0)
- sglang 99f0be56153d55b79b08301543ab046583890ccc
- miles 1e1d3fe833fcd79c072c35149a56937536492559
- Driver 580.178.04 (S0 `gpu.txt`).

The dispatcher's summary line said "triton version not found in env.txt": that was a grep bug in our runner (it looked for a `triton` label; line 1 has no labels). Triton 3.8.0 is in `env.txt`.

## Stages

| stage | result | gates (PASS / FAIL lines) | kernel ids |
|---|---|---|---|
| S0 | OK: CHECKPOINT_IDENTICAL, package visits 48 | - | - |
| S1 | ALL_PASS | 7 / 0 | - |
| S2 | ALL_PASS | 21 / 0 | one set |
| S3 | ALL_PASS | 18 / 0 | one set |
| S4 | ALL_PASS | 21 / 0 | one set |
| S5 | ALL_PASS | 22 / 0 | one set |
| S6 | ALL_PASS | 21 / 0 | one set |
| S7 | ALL_PASS | 22 / 0 | one set |

## INFO kernel ids (as `gate.txt` prints them)

S2:

```
INFO kernel ids arith=v1;triton=3.8.0;ptxas=cuda_12.9.r12.9/compiler.36037853_0;attention=rl_engine.inkling2.strict_attention.reference[tile64,det_gemm_fp32 qk/pv,pair-tree denom];moe=rl_engine.inkling2.strict_moe.reference[expert_rows via det_linear];gemm=rl_engine.triton.det_gemm_fp32[64x64x32,no-split-k,ieee]
```

S3:

```
INFO kernel ids arith=v1;triton=3.8.0;ptxas=cuda_12.9.r12.9/compiler.36037853_0;attention=rl_engine.inkling2.strict_attention.reference[tile64,det_gemm_fp32 qk/pv,pair-tree denom];moe=rl_engine.inkling2.strict_moe.reference[expert_rows via det_linear];gemm=rl_engine.triton.det_gemm_fp32[64x64x32,no-split-k,ieee]
```

S4:

```
INFO kernel ids arith=v2;triton=3.8.0;ptxas=cuda_12.9.r12.9/compiler.36037853_0;attention=rl_engine.triton.inkling2_attention[ebbf10913,varlen+paged,bf16-out,fused-sink-gate];moe=rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge+bf16-experts=torch._grouped_mm[cutlass,no-split-k];gemm=rl_engine.triton.inkling2_rowwise_tc_gemm[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order;cast-in-epilogue]+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]
```

S5:

```
INFO kernel ids arith=v2;triton=3.8.0;ptxas=cuda_12.9.r12.9/compiler.36037853_0;attention=rl_engine.triton.inkling2_attention[ebbf10913,varlen+paged,bf16-out,fused-sink-gate];moe=rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge+bf16-experts=torch._grouped_mm[cutlass,no-split-k];gemm=rl_engine.triton.inkling2_rowwise_tc_gemm[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order;cast-in-epilogue]+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]
```

S6:

```
INFO kernel ids arith=v3;triton=3.8.0;ptxas=cuda_12.9.r12.9/compiler.36037853_0;attention=rl_engine.triton.inkling2_attention[ebbf10913,varlen+paged,bf16-out,fused-sink-gate];moe=rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge+bf16-experts=torch._grouped_mm[cutlass,no-split-k];gemm=rl_engine.triton.inkling2_rowwise_tc_gemm[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order;cast-in-epilogue]+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]
```

S7:

```
INFO kernel ids arith=v3;triton=3.8.0;ptxas=cuda_12.9.r12.9/compiler.36037853_0;attention=rl_engine.triton.inkling2_attention[ebbf10913,varlen+paged,bf16-out,fused-sink-gate];moe=rl_engine.triton.inkling2_moe[d6038218e,interleaved-w13]+ink28-slot-order-merge+bf16-experts=torch._grouped_mm[cutlass,no-split-k];gemm=rl_engine.triton.inkling2_rowwise_tc_gemm[bf16-mma,fp32-acc,bm128-bk64,no-split-k;dw=row-chunks-in-order;cast-in-epilogue]+bf16-fwd-dx=torch._grouped_mm[cutlass,no-split-k]
```

## Throughput and seconds (INFO lines)

S1:

```
INFO throughput native.pt {"requests": 16, "tokens": 1024, "seconds": 1.9666361808776855, "tokens_per_s": 520.686037385421} seconds {"prefill_solo": 29.291496753692627, "prefill_conc16": 4.764640808105469, "gen_solo": 14.641062498092651, "gen_conc16": 4.404407024383545, "prefill_tokens": 51990}
INFO throughput passthrough.pt {"requests": 16, "tokens": 1024, "seconds": 1.9501631259918213, "tokens_per_s": 525.0842795415949} seconds {"prefill_solo": 4.710744380950928, "prefill_conc16": 3.491851568222046, "gen_solo": 14.28847074508667, "gen_conc16": 2.263821601867676, "prefill_tokens": 51990}
```

S2:

```
INFO throughput {"requests": 16, "tokens": 1024, "seconds": 169.26123118400574, "tokens_per_s": 6.0498201084618035} seconds {"prefill_solo": 102.32183837890625, "prefill_conc16": 75.82790088653564, "gen_solo": 580.138653755188, "gen_conc16": 170.7644500732422, "prefill_tokens": 51990}
```

S3:

```
INFO throughput {"requests": 4, "tokens": 64, "seconds": 22.37489914894104, "tokens_per_s": 2.860348088005974} seconds {"prefill_solo": 64.13170862197876, "prefill_conc16": 57.92157578468323, "gen_solo": 43.94737482070923, "gen_conc16": 23.076874494552612, "prefill_tokens": 11824}
```

S4:

```
INFO throughput {"requests": 16, "tokens": 1024, "seconds": 15.787806987762451, "tokens_per_s": 64.8601798079828} seconds {"prefill_solo": 34.10678696632385, "prefill_conc16": 6.029723644256592, "gen_solo": 247.58320140838623, "gen_conc16": 17.679408073425293, "prefill_tokens": 51990}
```

S5:

```
INFO throughput {"requests": 16, "tokens": 1024, "seconds": 4.071850299835205, "tokens_per_s": 251.4827227419051} seconds {"prefill_solo": 13.72839069366455, "prefill_conc16": 6.46587872505188, "gen_solo": 51.73922848701477, "gen_conc16": 4.79430365562439, "prefill_tokens": 51990}
```

S6:

```
INFO throughput {"requests": 16, "tokens": 1024, "seconds": 13.158171653747559, "tokens_per_s": 77.82236217509414} seconds {"prefill_solo": 46.143319606781006, "prefill_conc16": 3.299182176589966, "gen_solo": 200.92829847335815, "gen_conc16": 14.150599241256714, "prefill_tokens": 51990}
```

S7:

```
INFO throughput {"requests": 16, "tokens": 1024, "seconds": 3.2256228923797607, "tokens_per_s": 317.4580644312472} seconds {"prefill_solo": 9.601712942123413, "prefill_conc16": 3.371408224105835, "gen_solo": 32.26438045501709, "gen_conc16": 3.911898612976074, "prefill_tokens": 51990}
```

## Memory

No per-stage peak is recorded. Each `stage.log` ends with an `nvidia-smi` memory.used snapshot taken after its servers stopped; with several stages sharing the node it shows the other stages' cards too, so it is not a per-stage peak (S1 S3 S4 S5 S6 show 90-92 GB in use on a busy card at that moment).

## Placement

One node, one 4-GPU step of the Miles image (`-c 32 --mem 400G`, as `run_parallel.sbatch`): `run_parallel.sh S0+S1+S6:0 S2+S7:1 S3+S4:2 S5:3`, port 31000 + 211 x GPU. Step 06:24-07:19 CET (55 min), `parallel rc=0`, srun rc=0. Each stage's console is `ink56-sglang-<stage>-p1029-r1.console` next to its `stage.log`.

## Deviations

- `MEM=0.80` (`--mem-fraction-static 0.80`), as the README states.
- No exit 96, no rerun, no not-green attempt.
- Redacted copy; binaries byte for byte (sha256 of all `.pt` files unchanged by redaction; all 7157 load with `torch.load`). `routes/` sent in full (each under 200 MB). Left out: `tmp/`, `triton-cache/`, `prompts.pt`, `checkpoint-bf16.sha256`.
