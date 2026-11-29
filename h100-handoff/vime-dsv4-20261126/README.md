# H100 任务包：vime DeepSeek V4（PR #2）在 Hopper 上的验证（2026-11-26）

## 为什么

[inaniloquentee/vime#2](https://github.com/inaniloquentee/vime/pull/2)（head `aebf8fea`）给 vime 加了 DeepSeek V4（`dsv4_hybrid`、mHC、hash-MoE、CSA/DSA、FP8 E4M3 + UE8M0 128×128 块缩放）。作者只在单机 MI300X 上跑过 4 层 50 步。我们在 B200（sm100）上做了 4 层的单机、跨机、一致性归因和 QAT，Hopper（sm90）上还没有任何数据。本轮回答两件事：

1. **能不能跑**：PR 加修复分支在 sm90 上能否构建、通过 PR 自带的检查、在单机和跨机上训练 50 步。
2. **B200 上的结论在 H100 上是否成立**：
   - 训练/rollout 的 logprob 差从第 0 步的约 0.09 开始，FP32 主参数（M2）下随训练增长到 3–4；
   - 训练端 QAT 能让它保持在 0.08–0.10。

sm90 和 sm100 的区别正好落在这条路径上：DeepGEMM、cuDNN DSA 和 FlashMLA 在 Hopper 上走的是另一套内核实现。所以 H100 的结果不能从 B200 推出来。（缩放格式本身不变：H100 的 V2 显示 vLLM 在 sm90 上也用 UE8M0，`e8m0_used: true`，和 B200 一样。）

本轮只跑 4 层的 checkpoint，43 层不在范围内。

| 任务 | 内容 | 硬件 | 时长（估） |
|---|---|---|---|
| **V0** | 导入 vLLM 镜像，在里面编译 sm90 的依赖，导出成 `vime-v4-env-sm90.sqsh` | 1 节点，1 GPU，48 CPU | 3–5 h（B200 上的编译约 4 h） |
| **V1** | 下载 7 个分片，切出 4 层 checkpoint（BF16 版可选） | CPU，能访问 Hub | 约 30 min |
| **V2** | preflight、PR 自带的 smoke 和单测、修复分支单测 | 1 GPU | 约 40 min |
| **V3** | T0、T1、T2 各 50 步；4 次确定性回放；`VIME_SKIP_GRAD_NORM` 在 EP2 下的检查 | 2 节点 × 4 H100，独占 | 3–5 h |
| **V4** | 漂移和 QAT：fp8-M2c 两次、qat-M2c 两次，各 24 步 | 2 节点 × 4 H100，独占 | 约 2 h |

V0 → V1 → V2 → V3 → V4 依次跑。V3 和 V4 可以排在同一对节点上，先后执行。V2 的 cuDNN DSA 项失败**不是**停止条件，见 V2。

### 第三轮（本 head）：在第一轮结果之上要重跑的部分

第一轮（`a517384fe`）的结果：V0、V1 通过，V3 的 T0/T1/T2/skip 通过（cuDNN DSA 在 sm90 上可用）。有三处没跑通，这一版改了实现：

| 第一轮的问题 | 原因 | 这一版 |
|---|---|---|
| V4 四个 case 在第 0 步的优化步 OOM | M2 的 FP32 主参数：PP1 × EP4 时专家不分片（专家 DP=1），每个专家参数 12 B（BF16 权重 2 + BF16 梯度缓冲 2 + 梯度的 FP32 副本 4 + FP32 主参数 4） | 修复分支新增 `--stateless-adam-compact-fp32-master`（M2c，见下）。B200 上数值与 M2 **逐位相同**，训练端峰值 87.7 → 57.4 GiB |
| V2 的 `smoke--num-layers_4` OOM | PR 的脚本在一张卡上同时保留全部权重和梯度（≥ 102 GiB） | 修复分支的脚本逐个检查、释放梯度（峰值约 60 GiB），作为新的一项 `smoke-fix--num-layers_4`。PR 原版在小于 110 GiB 的卡上跳过 |
| V3 的四个 det 回放在第一步前报错 | Megatron 的确定性 DSA 反向只在 SM100 上有 cuDNN 实现，sm90 直接报错 | det 回放按 GPU 自动选后端：SM100 用 cudnn，其余用 `none`（不用融合内核）。见 V3 |
| （B200 上排查 M2c 时发现）`--deterministic-mode` 下同样的输入在不同进程里梯度不同 | `@torch.compile` 的归约核由 inductor 在设备上计时选配置，进程之间可能不同 | `DET` 加 `TORCHINDUCTOR_DETERMINISTIC=1`，只用在 det 回放。见 V3 |

重跑步骤（`setup_sources.sh` 会把已有的 `vime-fix-run` 移到新的修复分支 head，补丁 0002 保留）：
1. 拉取本 head，重新跑 `setup_sources.sh`，把四行输出写进 SUMMARY。V0、V1 不用重跑。
2. V2 重跑（`runs/smoke/` 先移进 `not-green-attempts/`）。
3. V3：只重跑四个 det 回放。把第一轮的 `runs/core-r2/det-*` 移进 `not-green-attempts/`，然后 `SUITE=core-r2 ONLY="det-R0a det-R0b det-R1 det-R2" sbatch … core.sbatch`。T0-50 的 `roll/0.pt` 还在，其他 case 有 `rc`，不会重跑。
4. V4：直接提交 `drift.sbatch`。case 名字改成了 `*-M2c-*`，不会和第一轮的 `*-M2-*` 冲突。

### 三种优化器设置

| | 参数 | 主参数 | 每个专家参数（EP4，专家 DP=1） | 用在 |
|---|---|---|---|---|
| M1 | `--use-stateless-adam --use-precision-aware-optimizer` | **没有**：StatelessAdam 强制 `master_weights=False`，更新直接舍入进 BF16，小于半个 BF16 ulp 的更新丢失 | 4 B | V3（PR 的默认组合，lr 1e-6） |
| M2 | `--use-stateless-adam` | FP32 | 12 B（含梯度的 FP32 副本） | B200 的漂移参考 |
| M2c | M1 加 `--stateless-adam-compact-fp32-master` | FP32，存成 BF16 权重（主参数的 RNE 舍入）+ int16 余数 + 1 位平局标记，每步精确还原 | 6.125 B | V4 |

M1 的这一点是这次读代码时发现的：在 lr 1e-5 的单测里，50 步后 M1 只改了 14% 的权重，FP32 主参数改了 55%。V3 的 lr 1e-6 下这意味着大部分更新被舍掉，V3 只看能不能跑、跨拓扑是否一致，不看训练效果。

M2c 要和 M2 逐位相同，除了主参数，还得让梯度范数和裁剪看到与 M2 一样的数：M2 把 BF16 梯度缓冲复制成 FP32（`.grad = main_grad.float()`），范数和裁剪都在 FP32 副本上做；precision-aware 路径直接交出 BF16 缓冲，范数核读 BF16 时求和顺序不同，裁剪也会原地舍入到 BF16。所以 M2c：
- BF16 与 FP32 混在一起的参数列表（稠密部分，很小）照 M2 做 FP32 副本；
- 全 BF16 的列表（专家，显存的大头）不复制：范数读到的值和顺序与 M2 相同，裁剪系数按 Megatron 的公式算出后由优化器乘到 FP32 上转值上；
- 副本在优化步之后立即释放。

B200 上的确定性回放（PP1 × EP4，3 个 rollout，每步都比 1024 个 token 的训练 logprob）：M2c 对 M2、QAT 的 M2c 对 QAT 的 M2，三步全部逐位相同；训练端峰值 M2 87.7 GiB，M2c 57.4 GiB（`reference/pkgtest-b200.json`）。V4 的 QAT 探针也相应改了：M2c 下 BF16 权重是主参数的一部分，舍入到 FP8 网格的值不能交给优化器，所以探针在舍入前把未舍入的 BF16 值存到主机内存，在下一次优化步之前放回。两次优化步之间（logprob、前向反向、权重同步）模型里的权重与 M2 下完全相同。

## 占位符

- `<REPO>`：这个 fork 的 clone；`<THIS_DIR>`：本文件夹（`<REPO>/h100-handoff/vime-dsv4-20261126`）。
- `<WORK>`：共享文件系统上的工作目录，约 200 GB（镜像 19 + 22 GB，checkpoint 35 + 27 GB，可选 BF16 52 GB，jit 缓存和日志）。
- `<LOCAL_SCRATCH>`：节点本地盘。enroot 的数据和临时文件放这里，不要放网络文件系统。
- `<ACCOUNT>`、`<PARTITION>`：H100 集群上的账号和分区。

## 规则（与以前的 H100 轮次相同）

- **不改文件。** `src/` 下的 checkout 由 `setup_sources.sh` 建好以后，除了它打的补丁之外不再改动。每个作业把 commit 和 `git diff | sha256sum` 写进 `runs/<suite>/pins-<job>.txt`。本文件夹里的脚本也不改；只填 `env.sh`。
- **失败照实报告。** 不为了让结果通过而改脚本、配置、阈值或布局。失败的尝试原样放进 `not-green-attempts/`。重跑失败的项时换一个 `SUITE` 名。
- **OOM 是结果。** 不开 offload、不改切分、不调 `--max-tokens-per-gpu` 来硬塞。报告是哪个 rank、哪一段、峰值多少。
- **共享节点上不用 `pkill` 或 `ray stop --force`。** 它们会杀掉同账号其他作业的进程。每个 case 是独立的 `srun` step，由 Slurm 收尾。
- **不放宽安全设置**（ptrace、内核库发布者检查、超出脚本已有的 `trust_remote_code`）。遇到了就停下来报告。
- **只推结果分支**，不开 PR，不发评论。
- **交回前脱敏**：去掉集群、作业号、节点名、分区、用户名、`/home/...` 和 `/data/...` 等路径、IP、邮箱。`analyze.py` 的输出已经把主机名换成 `node-a`、`node-b`；日志要自己处理。`git add -f` 日志，`git commit -s`，不加 AI 署名行。

## 准备

```bash
export H=<THIS_DIR>
# 填好 env.sh 里的 W 和 SCRATCH（或在每次 sbatch 前 export W=<WORK> SCRATCH=<LOCAL_SCRATCH>）
bash $H/setup_sources.sh                 # 登录节点，无需 GPU
```

`setup_sources.sh` 在 `<WORK>/src` 下建好四个目录：

| 目录 | 内容 |
|---|---|
| `vime` | PR head `aebf8fea`，干净。PR 自带的检查在这里跑 |
| `vime-fix-run` | 修复分支 `f8220368`（`vime-fix.bundle` 里 4 个 commit，基于 `aebf8fea`）+ 补丁 0002，补丁不提交 |
| `Megatron-LM` | `ae76c60e6`，干净 |
| `Megatron-run` | `ae76c60e6` + 补丁 0004，补丁不提交 |

脚本最后打印四个目录的 commit 和 diff 哈希。把这几行原样写进 `SUMMARY.md`。期望：`vime` 和 `Megatron-LM` 的 diff 为空（`e3b0c442…`），`vime-fix-run` 为 `ea9498d46771cd6e`，`Megatron-run` 为 `95f19b25da8b1ff7`（与我们的 checkout 相同）。

修复分支的 4 个 commit：

- `973bca33`：依次在 `entrypoints/common`、`launchers`、`openai` 里找 vLLM 的 `FrontendArgs`。在 pin 的 vLLM 上，原来的路径不存在。
- `05803d49`：
  - `VIME_SKIP_GRAD_NORM` 在 EP>1 时不再在初始化阶段崩溃；
  - 梯度范数非有限时报错，不再静默继续。
- `a2d04354`：模型脚本加上 `--dsa-indexer-loss-coeff 0`，并补 README。
- `f8220368`（第三轮）：
  - StatelessAdam 新增 `--stateless-adam-compact-fp32-master`（M2c，见上）；
  - `tools/dsv4_checkpoint_layer_smoke.py` 在 post-accumulate hook 里逐个检查并释放梯度，并断言每个参数都收到了梯度；
  - 新增单测（CPU 和 CUDA）：位模式往返（随机位模式、±0、次正规数、平局、BF16 上溢、inf）；5 组超参数下 50 步与 FP32 主参数逐位相同；BF16 梯度加延后裁剪、FP32 梯度副本两种输入与 FP32 主参数路径逐位相同；FP32 参数原地更新；其他 dtype 报错。

补丁：

- 0002：`V4_ALLOW_NUMPY2=1` 时允许 numpy 2。镜像自带 numpy 2.2.6；装 numpy 1.26 会让 pandas 3 坏掉。
- 0003：上游 vLLM `14a5bb4ad` 的回移植，修复权重同步时 V4 mHC 的 post-load hook。由 `node_run.sh` 在容器里每次运行时打上，不进 `src/`。
- 0004：Megatron 按 dtype 分组求梯度范数。mHC 参数保持 FP32，而 TE 的 `multi_tensor_l2norm` 对 BF16/FP32 混合的列表返回 NaN；V2 的 `l2test.log` 会在 H100 上复现这一点。

**环境变量：** core 和 drift 不从调用方环境里继承 case 相关的变量：`common.sh` 固定 `CKPT=$W/ckpt/v4-4l`（drift 按 case 设），并清掉 `V4_ROUND_SYNC`、`V4_QAT`、`V4REWARD`、`VIME_SKIP_GRAD_NORM`、`EXTRA_ENV`。只有 `DSA_BACKEND`、`ONLY`、`STEPS_50`、`STEPS_24`、`CASES` 由调用方设置。H100 第一轮的 V3 就是因为调度脚本带进了另一个任务的 `CKPT`，所有 case 都在读 HF 配置时失败。

## V0. 构建环境（1 GPU）

```bash
sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:1 $H/build.sbatch
```

- 镜像固定为 `vllm/vllm-openai@sha256:cb12c301…`（vLLM `0.32.1rc1.dev361+g83c078d95`，torch 2.14.0+cu130）。enroot 里要写成 `docker://vllm/vllm-openai:sha256:<digest>`：`@sha256` 会被当成 user@host。脚本已经这样写了。
- 镜像的 entrypoint 会吞掉命令，所以每次 `enroot start` 都带 `--rc rc.sh`。
- **所有 pip 安装都以 `reference/constraints-b200.txt` 为约束**。它是 B200 的 freeze，去掉了下面这些本地编译的包。只从 pypi.org 装：宿主机传进容器的 `PIP_*` 变量会被清掉（包括 NGC 之类的 extra index），`PIP_CONFIG_FILE=/dev/null`。装不上就记一条 `STEP_FAIL`，不会再不带约束重试。
- 第一轮（`b88c1f51a`）在 H100 上失败过：受约束安装失败后回退成不带约束重装，pip 按当天的 PyPI 重新解析，装进了 `flash-attn-4`，`nvidia-cutlass-dsl` 也升到 4.8.1（`libs-cu13` 还是 4.8.0）。于是导入 `vllm` 时 `cutlass.cute` 缺 `ThrMma`。这个回退已经去掉。
- 脚本额外做三项检查，任何一项不过都记 `STEP_FAIL`，也不导出 sqsh：
  - 镜像自带的包要和 B200 freeze 一致（写到 `wheels-sm90/base-image-freeze.txt`）。不一致说明镜像不同。注意：`image.sha256` 是本地 sqsh 文件的哈希，每次 `enroot import` 都会变，不能用来比较镜像；镜像身份看 digest 和这项检查。
  - 最终环境除本地编译的包外要和 B200 freeze 逐行相同（差异写到 `wheels-sm90/freeze-diff-vs-b200.txt`）。
  - 不能装有 `flash-attn-4`。
- 编译并发 `MAX_JOBS` 取 `SLURM_CPUS_PER_TASK`（没设时为 32）。
- 所有 `enroot start` 前都设了 `ENROOT_MOUNT_HOME=n`（build、smoke、core、drift），容器里另外设 `PYTHONNOUSERSITE=1`。H100 第二次 V0 失败就是因为 `--root` 把宿主机 home 挂成了 `/root`：容器看到了 home 里的 user-site 包和上次留下的 `/root/FlashMLA`，于是报 `STEP_FAIL flashmla`、`freeze_differs_from_b200`、`flash-attn-4_installed`。FlashMLA 现在每次都重新 clone。
- 另外编译这些，都针对 sm90：
  - FlashAttention 2.8.3，打 C++20 补丁；
  - fast-hadamard-transform `f134af63`；
  - apex `10417ace`；
  - TransformerEngine `27486e03`（v2.18）；
  - FlashMLA `b7643bd5`（`nv_dev`）；
  - torch_memory_saver `8d30c59c`。
- wheel 缓存在 `<WORK>/wheels-sm90`。被抢占或失败后重新提交，已经编好的会跳过。

**期望：** 日志里没有 `STEP_FAIL`，结尾是 `IMPORTS_OK` 和 `BUILD_DONE`。`build_inner.sh` 在最后的导入检查里断言 capability 为 `(9, 0)`。把 `<WORK>/wheels-sm90/` 下的 `env-freeze-sm90.txt`、`base-image-freeze.txt`、`freeze-diff-vs-b200.txt`、`build-steps.log` 交回。B200 的对照是 `reference/env-freeze-b200.txt`，除了几个编出来的包的本地版本号以外应该相同。**任何一步 `STEP_FAIL` 都停下来报告**，不要换版本。

## V1. checkpoint（CPU）

```bash
bash $H/prep_ckpt.sh            # 加 --bf16 再生成 52 GB 的 BF16 版（只有 V4 的可选项要用）
```

- 来源是 `deepseek-ai/DeepSeek-V4-Flash-Base`，revision `8855555deef230a27a21a8d6f294b7b7497759b6`。只下载第 1–5、45、46 号分片和 4 个 json。
- `slice_ckpt.py` 保留嵌入、输出头和第 0–3 层，去掉 MTP，维度不变。
- 下载文件对 `reference/ckpt-download.sha256` 校验，必须全部 OK。
- 切片和 BF16 版对 `reference/ckpt-v4-4l*.sha256` 校验。若不一致，打印 `*_HASH_MISMATCH`，照实报告，可以继续跑。

## V2. preflight、smoke、单测（1 GPU）

```bash
sbatch -A <ACCOUNT> -p <PARTITION> --gres=gpu:1 $H/smoke.sbatch
```

**判定：** `smoke.sbatch` 的退出码就是 V2 的结果，以 `<WORK>/runs/smoke/V2-verdict.txt` 为准。
- 开始前先检查分到的 GPU 是空的（已用显存 ≤ 2 GiB，写到 `gpu-free.txt`）。不空就写 `FAIL gpu_not_free`，退出码 3，什么都不跑。这是排程的问题，换一张空卡重跑，那次尝试放进 `not-green-attempts/`。
- 下表里带 `rc=` 的八项（`pr-pytest`、三个 `smoke--*`、`rollout_smoke`、`runtime_checks`、`smoke-fix--num-layers_4`、`fix-pytest`）都要 `rc=0`（PR 原版 4 层 smoke 在小卡上为 `rc=skip_card_too_small`，也算通过），`pr-tree-status.txt` 要为空，才写 `PASS`、退出码 0；否则写 `FAIL` 和每项的 rc，退出码 1。
- `preflight.json`、`l2test.log` 是记录项，不进判定；cuDNN DSA 的处理见下面。

结果在 `<WORK>/runs/smoke/`：

| 文件 | 期望（B200 上的结果） |
|---|---|
| `preflight.json` → `device.capability` | `[9, 0]` |
| `preflight.json` → `deep_gemm` | 照实记录。B200 上是 `supported: true`、`e8m0_used: true`。H100 第一轮也是 `e8m0_used: true`（本包早先预计为 `false`，那是错的）：rollout 端的缩放格式与 B200 相同，V4 的 FP8/QAT 对照可以直接和 B200 比 |
| `preflight.json` → `cudnn_dsa.wrapper` | 照实记录。B200 上是 `true` |
| `preflight.json` → `fp8_grid.*.bitwise_equal` | `true`（两种形状都是）。探针的舍入和 vime 同步导出用的是同一张 UE8M0 网格。若为 `false`，V4 的 QAT 结果不能直接解释，照常跑 V4，但在 SUMMARY 里写明 |
| `l2test.log` | 纯 BF16、纯 FP32 的列表，TE 和 apex 都与 `ref` 一致。BF16/FP32 混合的列表都不对：B200 上 `mixed bf16-first` 两者都是 `nan`，`mixed fp32-first` 两者都是 0.1755（`ref` 0.1814）。这就是补丁 0004 的原因 |
| `pr-pytest.log` | B200：除 ROCm 专用项跳过外全部通过，`rc=0` |
| `smoke--layer-index_2.log`、`smoke--layer-index_3.log`、`smoke--num-layers_4.log` | B200 上分别匹配 546/545、540/539、2164/2160（PR 描述里写的数字是旧的，`aebf8fea` 加了 shared experts）。照实记录 H100 的数字。`--num-layers 4` 在一张卡上用 BF16 建整个 4 层切片（27.4B 参数，没有 EP），光权重加梯度就要 ≥ 102 GiB；卡小于 110 GiB 时（H100 94 GB）脚本不跑它，日志写 `SKIPPED`、`rc=skip_card_too_small`，判定算通过。H100 第一轮跑了它，OOM（进程占 90.9 GiB 时又申请 4 GiB），这是结构性的，不是 H100 的问题。修复分支的版本见下一行 |
| `rollout_smoke.log`、`runtime_checks.log` | `rc=0` |
| `smoke-fix--num-layers_4.log` | 修复分支的同一个 4 层 smoke（梯度逐个释放）：B200 `loaded=2164 … finite_gradient_tensors=2160`，`peak_allocated_gib=60.48`，`rc=0`。所有卡都跑 |
| `fix-pytest.log` | B200：`115 passed, 3 skipped`，`rc=0`（第一轮是 93，新增 22 个 StatelessAdam 单测） |
| `pr-tree-status.txt` | 空 |

**cuDNN DSA：** 若 `cudnn_dsa` 报错，或 V3 的 T0-50 在 DSA 内核里失败，先把那次尝试放进 `not-green-attempts/`，然后 V3、V4 全部改用 `export DSA_BACKEND=none`（`--dsa-kernel-backend none`，不用融合内核），在 SUMMARY 里写明。两种后端不要混用。

## V3. 核心验证（2 节点 × 4 H100，独占）

```bash
sbatch -A <ACCOUNT> -p <PARTITION> -N2 --gres=gpu:4 --exclusive $H/core.sbatch
```

设置：修复分支加 0002；M1，即 PR 默认的 StatelessAdam + precision-aware（直接在 BF16 上更新）；lr 1e-6。数据是 gsm8k 的提示（`data/gsm8k.jsonl`）。每步 8 个提示 × 4 个样本，回复 32 token，GRPO。

| case | 布局 | 每节点 GPU | 说明 |
|---|---|---|---|
| `T0-50` | 单机，训练 PP1 × EP2 + rollout 1 卡 | 3 | 同时保存 rollout，供回放使用 |
| `T1-50` | PP2 × EP2，PP 边界跨机 | 2 + 3 | 第 2 节点多一张卡给 rollout |
| `T2-50` | EP4，专家 all-to-all 跨机 | 2 + 3 | |
| `det-R0a`、`det-R0b` | 单机 PP1 × EP2，`--deterministic-mode` | 2 | 用 T0-50 第 0 步的 rollout 训一步，权重等于 checkpoint。DSA 后端见下 |
| `det-R1`、`det-R2` | T1、T2 的布局，确定性 | 2 + 2 | 同上 |
| `skip-T1-2` | T1 布局，`VIME_SKIP_GRAD_NORM=1`，2 步 | 2 + 3 | 修复前在初始化阶段崩溃 |

**确定性环境里加了 `TORCHINDUCTOR_DETERMINISTIC=1`（`common.sh` 的 `DET`）。** 第三轮在 B200 上发现：只有 `--deterministic-mode` 时，同样的输入在不同进程里会得到两种梯度之一（3 层 hash-MoE 的专家权重梯度、第 3 层 router 和 mHC 参数的梯度在 1e-7 相对量级上不同，其余梯度和全部权重逐位相同）。原因是 mHC 的辅助函数和 MoE router 里有 `@torch.compile`，inductor 会在设备上对归约核的几种配置计时、选最快的，不同进程可能选到不同配置，求和顺序随之改变。加上这个变量后，同一份 rollout 的回放在 5 个进程里逐位相同，跨作业也逐位相同。第一轮 B200 上 R0a 对 R0b 的"逐位相同"是在没有这个变量时得到的，有约一半的概率只是碰巧。

**det 回放的 DSA 后端。** Megatron 的确定性 DSA 稀疏注意力反向只有 cuDNN 在 SM100 上的实现，在 sm90 上直接报错（H100 第一轮：`deterministic DSA sparse-attention backward needs an SM100 GPU … got sm90 with 64 heads`）。所以 `core.sbatch` 按 compute capability 选：10.x 用 `cudnn`，其余（H100）用 `none`，即不用融合内核的 PyTorch 实现。capability 在 head 节点的一个 `srun --overlap -w <节点>` 步骤里查询，和各 case 启动方式相同：脚本自己所在的步骤可能没有 GPU（H100 第三轮把脚本作为 `srun --overlap` 步骤运行，在那里 `nvidia-smi` 输出 "No devices were found"，自动选择只是碰巧落到 `none`）。读不到 capability 时不再猜，`progress.txt` 记 `dsa_backend=undetected` 并跳过 4 个回放，错误输出在 `compute-cap.err`；这时用 `DET_DSA_BACKEND=cudnn|none` 手动指定后重跑（已完成的 case 会跳过）。`progress.txt` 里记下 `compute_cap` 和选到的后端；`gpus-<作业>.txt` 也改为逐节点在步骤内查询。B200 上用 `none` 跑过 R0a、R0b：逐位相同，峰值 78 GiB。H100 上 R0/R1/R2 之间的比较因此是 `none` 路径的结果，和 B200 的 cudnn 路径不直接可比；50 步的 T0/T1/T2 仍用 cudnn。

**T0 的布局与 B200 不同。**
- B200 的 T0 是 PP2 × EP1，切分 `Et*3|t*1L`，第 0 段峰值 113 GiB，94 GB 的卡放不下。
- 也不能把第 0 段切小：vime 要求 3 个 hash-MoE 层和嵌入在同一段（`moe_num_hash_layers <= n_decoders_with_embedding` 的断言）。
- 所以 H100 上的 T0 改为 PP1 × EP2，仍是单机。T1、T2 与 B200 相同。
- 我们在 B200 上用新布局冒烟跑过，峰值见 `reference/pkgtest-b200.json`。

每个 case 的输出在 `<WORK>/runs/core/<case>/`：`train.log`、`node*.log`、`probe-rank*.jsonl`、`nccl-*.log`、`rc`。

被抢占后直接重新提交：已有 `rc` 的 case 会跳过。只想重跑某几个 case 时：
- 删掉那几个 case 的目录；
- 再设 `ONLY="T1-50 det-R1"` 重新提交。

之后：

```bash
python3 $H/analyze.py <WORK>/runs/core > <OUT>/V3/summary.json
```

**期望**（对照 `reference/summary-b200.json`，其中 `core-*` 和 `det_cross_topology` 两节）：

- 每个 case 都是 `rc` 0，`grad_records_nonfinite` 为 0，`n_steps` 等于设定的步数。
- 训练端各 rank 的峰值显存：
  - T0（PP1 × EP2）：B200 冒烟 78 GiB（`reference/pkgtest-b200.json`）。若 H100 上 OOM，照实报告，T1、T2 照常跑；
  - T1：58 / 58 / 21 / 21 GiB；
  - T2：每个 rank 42 GiB。
- `logprob_diff`：第 0 步约 0.09，50 步内保持在 0.08–0.10（lr 1e-6 时权重几乎不变）。
- `T1-50`、`T2-50` 的 `ranks` 分布在 `node-a` 和 `node-b` 上，否则不算跨机。`nccl-*.log` 里应只有 `NET/IB`，没有 `NET/Socket`。记录看到的是哪一种。
- 回放（`replays`）：
  - `det-R0b_vs_det-R0a` 的 `bitwise_equal_frac` 为 1.0（B200：cudnn 和 none 都是 1.0）；
  - `det-R1_vs_det-R0a`：B200 上用本包的布局（两者都是 EP2）**逐位相同**（`reference/pkgtest-b200.json`）。PP 切分不改变数值；
  - `det-R2_vs_det-R0a`（EP4 对 EP2）：`mean_abs` 不超过约 0.004（B200 上 R2 对旧的 PP2 × EP1 单机布局为 0.0035，逐位相同 72%）。若 T0 因 OOM 没有生成 rollout，回放会被跳过，`progress.txt` 里会写明。
- `skip-T1-2`：`rc` 0。

## V4. 漂移和 QAT（2 节点 × 4 H100，独占）

```bash
sbatch -A <ACCOUNT> -p <PARTITION> -N2 --gres=gpu:4 --exclusive $H/drift.sbatch
```

设置：
- 修复分支；**M2c**（见上：数值与 M2 逐位相同，B200 用的是 M2）；lr 1e-5，24 步。`DRIFT_OPT="$M2"` 可以切回 M2，但 94 GB 的卡放不下（第一轮）。
- reward 是回复里小写 ASCII 字母的比例（`V4REWARD=lower`）。它只用来让策略动起来，不代表模型质量。
- 训练端在第一个节点的 4 张卡上：PP1 × EP4。
- rollout 用第二个节点的 1 张卡。

| case | 内容 |
|---|---|
| `fp8-M2c-a`、`fp8-M2c-b` | 现状：FP8 checkpoint，同步时把 BF16 权重量化成 FP8 |
| `qat-M2c-a`、`qat-M2c-b` | 训练端 QAT（`V4_QAT=1`，在探针里实现）：FP32 主参数照常累积，每次优化步之后把模型参数舍入到同一张 FP8 网格，前向、同步、rollout 用的是同一份权重。M2c 下探针把未舍入的 BF16 存到主机内存（每 rank 约 13 GiB），下一步之前放回 |
| `bf16-*`、`rnd-*`（可选，`CASES="bf16-M2c-a rnd-M2c-a"`，需要 V1 的 `--bf16`） | BF16 rollout；以及 BF16 rollout 加上同步时舍入到 FP8 网格的权重 |

和 B200 的两点不同：
- B200 上漂移是在单机 5 卡上跑的：PP2 × EP2，切分 `Et*3|t*1L`，第 0 段峰值 116–119 GiB。和 T0 一样不能把第 0 段切小，所以这里是 PP1 × EP4，rollout 放到另一个节点。
- 优化器从 M2 换成 M2c。两者在 B200 的确定性回放里逐位相同，所以 B200 的 M2 数字仍是参考；rollout 本身不确定，24 步的曲线只能按趋势比。

```bash
python3 $H/analyze.py <WORK>/runs/drift > <OUT>/V4/summary.json
```

**期望**（B200：`reference/summary-b200.json` 的 `drift` 节，M2）：

- 每个 case 都是 `rc` 0，24 步，无非有限梯度。
- `fp8-M2c-*` 的 `logprob_diff` 从第 0 步约 0.09 开始增长，第 4 步约 0.4–0.6，第 23 步 > 1（B200：3.2 和 4.3）。
- `qat-M2c-*` 的 `logprob_diff` 全程保持在 0.08–0.10（B200：第 23 步 0.079 和 0.083）。
- 熵（`entropy`）：qat 24 步内不塌到 0（B200：2.57、2.66）。
- `qat_moved_frac_rank0` 每步都有记录；探针的 `qat` 记录里 `saved_for_compact_master` 为 `true`。
- 训练端各 rank 的峰值（`ranks.*.peak_gib`）：B200 上 M2c 冒烟 49.1 / 47.4 GiB（M2 是 85.4–87.5 GiB）。H100 第一轮 OOM 时另有约 7.4 GiB 不归 PyTorch 管，所以 H100 上应在 57 GiB 上下，余量 30 GiB 以上。OOM 照实报告。
- 若 H100 上 fp8 不漂移，或者 qat 也漂移，这就是结果，照实报告。不要改学习率或步数去追 B200 的数字。

## 交回

结果推到新分支 `handoff/h100-vime-dsv4-results-20261126`，放在 `h100-handoff/vime-dsv4-20261126-results/` 下：

```
SUMMARY.md                 每个任务一行：通过/失败、关键数字、与期望不同的地方、DSA 后端、所有偏离本文的地方
V0/  build 日志（脱敏）、env-freeze-sm90.txt、base-image-freeze.txt、freeze-diff-vs-b200.txt、build-steps.log
V1/  sha256sum -c 的输出
V2/  runs/smoke/ 下所有文件
V3/  summary.json、progress.txt、pins-*.txt、gpus-*.txt、每个 case 的 train.log、node*.log、probe-rank*.jsonl、rc；nccl 日志只要 grep "NET/" 的结果
V4/  同 V3
not-green-attempts/   失败的尝试，原样
```

- `*.pt` 不交回（回放的数字已经在 `summary.json` 里）。
- 日志超过 50 MB 的，用 `gzip` 压缩后再交。
- 推之前用 `grep` 检查节点名、IP、用户名、`/home`、`/data`、作业号。
