# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Block-scaled FP8 DiT linears on the live MiniMax-H3, recorded and replayed (G7 + N3).

The H3 block stack runs on one packed sequence and its batch axis is a pure replication
axis, so the same request as row 0 alone or as row 1 of two must give the same velocity.
This tool replaces the blocks' attention and feed-forward projections with
:class:`~rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear.Fp8DitLinear`, optionally the two
FP32 output heads with the batch-invariant FP32 linear, and runs the shared trajectory
contract over the result:

1. ``reference``  — capture, request alone (``single``), activation scales recorded;
2. ``repeat``     — a second capture in the same process (run-to-run);
3. ``batched_*``  — forced and free-running replay with the request as row 1 of two,
   quantizing under the recorded scales (the N3 property);
4. ``no_record``  — the same replay with the record switched off (the control);
5. ``altered``    — the same replay with one recorded scale multiplied by 2^20, which
   flushes that group to zero (the control that must fail).

What is quantized and what is not is reported module by module: the refiner blocks, the
AdaLN modulation, ``context_embedder`` and the patch projections keep their own precision.

``--bf16-reference`` also captures the unquantized arm, so the FP8 arm's per-step velocity
error against it is reported beside the controls. A difference between the two arms is the
cost of the format, not an error of either one.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from rl_engine.contracts.trajectory import comparison as cmp
from rl_engine.contracts.trajectory import schema
from rl_engine.kernels.ops.cuda.matmul.fp8_dit_linear import Fp8DitLinear, ordered_linear_fp32
from rl_engine.validation.models.h3_cases import (
    AUDIO_TAG,
    H3_BLOCK_LAYOUTS,
    TEXT_TAG,
    VIDEO_TAG,
    h3_fl2va_layout,
)
from rl_engine.validation.models.h3_full_model import PROVIDER_VARIANTS, provider_variant_context
from rl_engine.validation.trajectory import replay as rp
from rl_engine.validation.trajectory.adapters.h3_live import (
    H3LiveAdapter,
    checkpoint_identity,
    h3_sigma_grids,
)
from rl_engine.validation.trajectory.quant_linear import set_store, swap_linears
from rl_engine.validation.trajectory.quant_record import QuantScaleStore

BLOCK_TARGETS = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
)
FP32_HEADS = ("proj_out", "audio_proj_out")
# The text token refiner carries the same linears, called with the text rows alone.
REFINER_PREFIX = "token_refiner.refiner_blocks."


class OrderedFp32Linear(nn.Module):
    """``nn.Linear`` whose FP32 reduction order does not depend on the row count.

    The H3 output heads are FP32 modules and the model reads ``weight.dtype``, so the
    parameters stay where they were; only the GEMM changes.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().clone(), requires_grad=False)
        self.bias = (
            None
            if linear.bias is None
            else nn.Parameter(linear.bias.detach().clone(), requires_grad=False)
        )
        self.in_features, self.out_features = linear.in_features, linear.out_features

    def forward(self, x: Tensor) -> Tensor:
        bias = None if self.bias is None else self.bias.float()
        return ordered_linear_fp32(x.float(), self.weight.float(), bias)


class QuantTrajectoryAdapter:
    """:class:`H3LiveAdapter` with the scale store pointed at the right step and rows."""

    def __init__(self, inner: H3LiveAdapter, store: QuantScaleStore, *, rows: int) -> None:
        self.inner, self.store, self.rows = inner, store, rows
        for name in ("streams", "boundaries", "state_boundary", "rng_kind", "num_steps"):
            setattr(self, name, getattr(inner, name))
        self.declared_dispatch = {**inner.declared_dispatch, "linears": "fp8_dit_linear"}

    def describe_model(self) -> Any:
        return self.inner.describe_model()

    def describe_solver(self) -> Any:
        return self.inner.describe_solver()

    def sigma_grids(self) -> Any:
        return self.inner.sigma_grids()

    def initial_state(self) -> Any:
        return self.inner.initial_state()

    def initial_solver_state(self) -> Any:
        return self.inner.initial_solver_state()

    def draw(self, index: int) -> Any:
        return self.inner.draw(index)

    def dispatch_witness(self) -> Any:
        """The live adapter's witness, plus the linears this wrapper swapped in."""

        return {**self.inner.dispatch_witness(), "linears": "fp8_dit_linear"}

    def step(self, index: int, state: Any, draws: Any, solver_state: Any) -> Any:
        batch = 1 if self.inner.layout == "single" else 2
        sample = 0 if self.inner.layout == "single" else 1
        self.store.at_step(index).set_layout(batch=batch, rows=self.rows, sample=sample)
        return self.inner.step(index, state, draws, solver_state)


def _short(report: dict) -> dict:
    out = {k: report.get(k) for k in ("verdict", "class", "mode", "reasons", "first_divergence")}
    if out["first_divergence"]:
        out["first_divergence"] = {
            k: v
            for k, v in out["first_divergence"].items()
            if k in ("step", "boundary", "stream", "max_abs", "rel_l2", "mismatch_count")
        }
    return out


def _series(report: dict) -> dict:
    """Per-step relative L2 of each boundary, for the quality rows."""

    out: dict = {}
    for boundary in ("velocity", "latent"):
        for stream in ("video", "audio"):
            series = [
                step["boundaries"][boundary][stream].get("rel_l2") for step in report["steps"]
            ]
            values = [v for v in series if v is not None]
            out[f"{boundary}.{stream}"] = {
                "per_step": values,
                "max": max(values) if values else None,
            }
    return out


def sized_inputs(preset: str, device: str) -> dict:
    """The packed FL2VA request at one of the repo's named layouts.

    ``fixture`` is the 12-row case the invariance checks use; the others are
    :data:`H3_BLOCK_LAYOUTS`, the layouts the one-block replay already measures, up to
    ``medium`` (120 text + 160 audio + 5 frames of 18x32 patches = 3160 rows, a 16:9 clip).
    Only the request's size changes: the noise, the seed and the sigma grids are as before.
    """

    from tools.validation.models.h3_full_model import packed_inputs

    if preset == "fixture":
        return packed_inputs(device)
    layout = h3_fl2va_layout(**H3_BLOCK_LAYOUTS[preset], device=device)
    tags = layout["token_tags"]
    counts = {tag: int((tags == tag).sum()) for tag in (VIDEO_TAG, TEXT_TAG, AUDIO_TAG)}
    generator = torch.Generator().manual_seed(420539)
    shapes = {
        "hidden_states": (1, counts[VIDEO_TAG], 96),
        "audio_hidden_states": (1, counts[AUDIO_TAG], 32),
        "encoder_hidden_states": (1, counts[TEXT_TAG], 5120),
    }
    values = {
        name: torch.randn(shape, generator=generator).to(device).requires_grad_()
        for name, shape in shapes.items()
    }
    return dict(
        **values,
        **layout,
        timestep=torch.tensor([0.0, 500.0], device=device),
        video_indices=(tags == VIDEO_TAG).nonzero().flatten(),
        text_indices=(tags == TEXT_TAG).nonzero().flatten(),
        audio_indices=(tags == AUDIO_TAG).nonzero().flatten(),
        return_dict=False,
    )


def _velocity_gap(reference: dict, candidate: dict) -> dict:
    """Per-step relative L2 of a candidate's velocities against the FP32 reference's.

    Both arms were evaluated at the same states (both are forced replays of the BF16 arm),
    so this is a local error, not a path divergence.
    """

    gaps: dict = {}
    for key, ref in reference.items():
        if ".velocity." not in key or key not in candidate:
            continue
        step, _, stream = key.split(".")
        exact, other = ref.double(), candidate[key].double()
        scale = exact.norm()
        rel = float("nan") if scale == 0 else float((other - exact).norm() / scale)
        gaps.setdefault(f"velocity.{stream}", []).append((int(step), rel))
    return {stream: [rel for _, rel in sorted(pairs)] for stream, pairs in sorted(gaps.items())}


def _save(out: Path, name: str, artifact: dict, tensors: dict) -> None:
    (out / f"{name}.json").write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n")
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / f"{name}.safetensors"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=420539)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--video-shift", type=float, default=12.0)
    parser.add_argument("--audio-shift", type=float, default=3.0)
    parser.add_argument(
        "--layers", type=int, default=0, help="quantize the first N blocks (0: all)"
    )
    # The two switches below are on by default, because together with the FP8 blocks they
    # are the recipe that replays bitwise at a realistic layout. Turning either off is how
    # the measurements that show why it is needed were taken, so both keep an opt-out.
    parser.add_argument(
        "--ordered-fp32-heads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run the FP32 output heads through the ordered GEMM; cuBLAS changes kernel with "
        "the row count there, which is the one thing that diverges at the 12-row fixture",
    )
    parser.add_argument(
        "--quantize-refiner",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="swap the text token refiner's linears as well: it runs on the text rows alone, "
        "a row count where cuBLAS is not row-subset invariant",
    )
    parser.add_argument(
        "--layout-preset",
        choices=("fixture", *H3_BLOCK_LAYOUTS),
        default="fixture",
        help="the request's size: the 12-row fixture, or one of the repo's FL2VA layouts",
    )
    parser.add_argument(
        "--execution",
        choices=("provider", "candidate"),
        default="provider",
        help="the provider's own kernels, or the repo's candidate (strict) ops under them",
    )
    parser.add_argument("--bf16-reference", action="store_true")
    parser.add_argument(
        "--fp32-only",
        action="store_true",
        help="run only the FP32 reference arm, in its own process: it needs the memory "
        "the BF16 and FP8 arms hold, and reads their saved artifacts from --output",
    )
    parser.add_argument(
        "--layout-rows", type=int, default=0, help="packed rows per sample (0: read)"
    )
    parser.add_argument(
        "--provider-variant",
        choices=PROVIDER_VARIANTS,
        default="default",
        help="force one SDPA backend or the cuBLASLt BLAS library for the whole run",
    )
    args = parser.parse_args()
    with provider_variant_context(args.provider_variant):

        from diffusers import MiniMaxH3Transformer3DModel

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        args.output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        dtype = torch.float32 if args.fp32_only else torch.bfloat16
        model = (
            MiniMaxH3Transformer3DModel.from_pretrained(
                str(args.checkpoint / "transformer"),
                torch_dtype=dtype,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            .to("cuda")
            .eval()
        )
        base = {
            k: (v.detach() if torch.is_tensor(v) else v)
            for k, v in sized_inputs(args.layout_preset, "cuda").items()
        }
        gen = torch.Generator().manual_seed(args.seed)
        noise = {
            "video": torch.randn(base["hidden_states"].shape, generator=gen).cuda(),
            "audio": torch.randn(base["audio_hidden_states"].shape, generator=gen).cuda(),
        }
        identity = {**checkpoint_identity(args.checkpoint), "seed": args.seed}
        grids = h3_sigma_grids(args.steps, {"video": args.video_shift, "audio": args.audio_shift})
        rows = args.layout_rows or int(base["token_tags"].shape[-1])
        capability = torch.cuda.get_device_capability(0)
        result: dict = {
            "device": {"name": torch.cuda.get_device_name(0), "capability": list(capability)},
            "torch": torch.__version__,
            "steps": args.steps,
            "layout_preset": args.layout_preset,
            "packed_rows_per_sample": rows,
            "load_seconds": time.perf_counter() - started,
            "not_run": [],
        }

        def live(execution: str, **kw: Any) -> H3LiveAdapter:
            return H3LiveAdapter(
                model,
                base,
                noise,
                model_identity=identity,
                sigma_grids=grids,
                execution=execution,
                **kw,
            )

        # --- the FP32 reference, in its own process ------------------------------------
        if args.fp32_only:
            result["arm"] = "fp32-reference"
            profile32 = rp.build_profile(
                f"h3_{args.execution}_fp32",
                strict=True,
                dispatch=live(args.execution).declared_dispatch,
                extra={"dtype": "float32"},
            )
            t0 = time.perf_counter()
            single = rp.capture(
                live(args.execution), profile32, num_steps=args.steps, label="fp32-single"
            )
            result["capture_seconds"] = time.perf_counter() - t0
            _save(args.output, "fp32-reference", *single)
            # The quality rows need one shared state per step, so the reference is also replayed
            # forced on the BF16 arm's states, exactly as the FP8 arm was. The comparison verdict
            # is "fail" by construction: the arms declare different dtypes.
            bf16_artifact = json.loads((args.output / "bf16-reference.json").read_text())
            bf16_tensors = load_file(str(args.output / "bf16-reference.safetensors"))
            forced32, artifact32, tensors32 = rp.replay(
                live(args.execution),
                bf16_artifact,
                bf16_tensors,
                mode="forced",
                profile=profile32,
                label="fp32-forced-on-bf16",
            )
            _save(args.output, "fp32-forced-on-bf16", artifact32, tensors32)
            result["fp32_forced_on_bf16"] = {
                "expected": "input mismatch: the arms differ by construction (dtype)",
                **_short(forced32),
            }
            result["versus_fp32"] = {
                name: _velocity_gap(tensors32, load_file(str(args.output / f"{name}.safetensors")))
                for name in ("bf16-reference", "fp8-forced-on-bf16")
                if (args.output / f"{name}.safetensors").exists()
            }
            print(json.dumps(result, default=str), flush=True)
            return

        # --- the unquantized arm, for the quality rows ---------------------------------
        bf16_ref = None
        if args.bf16_reference:
            plain = live(args.execution)
            profile = rp.build_profile(
                "h3_provider_bf16",
                strict=True,
                dispatch=plain.declared_dispatch,
                extra={"dtype": "bfloat16"},
            )
            t0 = time.perf_counter()
            bf16_ref = rp.capture(plain, profile, num_steps=args.steps, label="bf16-single")
            result["bf16_arm"] = {"capture_seconds": time.perf_counter() - t0}
            _save(args.output, "bf16-reference", *bf16_ref)
            batched, _, _ = rp.replay(
                live(args.execution, layout="batched"),
                *bf16_ref,
                mode="forced",
                profile=profile,
                label="bf16-batched-forced",
            )
            result["bf16_arm"]["batched_forced"] = _short(batched)
            print("bf16", json.dumps(result["bf16_arm"], default=str)[:800], flush=True)

        # --- quantize -------------------------------------------------------------------
        store = QuantScaleStore(mode="record")

        def select(name: str, module: nn.Linear) -> bool:
            if args.quantize_refiner and name.startswith(REFINER_PREFIX):
                return name[len(REFINER_PREFIX) :].split(".", 1)[1] in BLOCK_TARGETS
            if not name.startswith("transformer_blocks."):
                return False
            parts = name.split(".", 2)
            if args.layers and int(parts[1]) >= args.layers:
                return False
            return parts[2] in BLOCK_TARGETS

        swap = swap_linears(
            model, select, build=Fp8DitLinear.from_dense, store=store, mask_saturation=False
        )
        heads = []
        if args.ordered_fp32_heads:
            for name in FP32_HEADS:
                setattr(model, name, OrderedFp32Linear(getattr(model, name)))
                heads.append(name)
        result["swap"] = {
            "replaced_count": len(swap.replaced),
            "skipped_count": len(swap.skipped),
            "replaced_examples": swap.replaced[:6],
            "skipped_examples": {k: v for k, v in swap.skipped.items() if "not selected" not in v},
            "ordered_fp32_heads": heads,
        }
        print("swap", json.dumps(result["swap"], default=str)[:1200], flush=True)

        quant_profile = rp.build_profile(
            f"h3_{args.execution}_fp8_blocks",
            strict=True,
            dispatch={**live(args.execution).declared_dispatch, "linears": "fp8_dit_linear"},
            extra={"dtype": "bfloat16", "quantization": "e4m3/ue8m0 block-scaled"},
        )

        def quant_adapter(st: QuantScaleStore, **kw: Any) -> QuantTrajectoryAdapter:
            """Point the swapped linears at ``st`` and wrap a live adapter around them."""

            set_store(model, st)
            return QuantTrajectoryAdapter(live(args.execution, **kw), st, rows=rows)

        t0 = time.perf_counter()
        ref, ref_t = rp.capture(
            quant_adapter(store), quant_profile, num_steps=args.steps, label="fp8-single"
        )
        result["capture_seconds"] = time.perf_counter() - t0
        metadata = store.save(args.output / "fp8-scales.safetensors")
        sealed = schema.seal_dict({**ref, "metadata": {**ref["metadata"], "quant": metadata}})
        schema.verify(sealed)
        _save(args.output, "fp8-reference", sealed, ref_t)
        result["record"] = {
            "modules": len(metadata["modules"]),
            "scale_bytes": metadata["bytes"],
            "sidecar_MiB": (args.output / "fp8-scales.safetensors").stat().st_size / 2**20,
            "artifact_sha256": sealed["artifact_sha256"],
        }
        print("record", json.dumps(result["record"]), flush=True)

        # --- repeat, in the same process --------------------------------------------------
        rep, rep_t = rp.capture(
            quant_adapter(QuantScaleStore(mode="off")),
            quant_profile,
            num_steps=args.steps,
            label="fp8-repeat",
        )
        result["repeat"] = _short(
            cmp.compare(
                sealed, rep, reference_tensors=ref_t, candidate_tensors=rep_t, mode="repeat"
            )
        )
        print("repeat", json.dumps(result["repeat"], default=str)[:600], flush=True)

        def replay_arm(label: str, st: QuantScaleStore, mode: str, **kw: Any) -> dict:
            report, _, _ = rp.replay(
                quant_adapter(st, layout="batched", **kw),
                sealed,
                ref_t,
                mode=mode,
                profile=quant_profile,
                label=label,
            )
            (args.output / f"{label}.report.json").write_text(json.dumps(report, indent=1) + "\n")
            out = _short(report)
            out["replays"], out["misses"] = st.replays, st.misses[:3]
            print(label, json.dumps(out, default=str)[:700], flush=True)
            return out

        def loaded() -> QuantScaleStore:
            return QuantScaleStore.load(args.output / "fp8-scales.safetensors", metadata)

        arms: dict = {}
        for mode in rp.MODES:
            arms[f"batched_{mode}"] = replay_arm(f"fp8-batched-{mode}", loaded(), mode)
        arms["no_record"] = replay_arm(
            "fp8-batched-no-record", QuantScaleStore(mode="off"), "forced"
        )
        altered = loaded()
        key = sorted(altered.scales)[0]
        altered.scales[key] = altered.scales[key] * 2.0**20
        arms["altered_scale"] = replay_arm("fp8-batched-altered", altered, "forced")
        arms["altered_scale"]["altered_key"] = key
        result["arms"] = arms

        if bf16_ref is not None:
            # The FP8 arm on the BF16 arm's own states: both velocities are then evaluated at the
            # same x_t, which is what the log-prob / KL comparison needs
            # (tools/validation/models/h3_fp8_logprob.py). The record belongs to the FP8 arm's own
            # states, so this arm quantizes freshly; the comparison verdict is "fail" by
            # construction, because the two arms declare different model identities.
            local, local_artifact, local_tensors = rp.replay(
                quant_adapter(QuantScaleStore(mode="off")),
                *bf16_ref,
                mode="forced",
                profile=quant_profile,
                label="fp8-forced-on-bf16",
            )
            _save(args.output, "fp8-forced-on-bf16", local_artifact, local_tensors)
            result["fp8_forced_on_bf16"] = {
                "expected": "input mismatch: the arms differ by construction (quantization)",
                **_short(local),
            }
            print(
                "fp8-forced-on-bf16",
                json.dumps(result["fp8_forced_on_bf16"], default=str)[:400],
                flush=True,
            )

            quality = cmp.compare(
                bf16_ref[0],
                sealed,
                reference_tensors=bf16_ref[1],
                candidate_tensors=ref_t,
                mode="cross_arm",
            )
            result["fp8_vs_bf16"] = {**_short(quality), **_series(quality)}
            (args.output / "fp8-vs-bf16.report.json").write_text(
                json.dumps(quality, indent=1) + "\n"
            )

        (args.output / "report.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
        print(json.dumps(result, default=str)[:4000])


if __name__ == "__main__":
    main()
