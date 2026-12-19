# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""MiniMax-H3 as a versioned stochastic policy (``FlowPolicy``) on the full transformer.

``execution`` is ``provider`` (the provider's kernels) or ``candidate`` (the RL-Kernel block
graph). All samples of a batch share one packed layout and have their own text states.

cuBLASLt picks another kernel when the batch size changes, so the provider's GEMMs can make a
sample's velocity depend on its batch. :func:`layout_dependence` finds the modules it happens in;
three options pin them:

* ``head="pinned"``: ``proj_out`` and ``audio_proj_out`` run ``h3-projection-gemm-v1``, whose
  tile and reduction order are fixed. This is the kernel of the ``audio_output_projection_fp32``
  row, used for the video head too because the video row itself is qualified on SM90 only;
* ``text="pinned"``: ``context_embedder`` runs the ``text_context_projection`` row and
  ``token_refiner`` the RL-Kernel refiner graph;
* ``per_sample=(...)``: the named top-level modules run the batch one sample at a time. The kernel
  is then the one a batch of one gets, whatever the batch. It costs the batching.

A LoRA (six targets per transformer block; the token refiner holds none) runs
``h3-parallel-lora-v2`` at ``tp=1``. The provider arm patches the six linears as ``h3_lora``
does for the refiner, base GEMM included, so with a LoRA those six products no longer run
cuBLASLt. The candidate arm runs the ``h3-parallel-v2`` block, which takes one packed sequence:
a batch goes through the blocks sample by sample, and through every other module together.

``perturb`` and ``fallback_step`` inject faults for negative controls.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from types import MethodType
from typing import Any

import torch

from rl_engine.validation.trajectory.versioned import PolicySnapshot, snapshot_sha256

EXECUTIONS = ("provider", "candidate")
HEADS = TEXTS = ("pinned", "provider")
MODULES = (
    "proj_in",
    "audio_proj_in",
    "context_embedder",
    "token_refiner",
    "transformer_blocks",
    "norm_out",
    "proj_out",
    "audio_proj_out",
)
TEXT_CONTRACT = "text_context_projection+token_refiner_block"
NATIVE_LINEAR = "torch.nn.functional.linear"
LORA_CONTRACT = "h3-parallel-lora-v2"


def lora_name(block: int, target: str, part: str) -> str:
    return f"{block}/{target}/{part}"


def make_lora(num_blocks: int, *, rank: int, seed: int) -> dict[str, torch.Tensor]:
    """The peft initialisation (``A`` gaussian, ``B`` zero) of every block, BF16 on CPU."""

    from rl_engine.validation.models import h3_lora

    return {
        lora_name(i, target, part): t
        for i in range(num_blocks)
        for target, parts in h3_lora.make_block_lora(i, rank=rank, seed=seed, b_zero=True).items()
        for part, t in parts.items()
    }


def _head_ops() -> dict[str, Any]:
    from rl_engine.backends.cuda.model_specific.minimax_h3 import projection as proj
    from rl_engine.reference.minimax_h3.projection import ProjectionSpec

    class VideoHead(proj._CudaProjection):
        spec = ProjectionSpec("video_output_projection_fp32", 5376, 96, torch.float32, True, 96)

    return {"proj_out": VideoHead(), "audio_proj_out": proj.H3AudioOutputProjectionCudaOp()}


class H3FlowPolicy:
    """Full H3 transformer + LoRA behind the ``VersionedPolicy`` protocol (module docstring)."""

    streams = ("video", "audio")

    def __init__(
        self,
        model: Any,
        layout: Mapping[str, torch.Tensor],
        *,
        base_identity: Mapping[str, Any],
        sigma_grids: Mapping[str, list[float]],
        execution: str = "provider",
        head: str = "pinned",
        text: str = "pinned",
        per_sample: Sequence[str] = (),
        perturb: tuple[int, float] | None = None,
        fallback_step: int | None = None,
    ) -> None:
        if execution not in EXECUTIONS or head not in HEADS or text not in TEXTS:
            raise ValueError(f"execution is one of {EXECUTIONS}, head and text one of {HEADS}")
        if not set(per_sample) <= set(MODULES):
            raise ValueError(f"per_sample takes modules of {MODULES}")
        self.text, self.per_sample = text, tuple(sorted(per_sample))
        self.model, self.execution, self.head = model, execution, head
        self.perturb, self.fallback_step = perturb, fallback_step
        self.device = next(model.parameters()).device
        self._base = dict(base_identity)
        self._grids = {s: list(sigma_grids[s]) for s in self.streams}
        tags = layout["token_tags"]
        indices = layout["timestep_indices"].clone()
        indices[tags == 2] = 2  # rows of the timestep table: 0 text, 1 video, 2 audio
        self._layout = {
            "position_ids": layout["position_ids"],
            "token_tags": tags,
            "timestep_indices": indices,
            "video_indices": (tags == 0).nonzero().flatten(),
            "text_indices": (tags == 1).nonzero().flatten(),
            "audio_indices": (tags == 2).nonzero().flatten(),
            "return_dict": False,
        }
        self.rows = {s: int(self._layout[f"{s}_indices"].numel()) for s in ("video", "audio")}
        self.text_rows = int(self._layout["text_indices"].numel())
        self._head_ops = _head_ops()
        self._ops: Any = None
        self._backends: dict[str, str] = {}
        if execution == "candidate" or text == "pinned":
            from rl_engine.validation.models import h3_full_model as fm

            self._ops = fm.h3_block.CandidateOps(device=self.device)
        if execution == "candidate":
            self._backends = {
                f"backend.{k}": str(v)
                for k, v in sorted(fm.require_candidate_cuda(self._ops).items())
            }
        self.lora: dict[str, torch.Tensor] = {}
        self.scale, self.version = 0.0, 0
        self._ran: dict[str, str] = {}

    # --- identity and weights -------------------------------------------------------------

    def base_model(self) -> dict[str, Any]:
        return dict(self._base)

    def describe_model(self) -> Mapping[str, Any]:
        return {**self._base, "policy": {"weights_sha256": self.policy_witness()[1]}}

    def policy_witness(self) -> tuple[int, str]:
        return self.version, snapshot_sha256(self.lora, self.scale)

    def install(self, snapshot: PolicySnapshot) -> None:
        self.lora = {
            k: v.detach().to(self.device, copy=True).requires_grad_()
            for k, v in snapshot.tensors.items()
        }
        self.scale, self.version = snapshot.scale, snapshot.version

    # --- inputs ---------------------------------------------------------------------------

    def sigma_grids(self) -> Mapping[str, list[float]]:
        return {s: list(g) for s, g in self._grids.items()}

    def latent_shape(self, stream: str) -> tuple[int, ...]:
        return (self.rows[stream], {"video": 96, "audio": 32}[stream])

    def text_states(self, sample_id: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(910_000 + sample_id)
        return torch.randn(1, self.text_rows, 5120, generator=g).to(self.device)

    # --- dispatch -------------------------------------------------------------------------

    def _head_kernel(self) -> str:
        from rl_engine.backends.shared.triton.gemm import h3_projection

        return h3_projection.CONTRACT if self.head == "pinned" else NATIVE_LINEAR

    def declared_dispatch(self) -> Mapping[str, str]:
        return {
            "execution": self.execution,
            "head.proj_out": self._head_kernel(),
            "head.audio_proj_out": self._head_kernel(),
            "text": TEXT_CONTRACT if self.text == "pinned" else "provider",
            "per_sample": ",".join(self.per_sample) or "none",
            "lora": LORA_CONTRACT if self.lora else "none",
            "precision.input": str(torch.bfloat16),
            "precision.velocity": str(torch.float32),
            **self._backends,
        }

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self._ran)

    # --- forward --------------------------------------------------------------------------

    @contextmanager
    def _heads(self, index: int) -> Iterator[None]:
        """Bind the heads and record the kernel each one runs."""

        saved = []
        for name, op in self._head_ops.items():
            module = getattr(self.model, name)
            native = module.forward
            pinned = self.head == "pinned" and index != self.fallback_step

            def forward(x, name=name, op=op, module=module, native=native, pinned=pinned):
                self._ran[f"head.{name}"] = op.contract if pinned else NATIVE_LINEAR
                if not pinned:
                    return native(x)
                out = op.forward(x.reshape(-1, x.shape[-1]), module.weight, module.bias)
                return out.view(*x.shape[:-1], out.shape[-1])

            saved.append((module, module.__dict__.get("forward")))
            module.forward = forward
        try:
            yield
        finally:
            for module, original in saved:
                if original is None:
                    del module.forward
                else:
                    module.forward = original

    @contextmanager
    def _text(self) -> Iterator[None]:
        """Bind the text path to its RL-Kernel rows."""

        from rl_engine.backends.cuda.model_specific.minimax_h3 import projection as proj
        from rl_engine.validation.models import h3_refiner

        context, refiner = self.model.context_embedder, self.model.token_refiner
        op = proj.H3TextContextProjectionCudaOp()
        params = {
            f"token_refiner.{name}": p for name, p in self.model.token_refiner.named_parameters()
        }
        ran: list[str] = []

        def embed(x):
            ran.append("text_context_projection")
            out = op.forward(x.reshape(-1, x.shape[-1]), context.weight, context.bias)
            return out.view(*x.shape[:-1], out.shape[-1])

        def refine(hidden):
            ran.append("token_refiner_block")
            self._ran["text"] = "+".join(ran)
            return h3_refiner.run_refiner(
                "candidate", params, hidden, self._ops, num_blocks=len(refiner.refiner_blocks)
            )

        context.forward, refiner.forward = embed, refine
        try:
            yield
        finally:
            del context.forward, refiner.forward

    @contextmanager
    def _one_by_one(self, batch: int) -> Iterator[None]:
        """Run the ``per_sample`` modules one sample at a time."""

        modules = []
        for name in self.per_sample:
            found = getattr(self.model, name)
            modules += list(found) if name == "transformer_blocks" else [found]
        saved = [(m, m.__dict__.get("forward")) for m in modules]
        try:
            for module in modules:

                def forward(*args, _whole=module.forward):
                    self._ran["per_sample"] = ",".join(self.per_sample)
                    parts = [_whole(*_take(args, batch, [row])) for row in range(batch)]
                    return torch.cat(parts)

                module.forward = forward
            yield
        finally:
            for module, original in saved:
                if original is None:
                    del module.forward
                else:
                    module.forward = original

    def _block_lora(self, block: int) -> dict[str, dict[str, torch.Tensor]]:
        from rl_engine.validation.models import h3_lora

        return {
            t: {p: self.lora[lora_name(block, t, p)] for p in ("A", "B")} for t in h3_lora.SHAPES
        }

    @contextmanager
    def _provider_lora(self) -> Iterator[None]:
        """The six linears of every provider block on ``h3-parallel-lora-v2`` at ``tp=1``."""

        from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl

        patched = []
        scale = self.scale

        def bind(linear: Any, target: str, a: torch.Tensor, b: torch.Tensor) -> None:
            column = pl.TARGETS[target] == "col"
            kernel = "fixed" if target == "ff.net.0.proj" else "projection"

            def forward(module, x):
                self._ran["lora"] = LORA_CONTRACT
                flat = x.reshape(-1, x.shape[-1])
                if column:
                    y = pl.column_parallel_lora_linear(
                        flat, [module.weight], [(a, [b])], scale, kernel=kernel
                    )[0]
                else:
                    y = pl.row_parallel_lora_linear(flat, module.weight, a, b, scale)
                return y.reshape(*x.shape[:-1], y.shape[-1])

            linear.forward = MethodType(forward, linear)
            patched.append(linear)

        try:
            for i, block in enumerate(self.model.transformer_blocks):
                for target, parts in self._block_lora(i).items():
                    bind(block.get_submodule(target), target, parts["A"], parts["B"])
            yield
        finally:
            for linear in patched:
                del linear.forward

    @contextmanager
    def _candidate_lora(self, trace: Any) -> Iterator[None]:
        """The ``h3-parallel-v2`` blocks on one GPU, a batch sample by sample."""

        from rl_engine.validation.models import h3_lora
        from rl_engine.validation.models import h3_parallel_model as pm
        from rl_engine.validation.models import h3_tp

        blocks = list(self.model.transformer_blocks)
        try:
            for i, block in enumerate(blocks):
                tensors = h3_lora.shard_block_lora(self._block_lora(i), 1, 0)
                lora = {"tp": 1, "tp_rank": 0, "scale": self.scale, "tensors": tensors}
                setattr(block, pm.LORA_ATTR, lora)
            with pm.parallel_model_execution(
                self.model,
                h3_tp.Grid(1, 1, 0, 0),
                sp=False,
                trace=trace,
                ops=self._ops,
                strict_boundaries=False,
            ) as state:
                state.trainable = lambda _block, name: name.startswith("lora.")
                for block in blocks:  # the execution context restores the original forwards
                    single = block.forward

                    def forward(hidden, *args, _single=single, **kwargs):
                        self._ran["lora"] = LORA_CONTRACT
                        return torch.cat([_single(h, *args, **kwargs) for h in hidden.split(1)])

                    block.forward = forward
                yield
        finally:
            for block in blocks:
                block.__dict__.pop(pm.LORA_ATTR, None)

    def velocity(
        self, index: int, states: Mapping[str, Any], sample_ids: Sequence[int]
    ) -> Mapping[str, Any]:
        from rl_engine.validation.models import h3_full_model as fm

        dtype = torch.bfloat16
        hidden = {s: states[s].to(self.device).to(dtype) for s in self.streams}
        sigma = {s: self._grids[s][index] for s in self.streams}
        inputs = {
            **self._layout,
            "hidden_states": hidden["video"],
            "audio_hidden_states": hidden["audio"],
            "encoder_hidden_states": torch.cat([self.text_states(i) for i in sample_ids]),
            "timestep": torch.tensor(
                [0.0, 1.0 - sigma["video"], 1.0 - sigma["audio"]], device=self.device
            ),
        }
        trace = fm.FullModelTrace()
        self._ran = {"execution": self.execution, "lora": "none"}
        self._ran.update({"text": "provider", "per_sample": "none"})
        self._ran["precision.input"] = str(hidden["video"].dtype)
        candidate = self.execution == "candidate"
        with ExitStack() as stack:
            if candidate and self.lora:
                stack.enter_context(self._candidate_lora(trace))
            else:
                stack.enter_context(
                    fm.full_model_execution(
                        self.model, candidate=candidate, trace=trace, ops=self._ops
                    )
                )
                if self.lora:
                    stack.enter_context(self._provider_lora())
            stack.enter_context(self._heads(index))
            if self.text == "pinned":
                stack.enter_context(self._text())
            if self.per_sample:
                stack.enter_context(self._one_by_one(len(sample_ids)))
            video, audio = self.model(**inputs)
        self._ran["precision.velocity"] = str(video.dtype)
        if audio.dtype != video.dtype:
            self._ran["precision.velocity"] += f"/{audio.dtype}"
        self._ran.update({f"backend.{k}": str(v) for k, v in sorted(trace.actual_backends.items())})
        out = {"video": video.float(), "audio": audio.float()}
        if self.perturb is not None and self.perturb[0] == index:
            v, size = out["video"].clone(), self.perturb[1]
            first = v[:, 0, 0]
            v[:, 0, 0] = (
                first * (1.0 + size)
                if size
                else torch.nextafter(first, torch.full_like(first, 1e9))
            )
            out["video"] = v
        return out


# --- which modules depend on the batch --------------------------------------------------------


def _take(values: Sequence[Any], batch: int, rows: list[int]) -> list[Any]:
    """The rows of every batched ``(B, S, C)`` argument; other arguments are shared."""

    return [
        v[rows] if torch.is_tensor(v) and v.dim() == 3 and v.shape[0] == batch else v
        for v in values
    ]


def layout_dependence(
    policy: H3FlowPolicy, index: int, states: Mapping[str, Any], sample_ids: Sequence[int]
) -> dict[str, Any]:
    """Every module whose output for a sample depends on the batch, given the *same* input.

    During one batched forward each module is called again on the inputs of each sample alone and
    of the last two samples swapped. An error cannot propagate from one module to the next, so
    the result is the full list of layout-dependent modules and not only the first. Modules are
    grouped with block indices replaced by ``*``.
    """

    batch = len(sample_ids)
    groups = [[row] for row in range(batch)] + ([[batch - 1, batch - 2]] if batch > 2 else [])
    found: dict[str, dict[str, Any]] = {}
    names = {id(m): name for name, m in policy.model.named_modules() if name}
    busy = False

    def hook(module, args, kwargs, output):
        nonlocal busy
        if busy or not torch.is_tensor(output) or output.dim() != 3 or output.shape[0] != batch:
            return
        key = ".".join("*" if p.isdigit() else p for p in names[id(module)].split("."))
        entry = found.setdefault(key, {"calls": 0, "calls_differing": 0, "max_rel_l2": 0.0})
        busy = True
        try:
            differs = False
            for rows in groups:
                part = dict(zip(kwargs, _take(list(kwargs.values()), batch, rows)))
                again = module(*_take(args, batch, rows), **part)
                want = output[rows]
                if not torch.equal(again, want):
                    differs = True
                    a, b = again.double(), want.double()
                    rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
                    entry["max_rel_l2"] = max(entry["max_rel_l2"], rel)
            entry["calls"] += 1
            entry["calls_differing"] += differs
        finally:
            busy = False

    handles = [
        m.register_forward_hook(hook, with_kwargs=True)
        for name, m in policy.model.named_modules()
        if name
    ]
    try:
        with torch.no_grad():
            policy.velocity(index, states, sample_ids)
    finally:
        for handle in handles:
            handle.remove()
    differing = {k: v for k, v in found.items() if v["calls_differing"]}
    return {"batch": batch, "modules_checked": sorted(found), "layout_dependent": differing}


__all__ = [
    "EXECUTIONS",
    "HEADS",
    "LORA_CONTRACT",
    "MODULES",
    "TEXTS",
    "H3FlowPolicy",
    "layout_dependence",
    "lora_name",
    "make_lora",
]
