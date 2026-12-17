# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Live Vidu S3 Avatar-Mini adapter for the shared trajectory contract (RFC #1015 stack).

Runs the block-causal streaming sampler of :mod:`rl_engine.models.vidu_s3.streaming` behind
the ``DenoisingAdapter`` protocol. A contract step is one Euler evaluation of one body chunk:
chunk ``c`` (``1 .. num_chunks - 1``) contributes ``len(timesteps) - 1`` steps, from
``t = 1`` down. The head chunk (clean, ``t = 0``) is set up before step 0.

* **Timesteps**: in the solver description (every chunk restarts at ``t = 1``, so the contract's
  single non-increasing sigma grid does not apply: ``sigma_grids()`` is ``None``).
* **State** (``latent.video``): the chunk latent after the Euler update (FP32 ``[tokens, C]``).
  The first step of a chunk starts from that chunk's noise draw (``draws["video"]``, from the
  sealed CPU generator in chunk order), not from the previous state.
* **Velocity** (``velocity.video``): the model output, BF16 as the sampler uses it.
* **Solver state**: the block-causal cache history, as the committed latent and commit step
  of every chunk committed so far (``committed.<c>``, ``commit_step.<c>``; chunk 0 = head).
  A step whose history differs from the one the adapter's cache was built from rebuilds the
  cache from that history (``recompute_prefix_chunk``, as the training replay does), so a
  forced replay really runs on the reference history.

``mode="rollout"`` is the no-grad generation path; ``mode="replay"`` is the training path of
:func:`~rl_engine.models.vidu_s3.streaming.replay`: grad enabled on the gradient-probe weights
(``train_fixture``), detached commits, the replay kernels (``Self-Replay`` attention). Outputs
are detached either way. Only Avatar-Mini is supported (Pro and Editing use other forwards).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

MODES = ("rollout", "replay")
BF = torch.bfloat16


class ViduS3MiniLiveAdapter:
    """``DenoisingAdapter`` over the Avatar-Mini streaming sampler (see module docstring)."""

    streams = ("video",)
    boundaries = ("velocity", "latent")
    state_boundary = "latent"
    rng_kind = "materialized"

    def __init__(
        self,
        fixture: Any,
        inputs: Any,
        kernels: Any,
        *,
        model_identity: Mapping[str, Any],
        mode: str = "rollout",
        train_fixture: Any = None,
        timesteps: tuple[float, ...] | None = None,
        perturb_step: int | None = None,
        dispatch: Mapping[str, str] | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if fixture.is_pro or not fixture.cfg.is_avatar:
            raise ValueError("the live Vidu S3 adapter supports Avatar-Mini only")
        self.fx = train_fixture if (mode == "replay" and train_fixture is not None) else fixture
        self.inputs, self.kernels, self.mode = inputs, kernels, mode
        self.perturb_step = perturb_step
        self._identity = dict(model_identity)
        self._timesteps = tuple(
            timesteps if timesteps is not None else fixture.cfg.numerics.timesteps
        )
        self.evals = len(self._timesteps) - 1
        self.num_steps = (inputs.num_chunks - 1) * self.evals
        self.declared_dispatch = dict(dispatch or {"kernels": "golden"})
        self.rebuilds = 0  # cache rebuilds from a history the adapter did not build itself
        self._generator = torch.Generator(device="cpu").manual_seed(inputs.seed)
        self._session: Any = None
        self._history: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._prepared = -1
        self._head: tuple[torch.Tensor, torch.Tensor] | None = None

    # --- index helpers ----------------------------------------------------------------

    def chunk_step(self, index: int) -> tuple[int, int]:
        """(chunk, timestep index) of contract step ``index``."""
        chunk, k = divmod(index, self.evals)
        return chunk + 1, self.evals - k

    # --- identity / inputs ------------------------------------------------------------

    def describe_model(self) -> Mapping[str, Any]:
        return dict(self._identity)

    def describe_solver(self) -> Mapping[str, Any]:
        return {
            "family": "vidu_s3_block_causal_euler",
            "variant": "avatar-mini",
            "chunks": self.inputs.num_chunks,
            "grid": list(self.inputs.grid),
            "evaluations_per_chunk": self.evals,
            "timesteps": [float(t).hex() for t in self._timesteps],
        }

    def sigma_grids(self) -> None:
        """None: every chunk restarts at t = 1, so there is no single non-increasing grid; the
        timesteps are part of :meth:`describe_solver` and compared with it."""
        return None

    def initial_state(self) -> Mapping[str, Any]:
        h, w = self.inputs.grid
        frames = self.fx.cfg.numerics.chunk_frames
        return {"video": torch.zeros(frames * h * w, self.fx.cfg.video_channels)}

    def initial_solver_state(self) -> Mapping[str, Any]:
        latent, step = self._head_commit()
        return {"committed.0": latent, "commit_step.0": step}

    def draw(self, index: int) -> Mapping[str, Any]:
        chunk, step = self.chunk_step(index)
        if step != self.evals:
            return {}
        from rl_engine.reference.vidu_s3 import ops

        h, w = self.inputs.grid
        noise = ops.chunk_noise(
            self._generator,
            self.fx.cfg.numerics.chunk_frames * h * w,
            self.fx.cfg.video_channels,
            bf16_round=self.fx.cfg.numerics.noise_bf16_round,
        )
        return {"video": noise}

    def dispatch_witness(self) -> Mapping[str, str]:
        return dict(self.declared_dispatch)

    # --- session ----------------------------------------------------------------------

    def _new_session(self) -> Any:
        from rl_engine.models.vidu_s3 import streaming as S
        from rl_engine.validation.models.vidu_s3_trajectory import Ledger

        return S._Session(
            self.fx,
            self.inputs,
            self.kernels,
            Ledger("contract"),
            record_layers=False,
            detach_commits=self.mode == "replay",
        )

    def _head_commit(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._head is None:
            with torch.no_grad():
                s = self._new_session()
                latent, trace = s.run_head()
            self._head = (trace.committed_latent.cpu(), torch.tensor(trace.commit_step))
        return self._head

    def _ensure_history(self, solver_state: Mapping[str, Any], chunk: int) -> None:
        """Make the cache hold exactly the committed history of chunks ``0 .. chunk - 1``."""
        want = [
            (solver_state[f"committed.{c}"], solver_state[f"commit_step.{c}"]) for c in range(chunk)
        ]
        have = self._history
        same = len(have) == len(want) and all(
            torch.equal(a.cpu(), b.cpu()) and int(sa) == int(sb)
            for (a, sa), (b, sb) in zip(have, want)
        )
        if same and self._session is not None:
            return
        from rl_engine.models.vidu_s3.streaming import ChunkTrace

        if self._session is not None:
            self.rebuilds += 1
        self._session = self._new_session()
        with torch.no_grad():
            for c, (latent, step) in enumerate(want):
                self._session.recompute_prefix_chunk(
                    ChunkTrace(c, int(step), latent.to(self.fx.device))
                )
        self._history = [(a.cpu().clone(), torch.as_tensor(int(s))) for a, s in want]
        self._prepared = -1

    # --- step -------------------------------------------------------------------------

    def step(
        self,
        index: int,
        state: Mapping[str, Any],
        draws: Mapping[str, Any],
        solver_state: Mapping[str, Any],
    ) -> tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Any]]:
        from rl_engine.reference.vidu_s3 import ops

        chunk, step = self.chunk_step(index)
        self._ensure_history(solver_state, chunk)
        s = self._session
        dev = self.fx.device
        video = (draws["video"] if step == self.evals else state["video"]).to(dev)
        ctx = torch.enable_grad() if self.mode == "replay" else torch.no_grad()
        with ctx:
            if self._prepared != chunk:
                s.cache.before_chunk()
                s.mini_prepare(chunk)
                self._prepared = chunk
            t, next_t = self._timesteps[step], self._timesteps[step - 1]
            inp = video.to(BF)
            velocity, cur = s.mini_forward(inp, chunk, step)
            velocity = velocity.detach()
            if self.perturb_step == index:  # one BF16 ulp on the first element
                velocity = velocity.clone()
                velocity.view(-1).view(torch.int16)[0] += 1
            video = ops.euler_step_mini(video, velocity, t, next_t).detach()
            next_solver = dict(solver_state)
            if step == 1:  # last evaluation of the chunk: commit per the released rule
                clean = s.cache.is_clean_sink(chunk)
                if clean:
                    committed = video.to(BF)
                    _, cur = s.mini_forward(committed, chunk, 0)
                    commit_step = 0
                else:
                    committed, commit_step = inp, s.cache.commit_step(chunk)
                    if commit_step != step:
                        raise RuntimeError(f"chunk {chunk} commits at step {commit_step}, not 1")
                s.commit(chunk, commit_step, [tuple(t.detach() for t in kv) for kv in cur])
                c_cpu = committed.detach().cpu().clone()
                c_step = torch.as_tensor(commit_step)
                self._history.append((c_cpu, c_step))
                next_solver[f"committed.{chunk}"] = c_cpu
                next_solver[f"commit_step.{chunk}"] = c_step
            elif s.cache.commit_step(chunk) == step:
                raise RuntimeError(f"chunk {chunk} commits at step {step}, not the last one")
        return (
            {"velocity": {"video": velocity}, "latent": {"video": video}},
            next_solver,
        )


__all__ = ["MODES", "ViduS3MiniLiveAdapter"]
