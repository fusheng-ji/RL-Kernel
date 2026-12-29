# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Training callback: does the optimizer's update change the stored weights?"""

from __future__ import annotations

import logging
import math
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import torch
import torch.distributed as dist

from rl_engine.validation.common.wrapped_models import local_tensor
from rl_engine.validation.training_numerics import layout
from rl_engine.validation.training_numerics.schema import (
    GroupUpdateStats,
    UpdateAlert,
    UpdateAlertKind,
    UpdateCheckConfig,
    UpdateCheckReport,
)

logger = logging.getLogger(__name__)

# Per-group sums that are added over ranks, in this order.
_SUMS = (
    "samples",
    "elements",
    "intended_sq",
    "cross",
    "stored_sq",
    "total_intended_sq",
    "total_cross",
    "changed",
    "active",
    "eps_limited",
    "grad_below_eps",
    "log_root",
    "step_over_lr",
)


@dataclass
class _Tracked:
    """A sampled parameter with elements on this rank."""

    shard: layout.Shard
    options: int  # position of its optimizer param group
    index: Optional[torch.Tensor]  # positions in the shard, None for all
    count: int


class UpdateCheck:
    """Follow a sample of the weights through ``optimizer.step`` and report what each update did.

    Attach it after the model is wrapped and the optimizer is built::

        check = UpdateCheck(model.named_parameters(), optimizer)
        ...                       # train as before
        check.last_report         # every ``report_interval`` updates

    It hooks ``optimizer.step`` and reads tensors only: the training result is bitwise the same. For
    each sampled element it recomputes the Adam step in FP32 from the optimizer's own moments (the
    intended update) and compares it with how the stored weight changed.

    Works with ``torch.optim.Adam`` and ``AdamW`` on BF16 or FP32 weights: plain modules, DDP, FSDP1
    and FSDP2, full parameters or LoRA. Anything else raises here.

    With ``torch.distributed`` initialized, construction and every report are collective over
    ``process_group`` (default: all ranks), so each of its ranks must step the optimizer together.

    ``group_fn`` maps an original parameter name to its layer group. ``on_report`` gets every
    report, on every rank; alerts are also logged as warnings on the group's first rank.
    """

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, torch.Tensor]],
        optimizer: torch.optim.Optimizer,
        config: Optional[UpdateCheckConfig] = None,
        *,
        group_fn: Optional[Callable[[str], str]] = None,
        process_group: Optional[dist.ProcessGroup] = None,
        on_report: Optional[Callable[[UpdateCheckReport], None]] = None,
    ) -> None:
        if type(optimizer) not in (torch.optim.Adam, torch.optim.AdamW):
            raise TypeError(
                "UpdateCheck recomputes the step of torch.optim.Adam or AdamW, got "
                f"{type(optimizer).__module__}.{type(optimizer).__qualname__}; "
                "pass the inner optimizer if a framework wraps it"
            )
        for options in optimizer.param_groups:
            if options["amsgrad"] or options.get("differentiable"):
                raise ValueError("amsgrad and differentiable optimizers are not supported")
        self.config = config or UpdateCheckConfig()
        self.last_report: Optional[UpdateCheckReport] = None
        self.updates = 0
        self._optimizer = optimizer
        self._process_group = process_group
        self._distributed = dist.is_available() and dist.is_initialized()
        self._on_report = on_report
        self._window = 0
        self._select(layout.optimizer_shards(named_parameters, optimizer), group_fn)
        # Sums per sampled element; made on the first update, where the weights then are.
        self._intended: Optional[torch.Tensor] = None
        self._stored: torch.Tensor
        self._total_intended: torch.Tensor
        self._total_stored: torch.Tensor
        self._before: Optional[torch.Tensor] = None
        self._steps_before: torch.Tensor
        self._handles = [
            optimizer.register_step_pre_hook(self._before_step),
            optimizer.register_step_post_hook(self._after_step),
        ]

    def close(self) -> None:
        """Stop following the optimizer."""

        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._intended = self._before = None

    def reset(self) -> None:
        """Start again from the current weights, e.g. after changing the learning rate."""

        self.updates = self._window = 0
        self._intended = None

    # --- what to follow -----------------------------------------------------------------------

    def _select(self, shards: list[layout.Shard], group_fn: Optional[Callable[[str], str]]) -> None:
        cfg = self.config
        group_of = group_fn or layout.default_groups([s.name for s in shards], cfg.layer_ranges)
        members: dict[str, list[int]] = {}
        for i, shard in enumerate(shards):
            members.setdefault(group_of(shard.name), []).append(i)
        if self._distributed:
            mine = [(s.name, str(s.param.dtype)) for s in shards], list(members.items())
            everyone: list[Any] = [None] * dist.get_world_size(self._process_group)
            dist.all_gather_object(everyone, mine, group=self._process_group)
            if any(other != mine for other in everyone):
                raise ValueError(
                    "the ranks of process_group train different parameters; pass a group whose "
                    "ranks share them, e.g. one pipeline stage"
                )
            counts: list[Any] = [None] * len(everyone)
            dist.all_gather_object(counts, [s.numel for s in shards], group=self._process_group)
            totals = [sum(sizes) for sizes in zip(*counts)]
        else:
            totals = [s.numel for s in shards]

        options_of = {
            id(p): i for i, g in enumerate(self._optimizer.param_groups) for p in g["params"]
        }
        self._groups: list[str] = []
        self._members: list[list[tuple[layout.Shard, int]]] = []
        self._tracked: list[_Tracked] = []
        self._bounds = [0]  # group g is samples [bounds[g], bounds[g + 1]) of this rank
        weights = []
        for name, positions in members.items():
            positions = [i for i in positions if totals[i] > 0]
            if not positions:
                continue
            picked = layout.pick_by_size(
                [totals[i] for i in positions],
                cfg.tensors_per_group,
                cfg.seed ^ zlib.crc32(name.encode()),
            )
            chosen = [positions[k] for k, _ in picked]
            share = max(1, cfg.elements_per_group // len(chosen))
            self._groups.append(name)
            self._members.append([(shards[i], options_of[id(shards[i].param)]) for i in chosen])
            end = self._bounds[-1]
            for i, (_, stands_for), (shard, options) in zip(chosen, picked, self._members[-1]):
                if shard.numel == 0:
                    continue
                index = layout.sample_positions(shard, totals[i], share, cfg.seed)
                count = shard.numel if index is None else index.numel()
                self._tracked.append(_Tracked(shard, options, index, count))
                # Elements of the group that one sample stands for.
                weights.append(shard.numel / count * stands_for / totals[i])
                end += count
            self._bounds.append(end)
        self._sizes = torch.tensor([t.count for t in self._tracked], dtype=torch.long)
        self._weights = torch.tensor(weights, dtype=torch.float64)

    def _gather(self, read: Callable[[_Tracked], Optional[torch.Tensor]]) -> torch.Tensor:
        """The sampled elements of one tensor per tracked parameter, in FP32, in group order."""

        parts = []
        for t in self._tracked:
            tensor = read(t)
            if tensor is None:
                parts.append(torch.zeros(t.count, device=t.shard.param.device))
                continue
            flat = local_tensor(tensor).detach().reshape(-1)
            flat = flat.narrow(0, t.shard.offset, t.shard.numel)
            if t.index is not None:
                if t.index.device != flat.device:
                    t.index = t.index.to(flat.device)
                flat = flat.index_select(0, t.index)
            parts.append(flat)
        return torch.cat(parts).float() if parts else torch.empty(0)

    def _state(self, t: _Tracked, name: str) -> Optional[torch.Tensor]:
        return self._optimizer.state.get(t.shard.param, {}).get(name)

    def _steps(self, device: torch.device) -> torch.Tensor:
        """Adam's step count of every tracked parameter; 0 before its first update."""

        steps = [self._state(t, "step") for t in self._tracked]
        if all(s is None or not torch.is_tensor(s) or s.device.type == "cpu" for s in steps):
            values = [0.0 if s is None else float(s) for s in steps]
            return torch.tensor(values, dtype=torch.float64, device=device)
        zero = torch.zeros((), dtype=torch.float64, device=device)  # fused or capturable: no sync
        return torch.stack(
            [zero if s is None else local_tensor(s).to(device, torch.float64) for s in steps]
        )

    # --- around optimizer.step ----------------------------------------------------------------

    @torch.no_grad()
    def _before_step(self, *_: Any) -> None:
        self._before = self._gather(lambda t: t.shard.param)
        self._steps_before = self._steps(self._before.device)

    @torch.no_grad()
    def _after_step(self, *_: Any) -> None:
        before, self._before = self._before, None
        if before is None:
            return  # attached or reset inside a step
        device = before.device
        after = self._gather(lambda t: t.shard.param)
        root, eps, adam, intended = self._adam_step(before)
        if self._intended is None:
            self._intended, self._stored = torch.zeros_like(before), torch.zeros_like(before)
            self._total_intended = torch.zeros_like(before)
            self._total_stored = torch.zeros_like(before)
        elif self._intended.device != device:
            self._intended, self._stored = self._intended.to(device), self._stored.to(device)
            self._total_intended = self._total_intended.to(device)
            self._total_stored = self._total_stored.to(device)
        self._intended += intended
        self._stored += after - before
        self.updates += 1
        self._window += 1
        if self._window == self.config.report_interval:
            self._report(root, eps, adam)

    def _adam_step(self, before: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """``(sqrt(v_hat), eps, Adam step / lr, whole update)`` per sample, from the moments the
        optimizer has just written."""

        device = before.device
        # Read at every step: schedules change the options and load_state_dict replaces the dicts.
        options = [
            (
                float(o["lr"]),
                float(o["betas"][0]),
                float(o["betas"][1]),
                float(o["eps"]),
                float(o["weight_decay"]) if _decoupled(self._optimizer, o) else 0.0,
            )
            for o in self._optimizer.param_groups
        ]
        rows = [options[t.options] for t in self._tracked]
        table = torch.tensor(rows, dtype=torch.float64, device=device).reshape(-1, 5)
        lr, beta1, beta2, eps, decay = table.unbind(1)
        steps = self._steps(device)
        ran = steps > self._steps_before.to(device)  # no gradient or a skipped step: no update
        seen = steps.clamp(min=1.0)
        if self._sizes.device != device:
            self._sizes, self._weights = self._sizes.to(device), self._weights.to(device)

        def spread(per_tensor: torch.Tensor) -> torch.Tensor:
            return per_tensor.float().repeat_interleave(self._sizes, output_size=before.numel())

        eps_each = spread(eps)
        root = self._gather(lambda t: self._state(t, "exp_avg_sq")).sqrt_()
        root *= spread((1 - beta2**seen).rsqrt())
        moment = self._gather(lambda t: self._state(t, "exp_avg"))
        moment *= spread(ran / (1 - beta1**seen))
        denominator = root + eps_each
        adam = torch.where(denominator > 0, moment / denominator, 0.0).neg_()
        update = adam * spread(lr) - before * spread(ran * lr * decay)
        return root, eps_each, adam, update

    # --- report -------------------------------------------------------------------------------

    @torch.no_grad()
    def _report(self, root: torch.Tensor, eps: torch.Tensor, adam: torch.Tensor) -> None:
        assert self._intended is not None
        self._total_intended += self._intended
        self._total_stored += self._stored
        grad = self._gather(lambda t: t.shard.param.grad)
        weight = self._weights.repeat_interleave(self._sizes, output_size=root.numel())
        sums = torch.zeros(len(self._groups), len(_SUMS), dtype=torch.float64, device=root.device)
        for g, (start, end) in enumerate(zip(self._bounds, self._bounds[1:])):
            w, r, e = weight[start:end], root[start:end], eps[start:end]
            i, s = self._intended[start:end].double(), self._stored[start:end].double()
            all_i, all_s = self._total_intended[start:end].double(), self._total_stored[start:end]
            active = r > 0
            sums[g, 0] = end - start
            sums[g, 1:] = torch.stack(
                [
                    w.sum(),
                    (w * i * i).sum(),
                    (w * i * s).sum(),
                    (w * s * s).sum(),
                    (w * all_i * all_i).sum(),
                    (w * all_i * all_s).sum(),
                    (w * (all_s != 0)).sum(),
                    (w * active).sum(),
                    (w * (active & (r < e))).sum(),
                    (w * (grad[start:end].abs() < e)).sum(),
                    (w * torch.where(active, r.double(), 1.0).log()).sum(),
                    (w * adam[start:end].abs()).sum(),
                ]
            )
        if self._distributed:
            if dist.get_backend(self._process_group) == "nccl" and sums.device.type == "cpu":
                sums = sums.cuda()  # weights offloaded to the CPU, or no sample on this rank
            dist.all_reduce(sums, group=self._process_group)
        groups = tuple(self._stats(g, dict(zip(_SUMS, row))) for g, row in enumerate(sums.tolist()))
        alerts: tuple[UpdateAlert, ...] = ()
        if self._window >= self.config.min_updates_to_alert:
            alerts = tuple(a for stats in groups for a in _alerts(stats, self.config))
        self.last_report = UpdateCheckReport(self.updates, self._window, groups, alerts)
        self._window = 0
        self._intended.zero_()
        self._stored.zero_()
        if not self._distributed or dist.get_rank(self._process_group) == 0:
            for alert in alerts:
                logger.warning(
                    "update %d, %s: %s Suggestions: %s.",
                    self.updates,
                    alert.group,
                    alert.message,
                    "; ".join(alert.suggestions),
                )
        if self._on_report is not None:
            self._on_report(self.last_report)

    def _stats(self, g: int, s: dict[str, float]) -> GroupUpdateStats:
        def ratio(top: float, bottom: float) -> Optional[float]:
            share = top / bottom if bottom > 0 else math.nan
            return share if math.isfinite(share) else None

        members = self._members[g]
        options = [self._optimizer.param_groups[i] for i in {i for _, i in members}]
        log_root = ratio(s["log_root"], s["active"])
        dtypes = {str(shard.param.dtype).replace("torch.", "") for shard, _ in members}
        return GroupUpdateStats(
            group=self._groups[g],
            param_dtype="+".join(sorted(dtypes)),
            lr=max(float(o["lr"]) for o in options),
            eps=max(float(o["eps"]) for o in options),
            tensors=len(members),
            sampled_elements=int(s["samples"]),
            kept_share=ratio(s["cross"], s["intended_sq"]),
            kept_share_total=ratio(s["total_cross"], s["total_intended_sq"]),
            update_cosine=ratio(s["cross"], (s["intended_sq"] * s["stored_sq"]) ** 0.5),
            intended_update_norm=s["intended_sq"] ** 0.5,
            stored_update_norm=s["stored_sq"] ** 0.5,
            changed_share_total=s["changed"] / s["elements"],
            eps_limited_share=ratio(s["eps_limited"], s["active"]),
            grad_below_eps_share=s["grad_below_eps"] / s["elements"],
            zero_gradient_share=max(0.0, 1 - s["active"] / s["elements"]),
            gradient_scale=None if log_root is None else math.exp(log_root),
            mean_step_over_lr=s["step_over_lr"] / s["elements"],
        )


def _decoupled(optimizer: torch.optim.Optimizer, options: dict[str, Any]) -> bool:
    """Adam's L2 decay is already in the moments; AdamW's is applied to the weight."""

    return isinstance(optimizer, torch.optim.AdamW) or bool(options.get("decoupled_weight_decay"))


def _alerts(stats: GroupUpdateStats, config: UpdateCheckConfig) -> list[UpdateAlert]:
    out = []
    limited = stats.eps_limited_share
    norms = (stats.intended_update_norm, stats.stored_update_norm)
    if not all(math.isfinite(norm) for norm in norms):
        out.append(
            UpdateAlert(
                UpdateAlertKind.UPDATE_LOST,
                stats.group,
                0.0,
                config.min_kept_share,
                "the intended or the stored update is not finite (norms {:.3g} and {:.3g}).".format(
                    *norms
                ),
                ("look for the first loss or gradient that is not finite",),
            )
        )
    if stats.kept_share is not None and stats.kept_share < config.min_kept_share:
        if "bfloat16" in stats.param_dtype:
            advice: tuple[str, ...] = (
                "keep the optimizer's weights in FP32 and round only the copy the model reads",
                "or write the BF16 weights with stochastic rounding",
            )
        else:
            advice = ("check the learning rate: the step is below the resolution of the weights",)
        out.append(
            UpdateAlert(
                UpdateAlertKind.UPDATE_LOST,
                stats.group,
                stats.kept_share,
                config.min_kept_share,
                f"the {stats.param_dtype} weights kept {stats.kept_share:.1%} of the update the "
                f"optimizer asked for at lr {stats.lr:.1e} "
                f"(alert below {config.min_kept_share:.0%}).",
                advice,
            )
        )
    if (
        limited is not None
        and limited > config.max_eps_limited_share
        and stats.gradient_scale is not None
    ):
        out.append(
            UpdateAlert(
                UpdateAlertKind.EPS_LIMITED,
                stats.group,
                limited,
                config.max_eps_limited_share,
                f"eps {stats.eps:.0e} cuts the step of {limited:.1%} of the elements by more than "
                f"half (alert above {config.max_eps_limited_share:.0%}); the typical gradient is "
                f"{stats.gradient_scale:.1e}.",
                (f"lower eps to about {stats.gradient_scale / 100:.0e}",),
            )
        )
    return out


__all__ = ["UpdateCheck"]
