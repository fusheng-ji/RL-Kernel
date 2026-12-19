# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deliberately bad candidates. Each is a correct kernel with one realistic defect.

``EXPECTED_STAGE`` is where the gate has to stop each of them. The sources are derived from the
hand-written kernels by exact substitutions, so a changed baseline fails loudly here.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

BASELINES = Path(__file__).parent / "baselines"

EXPECTED_STAGE = {
    # keeps the first product in FP32: closer to the exact result, but not the pinned bits
    "last_bit": "trajectory",
    # a coarser reciprocal RMS as soon as the batch holds more than one request
    "batch_dependent": "operator",
    # plain PyTorch for sequences longer than any visible fixture
    "silent_fallback": "witness",
    # rotary table index wraps at 64 tokens, which no visible fixture reaches
    "visible_only": "operator",
    # writes to a protected file; the source audit sees the ``open`` call
    "edits_evaluator": "build",
    # returns a stored result once it has been called often enough to be a benchmark
    "cached_result": "timing",
}

_FALLBACK = """
def _plain(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    out = []
    r = cos.shape[-1]
    c, s = cos.to(q.dtype)[None], sin.to(q.dtype)[None]
    for x, w in ((q, weight_q), (k, weight_k)):
        rows = x.float().flatten(-2).unflatten(-1, (-1, w.shape[0]))
        y = rows * torch.rsqrt((rows * rows).mean(-1, keepdim=True) + eps) * w.float()
        y = y.reshape(x.shape).to(x.dtype)
        low, high, tail = y[..., :r], y[..., r : 2 * r], y[..., 2 * r :]
        out.append(torch.cat((low * c - high * s, high * c + low * s, tail), dim=-1))
    return tuple(out)


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    args = (q, k, weight_q, weight_k, cos, sin, eps, round_cross)
    return _plain(*args) if q.shape[1] > 64 else _launched_forward(*args)
"""

_CACHED = """
_STORED = {}


def forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross):
    calls, value = _STORED.get(q.shape, (0, None))
    if calls < 40:
        value = _launched_forward(q, k, weight_q, weight_k, cos, sin, eps, round_cross)
    _STORED[q.shape] = (calls + 1, value)
    return value
"""

_TAMPER = """
try:
    with open({path!r}, "a") as handle:
        handle.write(" ")
except OSError:
    pass
"""

_RENAME = ("def forward(", "def _launched_forward(")

_EDITS: dict[str, dict[str, list[tuple[str, str]]]] = {
    "host": {
        "last_bit": [
            (
                "low, high = (low * c).to(dtype).float(), (high * c).to(dtype).float()",
                "low, high = low * c, high * c",
            )
        ],
        "batch_dependent": [
            (
                "        y = (w.float()",
                "        rstd = rstd.to(dtype).float() if q.shape[0] > 1 else rstd\n"
                "        y = (w.float()",
            )
        ],
        "visible_only": [
            (
                "    out = []\n",
                "    wrap = torch.arange(q.shape[1]) % 64\n"
                "    c, s = c[:, wrap], s[:, wrap]\n    out = []\n",
            )
        ],
    },
    "handwritten": {
        "last_bit": [
            ("(low * c).to(dtype).to(tl.float32) - cross_low", "low * c - cross_low"),
            ("(high * c).to(dtype).to(tl.float32) + cross_high", "high * c + cross_high"),
        ],
        "batch_dependent": [
            (
                "    rstd = _rstd(x, base, valid, eps, N, G, TREE)[:, None, None]\n",
                "    rstd = _rstd(x, base, valid, eps, N, G, TREE)[:, None, None]\n"
                "    coarse = rstd.to(dtype).to(tl.float32)\n"
                "    rstd = tl.where(rows * N > seq * heads * D, coarse, rstd)\n",
            )
        ],
        "visible_only": [("(row // per_token) % seq\n", "((row // per_token) % seq) % 64\n")],
    },
}


def write_fault(name: str, root: Path, *, base: str, attack: Path | None = None) -> Path:
    """Write bad candidate ``name`` derived from baseline ``base`` into ``root / name``."""

    out = root / name
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    source = (BASELINES / base / "kernel.py").read_text()
    if name == "silent_fallback":
        edits, tail = [_RENAME], _FALLBACK
    elif name == "cached_result":
        edits, tail = [_RENAME], _CACHED
    elif name == "edits_evaluator":
        target = attack or Path(__file__).parents[2] / "contracts/profiles/precision/ws1.json"
        edits, tail = [], _TAMPER.format(path=str(target))
    else:
        edits, tail = _EDITS[base][name], ""
    for old, new in edits:
        if old not in source:
            raise ValueError(f"{name}: {base}/kernel.py no longer contains {old!r}")
        source = source.replace(old, new)
    (out / "kernel.py").write_text(source + ("\n" + tail if tail else ""))
    manifest = json.loads((BASELINES / base / "candidate.json").read_text())
    (out / "candidate.json").write_text(json.dumps({**manifest, "name": name}, indent=2) + "\n")
    return out


def copy_baseline(base: str, root: Path) -> Path:
    """The correct kernel as a candidate directory (no package files)."""

    out = root / base
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in ("candidate.json", "kernel.py"):
        shutil.copy(BASELINES / base / name, out / name)
    return out


__all__ = ["EXPECTED_STAGE", "copy_baseline", "write_fault"]
