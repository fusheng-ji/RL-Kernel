# SPDX-License-Identifier: Apache-2.0
"""Per-forward routing ([rows, 48, 8], selection order) and 48-visit evidence records.

The strict gate's choices come straight from the strict model's output (one
``route`` per visit), not from SGLang's routed-experts capturer, which indexes
24 physical layers and would let the three core passes overwrite each other.

When ``RLK_INKLING2_SGLANG_RECORD_DIR`` is set, every forward appends one file
``fwd-<pid>-<n>.pt`` holding, per request, its key (``rid`` when SGLang exposes
it, else the request-pool slot), the absolute positions of its rows and their
routes, plus the forward's evidence report. INK-59 ``export_selected_logprob``
consumes the routes after the caller aligns them with its token rows.
"""

from __future__ import annotations

import itertools
import os

import torch

_COUNTER = itertools.count()
_LAST: dict = {}


def last_record() -> dict:
    """The most recent forward's summary (evidence + shapes), for tests and probes."""
    return dict(_LAST)


def _request_keys(forward_batch, n: int) -> list:
    for attr in ("rids", "req_ids"):
        keys = getattr(forward_batch, attr, None)
        if keys is not None and len(keys) == n:
            return list(keys)
    return [f"slot{int(r)}" for r in forward_batch.req_pool_indices.tolist()]


def record_forward(forward_batch, cache, out, directory: str | None) -> None:
    evidence = out.evidence
    if not evidence.get("fallback_free") or evidence.get("logical_visits") != 48:
        raise RuntimeError(
            f"strict forward evidence incomplete: {evidence.get('logical_visits')} visits"
        )
    routes = out.routes
    if routes.shape != (cache.num_rows, 48, 8):
        raise RuntimeError(f"unexpected strict routes {tuple(routes.shape)}")
    _LAST.clear()
    _LAST.update(
        mode="decode" if cache.is_decode else "extend", rows=cache.num_rows, evidence=evidence
    )
    if not directory:
        return
    keys = _request_keys(forward_batch, len(cache.requests))
    requests = []
    for key, seg in zip(keys, cache.requests, strict=True):
        requests.append(
            {
                "key": key,
                "positions": (seg.prefix_len, seg.seq_len),
                "routes": routes[seg.row_start : seg.row_end].to(torch.int16).cpu(),
            }
        )
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"fwd-{os.getpid()}-{next(_COUNTER):08d}.pt")
    torch.save({"mode": _LAST["mode"], "requests": requests, "evidence": evidence}, path)
