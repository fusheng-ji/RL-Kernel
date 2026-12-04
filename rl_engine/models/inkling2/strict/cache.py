# SPDX-License-Identifier: Apache-2.0
"""Per-visit paged KV pool and per-sequence conv state for strict inference.

Every logical visit (48 for Inkling 2 Mini) owns its own K/V buffer and its
own short-convolution histories, as SGLang allocates one KV layer per visit.
Token slots are shared across visits: a sequence owns pages, and the slot of
document position ``j`` is ``pages[j // page_size] * page_size + j % page_size``
in every visit's buffer. A SGLang binding can hand its own per-layer buffers
and ``req_to_token`` pages to the model through the same two methods
(``kv_buffers`` and ``block_table``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import StrictInkling2Config

CONV_STREAMS = ("k", "v", "attn", "mlp")


class StrictKVPool:
    def __init__(
        self,
        config: StrictInkling2Config,
        *,
        num_pages: int,
        page_size: int = 128,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if num_pages <= 0 or page_size <= 0:
            raise ValueError("pool needs positive page count and size")
        self.config = config
        self.page_size = page_size
        self.num_pages = num_pages
        shape = (config.num_visits, num_pages * page_size, config.n_kv_heads, config.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self._free = list(range(num_pages))

    def allocate(self, count: int) -> list[int]:
        if count > len(self._free):
            raise RuntimeError(f"KV pool exhausted: need {count}, have {len(self._free)}")
        pages, self._free = self._free[:count], self._free[count:]
        return pages

    def release(self, pages: list[int]) -> None:
        self._free.extend(pages)
        self._free.sort()

    def kv_buffers(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k[visit], self.v[visit]


@dataclass
class StrictSequenceState:
    """One inference sequence: token count, KV pages and conv histories (oldest first)."""

    pool: StrictKVPool
    length: int = 0
    pages: list[int] = field(default_factory=list)
    conv: dict[str, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def new(cls, pool: StrictKVPool) -> "StrictSequenceState":
        cfg = pool.config
        taps = cfg.sconv_kernel - 1
        device = pool.k.device
        conv = {
            name: torch.zeros(
                (cfg.num_visits, taps, cfg.kv_dim if name in ("k", "v") else cfg.hidden),
                device=device,
                dtype=torch.bfloat16,
            )
            for name in CONV_STREAMS
        }
        return cls(pool=pool, conv=conv)

    def reserve(self, new_tokens: int) -> None:
        need = -(-(self.length + new_tokens) // self.pool.page_size) - len(self.pages)
        if need > 0:
            self.pages.extend(self.pool.allocate(need))

    def release(self) -> None:
        self.pool.release(self.pages)
        self.pages = []
        self.length = 0
        for tensor in self.conv.values():
            tensor.zero_()
