# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-name views of the tensors SGLang loaded, without copies.

The strict model reads weights by their HF checkpoint names. SGLang renames a few
tensors and packs six attention projections into one ``qkvr`` weight
(``Inkling2ForConditionalGeneration.load_weights``); every packed shard is a
contiguous row range, so it is returned as a view. Online updates go through the
same ``load_weights`` and write these storages in place.

``post_load_weights`` keeps raw tensors raw for this profile: AttnRes queries are
scaled into a separate cache (``Inkling2AttnRes._scaled_queries``) and the loop
controllers are re-pointed at rows of a stacked tensor. ``verify_against_checkpoint``
checks every view against the checkpoint bits, so a layout change is caught rather
than assumed.
"""

from collections.abc import Callable, Iterable

import torch

PROJECTIONS = ("wq_du", "wk_dv", "wv_dv", "wr_du", "gate_attn", "attn_sink_proj")


def sglang_param_name(checkpoint_name: str) -> tuple[str, int | None]:
    """The SGLang parameter a checkpoint tensor loads into, and its qkvr shard."""
    name = checkpoint_name.removeprefix("model.")
    name = name.replace(".embed.weight", ".embed_tokens.weight")
    name = name.replace(".unembed.weight", ".lm_head.weight")
    name = name.replace(".embed_tokens.embed_norm.", ".embed_norm.")
    name = name.replace(".embed.embed_norm.", ".embed_norm.")
    shard = None
    for i, projection in enumerate(PROJECTIONS):
        if f".attn.{projection}." in name:
            name = name.replace(f".{projection}.", ".qkvr.")
            shard = i
            break
    for leaf in ("w13_weight", "w2_weight"):
        name = name.replace(f".mlp.{leaf}", f".mlp.experts.{leaf}")
    return name, shard


class SGLangWeightViews:
    """``get(checkpoint_name)`` over the live SGLang model (re-resolved on every call)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model

    def _qkvr_rows(self, param_name: str, shard: int) -> tuple[int, int]:
        attn = self.model.get_submodule(param_name.rsplit(".qkvr.", 1)[0])
        sizes: list[int] = list(attn.split_sizes)  # type: ignore[arg-type]
        return sum(sizes[:shard]), sizes[shard]

    def get(self, checkpoint_name: str) -> torch.Tensor:
        name, shard = sglang_param_name(checkpoint_name)
        params = dict(self.model.named_parameters())
        if name not in params:
            raise KeyError(f"{checkpoint_name}: no SGLang parameter {name}")
        data = params[name].data
        if shard is None:
            return data
        if not name.endswith(".weight"):
            raise KeyError(f"{checkpoint_name}: packed bias shards are not in this profile")
        start, size = self._qkvr_rows(name, shard)
        return data.narrow(0, start, size)

    def getter(self) -> Callable[[str], torch.Tensor]:
        return self.get


def strict_weights_from(config, get: Callable[[str], torch.Tensor]):
    """The strict model's weight tree over ``get(name)`` (names without ``model.llm.``)."""
    from rl_engine.models.inkling2.strict.weights import build_weights

    return build_weights(config, get)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().reshape(-1).view(torch.uint8)


def verify_against_checkpoint(
    views: SGLangWeightViews, model_dir: str, names: Iterable[str] | None = None
) -> dict:
    """Bitwise compare each view with the checkpoint tensor; returns a summary."""
    import json

    from safetensors import safe_open

    index = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
    wanted = (
        sorted(names)
        if names is not None
        else sorted(n for n in index if n.startswith("model.llm."))
    )
    by_file: dict = {}
    for n in wanted:
        by_file.setdefault(index[n], []).append(n)
    mismatched, checked = [], 0
    for file, group in sorted(by_file.items()):
        with safe_open(f"{model_dir}/{file}", "pt", device="cpu") as f:
            for n in group:
                ref = f.get_tensor(n)
                got = views.get(n)
                same = (
                    got.shape == ref.shape
                    and got.dtype == ref.dtype
                    and torch.equal(_bytes(got.cpu()), _bytes(ref))
                )
                checked += 1
                if not same:
                    mismatched.append(
                        {
                            "name": n,
                            "got": [list(got.shape), str(got.dtype)],
                            "ref": [list(ref.shape), str(ref.dtype)],
                        }
                    )
    return {"checked": checked, "mismatched": mismatched}
