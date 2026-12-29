# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Names and local data of a model that FSDP, DDP, torch.compile, checkpointing or PEFT wraps."""

from __future__ import annotations

import torch

_WRAPPERS = {"_fsdp_wrapped_module", "_checkpoint_wrapped_module", "_orig_mod", "base_layer"}


def plain_name(name: str) -> str:
    """Module or parameter name without what the wrappers add to it.

    ``module`` (DDP) and ``base_model.model`` (PEFT) are removed only at the front: deeper inside
    they are names of the model itself. Pass the whole name, not the part below a submodule.
    """

    parts = [part for part in name.split(".") if part not in _WRAPPERS]
    while parts[:1] == ["module"] or parts[:2] == ["base_model", "model"]:
        del parts[: 1 if parts[0] == "module" else 2]
    return ".".join(parts)


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """This rank's shard of a DTensor; any other tensor as it is."""

    return tensor.to_local() if hasattr(tensor, "to_local") else tensor
