# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #642 GDN H100 round 2: RL-Kernel conv/recurrence vs SGLang sglang-miles 297e54fd.

Runs the prior-art survey of the tree under test (benchmarks/operators/linear_attn/gdn_prior_art.py)
restricted to the RL-Kernel rows and the SGLang rows, plus one row the survey does not have:
SGLang's Triton extend path as its GDN backend calls it (fused_gdn_gating, then
chunk_gated_delta_rule with in-kernel Q/K L2 norm, the state pool and indices).

usage: python round2_survey.py <tree> <out.json>   (SGLang via PYTHONPATH=<SGL>/python)
"""

import json
import subprocess
import sys
from pathlib import Path

tree, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
sys.path.insert(0, str(tree / "benchmarks/operators/linear_attn"))
sys.path.insert(0, str(tree))
import gdn_prior_art as P  # noqa: E402
import torch  # noqa: E402


def sglang_extend_chunk(inp):
    """SGLang Triton GDN extend (gdn_backend + gdn_triton.py); state pool updated in place."""
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating

    q, k, v = P._split_qkv(inp["qkv"])
    g, beta = fused_gdn_gating(inp["A_log"], inp["a"], inp["b"], inp["dt_bias"])
    pool = inp["bank"].clone().contiguous()
    tokens = q.shape[1]
    o, _, _ = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=pool,
        initial_state_indices=inp["slots"].to(torch.int32),
        cu_seqlens=inp["cu"].to(P.DEV, torch.int64),
        head_first=False,
        use_qk_l2norm_in_kernel=True,
        inplace_update=True,
    )
    return o.reshape(tokens, P.HV, P.V), pool


P.REC = {
    "rlk_canonical": P.rlk_rec,
    "sglang_packed_decode": P.sglang_decode,
    "sglang_extend_triton_chunk": sglang_extend_chunk,
    "rlk_kernel_beta_rounded_survey": P.rlk_rec_beta_rounded,
}
P.CONV = {
    "rlk": (P.rlk_conv, P.rlk_conv),
    "sglang_conv1d_fn+update": (P.sglang_conv, P.sglang_conv_decode),
    "sglang_conv1d_fn+fused_proj_decode": (P.sglang_conv, P.sglang_fused_proj_conv_decode),
}


def head(path):
    try:
        return subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unknown: {exc}"


import sglang  # noqa: E402

result = {
    "environment": P.environment(),
    "tree_head": head(tree),
    "sglang_file_dir": "<SGL>/python/sglang" if "/python/sglang" in sglang.__file__ else "other",
    "sglang_head": head(Path(sglang.__file__).resolve().parents[2]),
    "geometry": {"H": P.H, "HV": P.HV, "K": P.K, "V": P.V, "W": P.W, "C": P.C},
    "recurrence": P.survey_recurrence(10),
    "conv": P.survey_conv(10),
}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(result, indent=1))
print(json.dumps({k: result[k] for k in ("environment", "tree_head", "sglang_head")}, indent=1))
