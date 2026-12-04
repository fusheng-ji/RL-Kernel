#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""H100 P2: run scripts/inkling2_strict_p1_check.py on the shipped native samples.

The B200 run read the Miles dump and SGLang scores directly; that data is not
shipped. reference/b200-native-samples.json holds the same 8 samples (tokens,
native trainer / SGLang logprobs as FP32 bit patterns), so the check itself
runs unchanged: only its sample loader is replaced.
Usage: p2_check.py <tree> <checkpoint> <samples.json> <out> [extra args]
"""
import importlib.util
import json
import sys

import torch


def main() -> None:
    tree, checkpoint, samples_json, out = sys.argv[1:5]
    spec = importlib.util.spec_from_file_location(
        "p1_check", f"{tree}/scripts/inkling2_strict_p1_check.py"
    )
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)

    def load_samples(_scores, _dump):
        data = json.load(open(samples_json))
        assert data["schema"] == "ink56-p1-native-samples-v1"

        def f32(bits):
            return torch.tensor(bits, dtype=torch.int32).view(torch.float32)

        return [
            {
                "tokens": torch.tensor(s["tokens"]),
                "response_length": s["response_length"],
                "mask": torch.tensor(s["mask"]).bool(),
                "trainer": f32(s["trainer"]),
                "sglang_prefill": f32(s["sglang_prefill"]),
                "sglang_decode": f32(s["sglang_decode"]),
            }
            for s in data["samples"]
        ]

    check.load_samples = load_samples
    sys.argv = [
        "inkling2_strict_p1_check.py",
        "--checkpoint",
        checkpoint,
        "--scores",
        "shipped-json",
        "--dump",
        "shipped-json",
        "--out",
        out,
        *sys.argv[5:],
    ]
    check.main()


if __name__ == "__main__":
    main()
