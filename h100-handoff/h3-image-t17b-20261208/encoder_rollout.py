"""T17b: the RL components rollout with the text encoder's cuDNN SDPA set explicitly.

    python encoder_rollout.py --cudnn-sdp {on,off} \
        --tool <tree>/tools/validation/models/h3_image_rl_components.py \
        -- --root <IMGV> ... --out <folder>

Runs ``<tool> rollout <args after -->`` unchanged, except that every vLLM-Omni engine it builds gets
``additional_config["text_encoder_cudnn_sdp"]`` (vLLM-Omni's own knob: the pipeline sets
``text_encoder.cudnn_sdp`` from it on every rank). Neither tree under test is edited.

Writes ``<folder>/encoder.json``: the value requested, the additional_config the engine was built
with, and each rank's ``text_encoder`` readback from the tool's own ``rlk_h3_image_report`` call.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path
from typing import Any


def _text_encoder_readbacks(result: Any) -> list:
    found: list = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            if isinstance(x.get("text_encoder"), dict):
                found.append({"rank": x.get("rank"), **x["text_encoder"]})
            else:
                for v in x.values():
                    walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(result)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cudnn-sdp", choices=("on", "off"), required=True)
    ap.add_argument("--tool", type=Path, required=True)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    out = Path(rest[rest.index("--out") + 1])
    want = args.cudnn_sdp == "on"
    record: dict = {"requested_text_encoder_cudnn_sdp": want, "engines": [], "readbacks": []}

    import vllm_omni.entrypoints.async_omni as ao

    base = ao.AsyncOmni

    class Pinned(base):  # type: ignore[misc, valid-type]
        def __init__(self, *a: Any, **kw: Any) -> None:
            config = dict(kw.get("additional_config") or {})
            config["text_encoder_cudnn_sdp"] = want
            kw["additional_config"] = config
            record["engines"].append({k: repr(v) for k, v in sorted(config.items())})
            super().__init__(*a, **kw)

        async def collective_rpc(self, method: str, *a: Any, **kw: Any) -> Any:
            result = await super().collective_rpc(method, *a, **kw)
            if method == "rlk_h3_image_report":
                record["readbacks"].extend(_text_encoder_readbacks(result))
            return result

    ao.AsyncOmni = Pinned
    sys.argv = [str(args.tool), "rollout", *rest]
    code: Any = 0
    try:
        runpy.run_path(str(args.tool), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
    finally:
        record["readback_cudnn_sdp"] = sorted(
            {str(r.get("cudnn_sdp")) for r in record["readbacks"]}
        )
        record["ok"] = bool(record["readbacks"]) and record["readback_cudnn_sdp"] == [str(want)]
        out.mkdir(parents=True, exist_ok=True)
        (out / "encoder.json").write_text(json.dumps(record, indent=1) + "\n")
        print(
            "encoder",
            json.dumps(
                {
                    k: record[k]
                    for k in ("requested_text_encoder_cudnn_sdp", "readback_cudnn_sdp", "ok")
                }
            ),
            flush=True,
        )
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
