"""Fetch the weights the row 30 real arms read, into directories the operator names.

    python fetch_weights.py encoder <T5_ENCODER_DIR>   # gated: needs HF_TOKEN (terms accepted)
    python fetch_weights.py yproj <VS3_WEIGHTS>        # public Vidu S3 files, pinned SHA-256

encoder: downloads google/t5gemma-9b-9b-prefixlm-it (config, tokenizer files and only the
safetensors shards that hold model.encoder.* tensors, about 18 GB) with huggingface_hub, and
writes model.safetensors.index.json restricted to the shards on disk, so from_pretrained loads
the encoder half. Token: the HF_TOKEN environment variable or an earlier huggingface-cli login;
it is never printed or written. The resolved repo revision is printed (VS3_T5_REVISION pins
one). Exit 0 ok, 5 file missing / size mismatch, 6 download failed (no network, no access to the
gated repo).

yproj: the two Vidu S3 shards that hold c_embed.y_proj (Avatar Mini shard 1, Avatar Pro shard 1,
about 15 GB) plus config / index / manifest files, from the public repo GensPI/Vidu-S3 at the
revision and SHA-256 pinned below (same pins as the earlier new-rows handoff). Exit 0 ok, 5
hash/size mismatch, 6 download failed.

Both directories must be outside the checkout and outside the run's OUT. The weights are
licensed by their publishers: never commit, copy into results or share them. Delete them after
the stage and say so in the reply.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

T5_REPO = "google/t5gemma-9b-9b-prefixlm-it"
T5_SMALL = (
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)
VIDU_REPO = "GensPI/Vidu-S3"
VIDU_REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
VIDU_FILES = {
    "avatar-pro/backbone/bf16/config.json": (
        448,
        "61eb6232fc53d578a0787b77df6532508fddbd06ca231ed0746197a77d640d6e",
    ),
    "avatar-pro/backbone/bf16/model.safetensors.index.json": (
        71361,
        "db92ba1dd5051e6fdf0c6e00db549c95e0c7de1cf8b389a52e9d1b6ab23d8274",
    ),
    "avatar-pro/backbone/bf16/export_manifest.json": (
        2975,
        "4d1348df4a5cfc4a500dd32c8f6ef0b39b3ab12426c3230932271cfae381be63",
    ),
    "avatar-mini/backbone/bf16/config.json": (
        344,
        "06b97b30f1e9714c3ec54487136ffa53e1e5c8ad24ec17492184e12ac4f0e9ff",
    ),
    "avatar-mini/backbone/bf16/model.safetensors.index.json": (
        53062,
        "1e09ac2c966dea23ae4b9041dc9d1923445e3dd46c395f4757c6f5c60b412177",
    ),
    "avatar-mini/backbone/bf16/export_manifest.json": (
        972,
        "02a29c86eee041120d2c23178d7da979a73a2c67c66ef55348287ef773284d60",
    ),
    "avatar-mini/backbone/bf16/model-00001-of-00005.safetensors": (
        7906068096,
        "cf1a161a07368d8fb79d329f74155397a72c4b6c827931a842b72a8550649558",
    ),
    "avatar-pro/backbone/bf16/model-00001-of-00056.safetensors": (
        7274510816,
        "18b8d3fceb6994c53cac69b10b5264149f08436b51b45d0dcc642e09ba55498a",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch_encoder(root: Path) -> int:
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        print("huggingface_hub is not installed in this env: cannot fetch the encoder")
        return 6
    rev = os.environ.get("VS3_T5_REVISION") or None
    try:
        info = HfApi().model_info(T5_REPO, revision=rev, files_metadata=True)
        print(f"repo {T5_REPO} revision {info.sha}", flush=True)
        root.mkdir(parents=True, exist_ok=True)
        sizes = {s.rfilename: s.size for s in (info.siblings or [])}
        for name in T5_SMALL:
            hf_hub_download(T5_REPO, name, revision=info.sha, local_dir=str(root))
        full = json.loads((root / "model.safetensors.index.json").read_text())
        wm = full["weight_map"]
        shards = sorted({v for k, v in wm.items() if k.startswith("model.encoder.")})
        print(
            f"encoder tensors live in {len(shards)} of {len(set(wm.values()))} shards", flush=True
        )
        for name in shards:
            if (root / name).exists() and (root / name).stat().st_size == sizes[name]:
                print(f"ok  {name} (already present)", flush=True)
                continue
            print(f"downloading {name}", flush=True)
            hf_hub_download(T5_REPO, name, revision=info.sha, local_dir=str(root))
    except Exception as exc:  # noqa: BLE001 - network / access errors: report the class only
        print(f"download failed: {type(exc).__name__}")
        return 6
    bad = [
        n for n in shards if not (root / n).exists() or (root / n).stat().st_size != sizes.get(n)
    ]
    for n in shards:
        print(f"{'BAD' if n in bad else 'ok '} {n}", flush=True)
    if bad:
        print(f"{len(bad)} shard(s) missing or wrong size")
        return 5
    # restrict the index to the shards on disk (the decoder shards are not downloaded)
    keep = set(shards)
    full["weight_map"] = {k: v for k, v in wm.items() if v in keep}
    (root / "model.safetensors.index.json").write_text(json.dumps(full, indent=2))
    print(f"encoder directory ready ({len(shards)} shards)")
    return 0


def fetch_yproj(root: Path) -> int:
    bad = 0
    for name, (size, digest) in VIDU_FILES.items():
        path = root / name
        ok = path.exists() and path.stat().st_size == size and sha256(path) == digest
        if not ok:
            print(f"downloading {name} ({size / 1e9:.2f} GB)", flush=True)
            url = f"https://huggingface.co/{VIDU_REPO}/resolve/{VIDU_REVISION}/{name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".part")
            try:
                with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as out:
                    while block := resp.read(1 << 24):
                        out.write(block)
                part.replace(path)
            except OSError as exc:
                print(f"download failed: {name}: {type(exc).__name__}")
                return 6
            ok = path.stat().st_size == size and sha256(path) == digest
        print(f"{'ok ' if ok else 'BAD'} {name}", flush=True)
        bad += not ok
    if bad:
        print(f"{bad} file(s) missing or mismatched")
        return 5
    print(f"all files verified ({len(VIDU_FILES)})")
    return 0


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in ("encoder", "yproj"):
        print(__doc__)
        return 2
    root = Path(sys.argv[2])
    return fetch_encoder(root) if sys.argv[1] == "encoder" else fetch_yproj(root)


if __name__ == "__main__":
    raise SystemExit(main())
