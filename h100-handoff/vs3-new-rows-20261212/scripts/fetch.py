"""Fetch the Vidu S3 files the new-rows gates read, and verify them.

    python fetch.py [--verify-only] <VS3_WEIGHTS>

Downloads, from the public Hugging Face repo GensPI/Vidu-S3 at a pinned revision, 29 files
(76.6 GB): config / index / export manifest of the four BF16 backbones and the two
refiners (small), all shards of Avatar-Mini (5) and Editing-Mini (4), and shards 1-2 of
Avatar-Pro (blocks 0-1, embeddings). The other Pro shards are not needed: the Pro gates
read blocks 0-1 only, and the fingerprint checks shapes only for shards on disk. Files
already present with the right SHA-256 are kept; ``--verify-only`` never downloads.
Exit 0 when all files verify, 5 on a hash or size mismatch (or a missing file with
``--verify-only``), 6 when the download fails (no network, proxy, ...).

The weights stay under <VS3_WEIGHTS>, outside the checkout and outside the results.
<VS3_WEIGHTS> is laid out as in the Hugging Face repo (``avatar-mini/backbone/bf16/...``).
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "GensPI/Vidu-S3"
REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
FILES = {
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
    "editing-pro/backbone/bf16/config.json": (
        324,
        "b388bfc8d79be76ea86fe0b7173a5201526c1f05e8fe3d27ca0a46d2c2310fd8",
    ),
    "editing-pro/backbone/bf16/model.safetensors.index.json": (
        48450,
        "f4725459f41eb0ad2afa8c8f5403fec05fdbb925a0e6a2f2e553e2a753089521",
    ),
    "editing-pro/backbone/bf16/export_manifest.json": (
        2443,
        "3d64947b0e8162f6ca9f6ff1105650f446d42ac9467bbae9dc8524594e11ba62",
    ),
    "editing-mini/backbone/bf16/config.json": (
        220,
        "7bf4eb835bf11541e6aaefed6bc5b47dd4df8b03e69e82ef72c49b69da80f14d",
    ),
    "editing-mini/backbone/bf16/model.safetensors.index.json": (
        34086,
        "552915fc27733704d610f1c280cfb77bad9dfa9b59ad900ec4c39906f7ff1c1a",
    ),
    "editing-mini/backbone/bf16/export_manifest.json": (
        386,
        "92f759dccb3f1d451aba0d51c4268fc12c1878c97d00537aec66f71f9b57a750",
    ),
    "refiner/avatar/quantized/config.json": (
        295,
        "e4af18b160f125f128ffb7c4253bc27fab3d24d5398b1b830994144288cc22d5",
    ),
    "refiner/avatar/quantized/model.safetensors.index.json": (
        57516,
        "7eddb2cb256c44f58b8303f6c48075fa78bab55dfeaa7c9b2898038ca7ff0b71",
    ),
    "refiner/avatar/quantized/export_manifest.json": (
        342,
        "52563098fc77d287cef80296cec39e3de184574bff30fad60f4eea1af1a67339",
    ),
    "refiner/editing/quantized/config.json": (
        226,
        "a8b3552f158a9d300ca65fad812fa0886c74e6a6878546c33ae584d8649ccea2",
    ),
    "refiner/editing/quantized/model.safetensors.index.json": (
        32017,
        "29b26246488901a6a3c6b49464f2f1951890531641fd6cf12c10d32262511c2f",
    ),
    "refiner/editing/quantized/export_manifest.json": (
        302,
        "801b73332aa0fb8f6b474ef6ea4ea065cd95bdaf9108fdad6a6eb5b6ef25902b",
    ),
    "avatar-mini/backbone/bf16/model-00001-of-00005.safetensors": (
        7906068096,
        "cf1a161a07368d8fb79d329f74155397a72c4b6c827931a842b72a8550649558",
    ),
    "avatar-mini/backbone/bf16/model-00002-of-00005.safetensors": (
        7903641728,
        "fc5a1880fdd545311fc1fbe155853d16d3943603685ed94cd67a1fece8215451",
    ),
    "avatar-mini/backbone/bf16/model-00003-of-00005.safetensors": (
        7937163248,
        "e52f8484325075591bf8ddbc979e2e3b4a455f7eacf455f7d5211fd198c501f1",
    ),
    "avatar-mini/backbone/bf16/model-00004-of-00005.safetensors": (
        7971831984,
        "bf5458a21aa7ac8c0f9984d1c5e5c7972e36328e9f7c9d7ff891341ab11491d7",
    ),
    "avatar-mini/backbone/bf16/model-00005-of-00005.safetensors": (
        6697674680,
        "5fc146b2edc4567817e5041ef35815562d0def374ecacd7f62bf89795a531438",
    ),
    "editing-mini/backbone/bf16/model-00001-of-00004.safetensors": (
        7943264192,
        "30aa4de8ad490f2b0619aa80bd42b4a3f0793546967ef925285814cf6ec135c1",
    ),
    "editing-mini/backbone/bf16/model-00002-of-00004.safetensors": (
        7993809392,
        "6bd3a290fddd921fbe6d2982d98dd5b0056327eac617f821c7db62c553f5cb3b",
    ),
    "editing-mini/backbone/bf16/model-00003-of-00004.safetensors": (
        7903630664,
        "120c386e59f481d7f1c7136f16d8f6eccf72668b4d115e5213476d9790f6b287",
    ),
    "editing-mini/backbone/bf16/model-00004-of-00004.safetensors": (
        1708233144,
        "514e9766b33bcf71bb79458e69a04b59053734277e389b9d78b74260a9bb016d",
    ),
    "avatar-pro/backbone/bf16/model-00001-of-00056.safetensors": (
        7274510816,
        "18b8d3fceb6994c53cac69b10b5264149f08436b51b45d0dcc642e09ba55498a",
    ),
    "avatar-pro/backbone/bf16/model-00002-of-00056.safetensors": (
        5402369752,
        "614bc3b2f3c77480d9988c864f0ab5969a4d2d4574b11a066623f6467b63f9ea",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, dst: Path) -> None:
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as resp, part.open("wb") as out:
        while block := resp.read(1 << 24):
            out.write(block)
    part.replace(dst)


def main() -> int:
    args = sys.argv[1:]
    verify_only = "--verify-only" in args
    args = [a for a in args if a != "--verify-only"]
    if len(args) != 1:
        print(__doc__)
        return 2
    root = Path(args[0])
    bad = 0
    for name, (size, digest) in FILES.items():
        path = root / name
        ok = path.exists() and path.stat().st_size == size and sha256(path) == digest
        if not ok and not verify_only:
            print(f"downloading {name} ({size / 1e9:.2f} GB)", flush=True)
            try:
                download(name, path)
            except OSError as exc:
                print(f"download failed: {name}: {type(exc).__name__}")
                return 6
            ok = path.stat().st_size == size and sha256(path) == digest
        print(f"{'ok ' if ok else 'BAD'} {name}", flush=True)
        bad += not ok
    if bad:
        print(f"{bad} file(s) missing or mismatched")
        return 5
    print(f"all files verified ({len(FILES)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
