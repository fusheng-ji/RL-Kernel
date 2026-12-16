"""Fetch the Avatar-Pro BF16 backbone (public weights, 266 GB) and verify it against pinned hashes.

    python fetch.py [--verify-only] [--size-only] <WEIGHTS_DIR>

From the public Hugging Face repo ``GensPI/Vidu-S3`` at a pinned revision, the 59 files of
``avatar-pro/backbone/bf16/`` (56 shards, config, index, export manifest; 247.4 GiB) are written
under ``<WEIGHTS_DIR>/``. No token is needed. Each file is checked against its pinned size and
SHA-256 (git blob id for the three small JSON files that carry no SHA-256), a half-downloaded
shard is resumed, and a wrong file is removed. ``--size-only`` checks sizes without hashing (use
it only after a full verify). Exit 0 when all 59 verify, 5 on a size / hash mismatch (or a
missing file with ``--verify-only``), 6 when a download fails. Weights stay outside the checkout
and are never copied into results.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "GensPI/Vidu-S3"
REVISION = "7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6"
PREFIX = "avatar-pro/backbone/bf16/"
# name: (size, sha256 or None, git blob sha1 or None)
FILES = {
    "config.json": (448, None, "6b1bf51be2eae9d0a651d07f8419bf8d28ae5e6d"),
    "export_manifest.json": (2975, None, "4d6a12a15a0f5db0893f39c87006a2080321768d"),
    "model-00001-of-00056.safetensors": (
        7274510816,
        "18b8d3fceb6994c53cac69b10b5264149f08436b51b45d0dcc642e09ba55498a",
        None,
    ),
    "model-00002-of-00056.safetensors": (
        5402369752,
        "614bc3b2f3c77480d9988c864f0ab5969a4d2d4574b11a066623f6467b63f9ea",
        None,
    ),
    "model-00003-of-00056.safetensors": (
        4026532008,
        "948f4bf1c63d63c3a5859866ede8a04d65455804b754829364d9faf0977ea4d9",
        None,
    ),
    "model-00004-of-00056.safetensors": (
        5402369760,
        "693647c3a5a0f59cb369bac8387366e38bae86415ce7517291dec63552fb867d",
        None,
    ),
    "model-00005-of-00056.safetensors": (
        4026532008,
        "a934d462fdf56cfac15c9ff16640c09363a3e955054b1e814c2de22f6c404c8d",
        None,
    ),
    "model-00006-of-00056.safetensors": (
        5402369760,
        "1ed74f77585b7af24cd846854552f437a94a3d77547a749c1c68b8132c3accd9",
        None,
    ),
    "model-00007-of-00056.safetensors": (
        4026532008,
        "0391f2d8a3b74fb7ae0c2988c133fca5254d4fa8b5a9c05735c368c57739c2e2",
        None,
    ),
    "model-00008-of-00056.safetensors": (
        5402369760,
        "049973dcd9e2a4deb589fbc1f6bfc40d84c99f843147d0cf7a030dca1b3d23a5",
        None,
    ),
    "model-00009-of-00056.safetensors": (
        4026532008,
        "a8a61913a2edcddc6935783009399952e0ad86f362a9879310f8d1714a679fe8",
        None,
    ),
    "model-00010-of-00056.safetensors": (
        5402369760,
        "3e95cf6a8cf66b968fd2152a27a0c91c9675c53e7d2654c10976987133b98492",
        None,
    ),
    "model-00011-of-00056.safetensors": (
        4026532008,
        "d2469cff362ce3d0534d5c42d7bf0316b13ef4fb32b405f7b4bdf7f198434954",
        None,
    ),
    "model-00012-of-00056.safetensors": (
        5402369760,
        "f46040a27f351fc9ce6a19c5e3a13b0dcb7d62a4d56ace707e31b5055b690c43",
        None,
    ),
    "model-00013-of-00056.safetensors": (
        4026532008,
        "577d02b41f56825d7288befaf3c2cf9003436d429585ec65a06215e193afe099",
        None,
    ),
    "model-00014-of-00056.safetensors": (
        5402369760,
        "be6cf7b3de5e86fadd319be5cb96cc5333bdab24fa5a22b782981c56323c95d8",
        None,
    ),
    "model-00015-of-00056.safetensors": (
        4026532008,
        "cd8e33e312d0be48e2b211e9ce441de6d53c7b0b836992b504c47a35e24087e1",
        None,
    ),
    "model-00016-of-00056.safetensors": (
        5402369760,
        "478f9afb1d91493cd64c7e793370f91b5a2fcc382da339caa184ad59f27ea7a2",
        None,
    ),
    "model-00017-of-00056.safetensors": (
        4026532008,
        "aee58d0bf1f5ab84c33f0310d2e1d8b5c060055b94c10f8132d665a1d7a0c7fa",
        None,
    ),
    "model-00018-of-00056.safetensors": (
        5402369760,
        "6bd256b22d9d8f01ebffeaaafb550a7f0b72769d3cda4ae3c3c48c0a05269410",
        None,
    ),
    "model-00019-of-00056.safetensors": (
        4026532008,
        "d2d7076a42ff2067fffbe1fecc27a129b8b1bb8315c7ecb0458568f29a1188a9",
        None,
    ),
    "model-00020-of-00056.safetensors": (
        5402369760,
        "50681a79713374577ad22f6b9e86f84d59450be6284f8bacafecd0027af3d265",
        None,
    ),
    "model-00021-of-00056.safetensors": (
        4026532008,
        "396fad6084844d4efcc494bb21f09116275caf5745fbd6fae1fa00c2d1e92bdc",
        None,
    ),
    "model-00022-of-00056.safetensors": (
        5402369736,
        "27c479bf5a6157f17c037f1cd9c288411af20784220534461177cbe9709da1ff",
        None,
    ),
    "model-00023-of-00056.safetensors": (
        4026532000,
        "9845c421f2c22500fb3c21f069b0b675ec3afc4a252344130faf5d67839acf7d",
        None,
    ),
    "model-00024-of-00056.safetensors": (
        5402369752,
        "dbaac3e59e127f3c812955a61efa4c18678c662af7a28aa577dd06154b994da1",
        None,
    ),
    "model-00025-of-00056.safetensors": (
        4026532008,
        "59c9f526b9c01369b49d9150ce2e879e488bc55219e2a42d82d1207b6824aa9b",
        None,
    ),
    "model-00026-of-00056.safetensors": (
        5402369760,
        "4225fcbb40d850ae69db1487b1da59e902355441111a2adf032bb75cd116e3e5",
        None,
    ),
    "model-00027-of-00056.safetensors": (
        4026532008,
        "3b069b905c27ce5ac93181a63e0c6415598112213ff45faa483db9d9756a154d",
        None,
    ),
    "model-00028-of-00056.safetensors": (
        5402369760,
        "842a4c13f6c018a1231183fc8b5f7bf518b439459d06979b5fa640aacb9c3619",
        None,
    ),
    "model-00029-of-00056.safetensors": (
        4026532008,
        "fa87cf6d7723006be8b47f0d7129f1e8c2dec1eeb03c36c084e49f52a0ea3dbd",
        None,
    ),
    "model-00030-of-00056.safetensors": (
        5402369760,
        "29e8aeecd38992fe482b57a9b5e1099bb3676279f2fd6100ebb15d549c824f9b",
        None,
    ),
    "model-00031-of-00056.safetensors": (
        4026532008,
        "0c80a81a4184ee5b05e637268ac1f96d2a790e31ec90cdf140fb3114dcd14b85",
        None,
    ),
    "model-00032-of-00056.safetensors": (
        5402369760,
        "55b408d44f6583a16061ff7d52b5296d2a19415b8504080d44348cedc1a087ab",
        None,
    ),
    "model-00033-of-00056.safetensors": (
        4026532008,
        "340d52065570fe0683240aeb62d66acae8d426ef057853c9bcf4d5090c7d9adc",
        None,
    ),
    "model-00034-of-00056.safetensors": (
        5402369760,
        "559aaeea6976a394d645329a411a8bbe32dd466007afddeb20e5bf8c9c741d6a",
        None,
    ),
    "model-00035-of-00056.safetensors": (
        4026532008,
        "705ad218c17f671ff606ea71215944862bd3721b37ced6aa79a763c736215651",
        None,
    ),
    "model-00036-of-00056.safetensors": (
        5402369760,
        "922362399192dc803f80433798e12a70a3d4cdad1833c15063f2da1c694be8c3",
        None,
    ),
    "model-00037-of-00056.safetensors": (
        4026532008,
        "2e1ec2766ea1036bfaebc1fe481f0ffae93764755faab2e54b2a27c18d83af26",
        None,
    ),
    "model-00038-of-00056.safetensors": (
        5402369760,
        "1c438eb9803eec34703d986a1dddcf5f62bb20e403d6c0bbb8baa419582f1e89",
        None,
    ),
    "model-00039-of-00056.safetensors": (
        4026532008,
        "9578bef1616d3b85a9c02490c46d554a2a8f91296020e7ef6ae8a2b5628caaa3",
        None,
    ),
    "model-00040-of-00056.safetensors": (
        5101428080,
        "e7aa79980cf665bf1731f78aebb99bdb74d3e568cb5dbedf09131da894733b3f",
        None,
    ),
    "model-00041-of-00056.safetensors": (
        4026532008,
        "909ea9a73afcd9e64616ff985f67658614b1e2c14df1915e2319d4b99d459bb4",
        None,
    ),
    "model-00042-of-00056.safetensors": (
        5402369736,
        "291d8487a6ae9e3d534eb03c1acb82fa4aed7a1f0c90b599bfedb4b1487e0bc0",
        None,
    ),
    "model-00043-of-00056.safetensors": (
        4026532000,
        "aac68d1c7fc12af599008597176d1e74f3d38eea28c4c5e9dc47dd298caf1e3b",
        None,
    ),
    "model-00044-of-00056.safetensors": (
        5402369728,
        "ce1c4eca9ce27f9fcd4e6a58b3da8ccecbb5ad624bfd83c7975e7f92f0b4f3c5",
        None,
    ),
    "model-00045-of-00056.safetensors": (
        4026532000,
        "c4cef726656c45fda98f9c18b9ce19b51086effb62edb12ef9811700ce7e5768",
        None,
    ),
    "model-00046-of-00056.safetensors": (
        5402369728,
        "e946c1155fa3472a1dc0377ce68a9f09fa49de5e528d1fc1459f4e4bb6470a84",
        None,
    ),
    "model-00047-of-00056.safetensors": (
        4026532000,
        "8be7ac3f4017b429edcad4c080879613d58943c5176a03c92434e17e47ead45a",
        None,
    ),
    "model-00048-of-00056.safetensors": (
        5402369728,
        "b840fe2883f4583556a7aac6a6b16fe1d52ed9b6f36461d8597ff63be1dff847",
        None,
    ),
    "model-00049-of-00056.safetensors": (
        4026532000,
        "b210bf7574c4883e16b41b891b49ef6bc305409ba2fc7d01f3f0cc9f3eac89ec",
        None,
    ),
    "model-00050-of-00056.safetensors": (
        5402369728,
        "9afcbee23b16384ad6d1ae9d519db92131458893d90e05567b3a833802f48ab4",
        None,
    ),
    "model-00051-of-00056.safetensors": (
        4026532000,
        "2f85fef225841a27cdb4e87c91ca75f3f45d484517a81d802b80352e968d6e14",
        None,
    ),
    "model-00052-of-00056.safetensors": (
        5402369728,
        "466587311db795b7973e21e8d5d10de577684131f43a96044029ad1265f721cf",
        None,
    ),
    "model-00053-of-00056.safetensors": (
        4026532000,
        "fbf25ce5f7645d38973e2864fe5bbeff9f3b24820c9d31a76ef001118b752319",
        None,
    ),
    "model-00054-of-00056.safetensors": (
        5402369728,
        "3a1248fbeac5bbf4dacd3123cc61f3fab304593ce850b1f15ce529d6d2965c14",
        None,
    ),
    "model-00055-of-00056.safetensors": (
        4026532000,
        "207ef78a4f7d02ac12e3118e4f5d904c6c5f6f71bab2cbd03869b88bd6cf1db7",
        None,
    ),
    "model-00056-of-00056.safetensors": (
        4062184944,
        "4856ab89d1ff887442e676c3d1ec0438da0d5602c38a37ac72b1a8867273f326",
        None,
    ),
    "model.safetensors.index.json": (71361, None, "f37c552bcedbba91a4efedd251908fb11b9e2259"),
}


def digest(path: Path, sha1_blob: bool) -> str:
    if sha1_blob:
        data = path.read_bytes()
        return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path, size: int, sha: str | None, oid: str | None, size_only: bool) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    return True if size_only else digest(path, sha is None) == (sha or oid)


def download(url: str, path: Path, size: int) -> None:
    part = path.with_name(path.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:
            have = 0
        with open(part, "ab" if have else "wb") as f:
            while True:
                chunk = r.read(1 << 24)
                if not chunk:
                    break
                f.write(chunk)
    if part.stat().st_size != size:
        raise OSError("short download")
    part.replace(path)


def main() -> int:
    flags = {"--verify-only", "--size-only"}
    args = [a for a in sys.argv[1:] if a not in flags]
    verify_only = "--verify-only" in sys.argv[1:]
    size_only = "--size-only" in sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        return 2
    root = Path(args[0]) / PREFIX
    rc = 0
    for name, (size, sha, oid) in FILES.items():
        p = root / name
        if verify(p, size, sha, oid, size_only):
            print(f"ok      {name}")
            continue
        if verify_only:
            print(f"MISSING-OR-WRONG {name}")
            rc = 5
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{PREFIX}{name}"
        try:
            download(url, p, size)
        except Exception as exc:  # noqa: BLE001
            print(f"download failed {name}: {type(exc).__name__}")
            return 6
        if verify(p, size, sha, oid, size_only):
            print(f"fetched {name}")
        else:
            print(f"HASH MISMATCH {name}")
            p.unlink(missing_ok=True)
            rc = 5
    return rc


if __name__ == "__main__":
    sys.exit(main())
