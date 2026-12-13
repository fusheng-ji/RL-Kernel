"""Pre-flight for the row 40 handoff: fail fast, before any download or GPU time.

    HF_TOKEN=<token from your shell> python preflight.py [--pro] [--driver-min 580] <NATIVE_DIR>

Checks (each prints ``PREFLIGHT <name> OK|FAIL <detail>``; every check runs, the exit code is the
first failure in this order):

  10  a host is unreachable: huggingface.co, github.com (code + attention wheels), pypi.org,
      download-r2.pytorch.org (torch wheel). Proxy variables are honoured.
  11  HF_TOKEN is not set in the environment (needed for the gated text encoder unless every
      file of the Mini set is already present and verified under <NATIVE_DIR>/model-root).
  12  the token is set but huggingface.co refuses it for ``google/t5gemma-9b-9b-prefixlm-it``:
      HTTP 401 (bad token) or 403 (the account has not accepted the Gemma licence on that repo).
  13  not enough free disk where <NATIVE_DIR> will live (missing files + 15 GB for the env).
  14  the NVIDIA driver is older than --driver-min (CUDA 13 runtime needs >= 580); only checked
      where ``nvidia-smi`` exists, otherwise a NOTE.
  15  a tool is missing: git, or both uv and pip.

The token is read from the environment only. It is sent in an Authorization header to
huggingface.co for that one repo, never printed, never written to a file.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REF = Path(__file__).resolve().parent.parent / "reference" / "files.json"
GATED = "google/t5gemma-9b-9b-prefixlm-it"
HOSTS = {
    "huggingface.co": "https://huggingface.co/GensPI/Vidu-S3/resolve/7c4b7ba85b3d9fad8e88eb46010ab4bd595ecaf6/model_index.json",  # noqa: E501
    "github.com": "https://github.com/shengshu-ai/Vidu-S3/releases/download/attention-wheels-cu130-cp314-v2/sageattention-2.2.0-cp314-cp314-linux_x86_64.whl",  # noqa: E501
    "pypi.org": "https://pypi.org/simple/uv/",
    "download-r2.pytorch.org": "https://download-r2.pytorch.org/whl/cu130/torch-2.11.0%2Bcu130-cp314-cp314-manylinux_2_28_x86_64.whl",  # noqa: E501
}
results: list[tuple[str, bool, str, int]] = []


def check(name: str, ok: bool, detail: str, code: int) -> None:
    results.append((name, ok, detail, code))
    print(f"PREFLIGHT {name} {'OK' if ok else 'FAIL'} {detail}", flush=True)


def head(url: str, token: str | None = None) -> int:
    req = urllib.request.Request(url, method="HEAD")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except OSError as exc:
        return -1 if "timed out" not in str(exc) else -2


def present_bytes(root: Path) -> tuple[int, int]:
    """(bytes still to download, bytes of the Mini set already present by size)."""
    entries = [e for e in json.loads(REF.read_text()) if e["set"] == "mini"]
    have = sum(
        e["size"]
        for e in entries
        if (root / e["dest"]).is_file() and (root / e["dest"]).stat().st_size == e["size"]
    )
    return sum(e["size"] for e in entries) - have, have


def main() -> int:
    args = sys.argv[1:]
    pro = "--pro" in args
    driver_min = 580
    if "--driver-min" in args:
        driver_min = int(args[args.index("--driver-min") + 1])
        del args[args.index("--driver-min") : args.index("--driver-min") + 2]
    args = [a for a in args if a != "--pro"]
    if len(args) != 1:
        print(__doc__)
        return 2
    native = Path(args[0])
    root = native / "model-root"
    token = os.environ.get("HF_TOKEN") or None

    for host, url in HOSTS.items():
        status = head(url)
        check(
            f"network.{host}",
            200 <= status < 400,
            f"HTTP {status}" if status > 0 else "unreachable",
            10,
        )

    todo, have = present_bytes(root)
    if pro:
        pro_entries = [e for e in json.loads(REF.read_text()) if e["set"] == "pro-avatar"]
        todo += sum(e["size"] for e in pro_entries if not (root / e["dest"]).is_file())
    complete = todo == 0
    if token is None:
        check(
            "hf_token",
            complete,
            "HF_TOKEN not set" + (" (not needed: all files present)" if complete else ""),
            11,
        )
    else:
        status = head(f"https://huggingface.co/{GATED}/resolve/main/config.json", token)
        detail = {
            200: "gated repo readable",
            401: "token rejected (HTTP 401)",
            403: "licence not accepted for this account (HTTP 403)",
        }.get(status, f"HTTP {status}")
        check("hf_token_gated_repo", status == 200, detail, 12 if status in (401, 403) else 10)

    probe = native if native.exists() else native.parent
    probe.mkdir(parents=True, exist_ok=True) if not probe.exists() else None
    free = shutil.disk_usage(probe).free
    need = todo + 15 * 10**9
    check(
        "disk",
        free >= need,
        f"free {free / 1e9:.0f} GB, need {need / 1e9:.0f} GB ({todo / 1e9:.0f} GB to download)",
        13,
    )

    smi = shutil.which("nvidia-smi")
    if smi:
        out = subprocess.run(
            [smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        ver = out.stdout.split("\n")[0].strip() if out.returncode == 0 else ""
        major = int(ver.split(".")[0]) if ver[:1].isdigit() else 0
        check(
            "driver", major >= driver_min, f"driver {ver or 'unknown'} (need >= {driver_min})", 14
        )
    else:
        print(
            "PREFLIGHT driver NOTE no nvidia-smi on this host (run p0 again on the GPU node to check the driver)"  # noqa: E501
        )

    check("tool.git", shutil.which("git") is not None, "", 15)
    check(
        "tool.uv_or_pip",
        bool(shutil.which("uv"))
        or subprocess.run(
            [sys.executable, "-m", "pip", "--version"], capture_output=True
        ).returncode
        == 0,
        "",
        15,
    )

    bad = [code for _, ok, _, code in results if not ok]
    first = min(bad) if bad else 0
    print(f"PREFLIGHT {'PASS' if not bad else 'FAIL'} exit={first}")
    return first


if __name__ == "__main__":
    raise SystemExit(main())
