#!/bin/bash
# Round 2, step F (a login or CPU node with internet; no GPU): complete the FA3 kernel's snapshot in the Hub cache
# that P3 (pp-fa3) reads offline. Round 1's P3 stopped before step 1: diffusers loads FA3 from the Hub repo
# kernels-community/flash-attn3 (repo type "kernel", version 1 = branch v1 = commit 7cb368cf...); online, the kernels
# library downloads only the build directory for this system, but offline it first asks huggingface_hub for the
# whole snapshot, which <E>'s huggingface_hub refuses while files are missing (IncompleteSnapshotError: the cache
# held build/ only). This adds the missing files (about 6.8 GB, anonymous download) to the same cache; nothing else
# in it changes.
# usage: PY=<E>/bin/python HF=<the HF_HOME of <WORK>/site.env> bash r2_fa3_cache.sh > <WORK>/R2-fa3-cache.log 2>&1
set -euo pipefail
: "${PY:?}" "${HF:?}"
REPO=kernels-community/flash-attn3
COMMIT=7cb368cf8278b583132eb72cbf312d54586df2e2   # round 1's v1, as P3's log names it
[[ -d $HF/hub ]] || { echo "no hub/ under HF: $HF"; exit 2; }
export HF_HOME=$HF PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1
HF_HUB_OFFLINE=0 "$PY" -I - "$REPO" "$COMMIT" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, commit = sys.argv[1:]
path = snapshot_download(repo, repo_type="kernel", revision="v1")
print("snapshot", path.split("/hub/")[-1])
if not path.endswith("/" + commit):
    sys.exit(f"v1 is no longer {commit}: stop and report (do not run P3)")
PY
HF_HUB_OFFLINE=1 "$PY" -I - "$REPO" "$COMMIT" <<'PY'
import sys
from diffusers.models import attention_dispatch as ad
from kernels import utils as ku
repo, commit = sys.argv[1:]
cfg = ad._HUB_KERNELS_REGISTRY[ad.AttentionBackendName._FLASH_3_VARLEN_HUB]
assert (cfg.repo_id, cfg.version) == (repo, 1), (cfg.repo_id, cfg.version)
# the offline resolution P3's rollout goes through (no GPU needed; the arch check runs in P3 itself)
path = ku.install_kernel(repo, revision=commit)
print("resolved offline", str(path).split("/hub/")[-1])
PY
echo "FA3_CACHE_OK"
