#!/bin/bash
# P6s step 1 (a login or CPU node with internet; no GPU needed): a new SGLang 0.5.21 environment for P6's sglang
# arm, in its own directory. Nothing else is touched: not <E>, not the image, not the user site.
# usage: PY312=<a python3.12> DEST=<WORK>/sglang-0.5.21 bash p6s_env.sh > <WORK>/P6s-env.log 2>&1
# The versions are those of the B200 environment the arm was written against: SGLang's own pins (torch 2.13.0,
# sglang-kernel 0.4.7, flashinfer 0.6.18, transformers 5.12.1), plus the three packages that environment had to add
# without dependencies so that SGLang's H3 pipeline imports (Diffusers 0.43.0, cache-dit, gguf).
set -euo pipefail
: "${PY312:?}" "${DEST:?}"
[[ -e $DEST ]] && { echo "$DEST exists: use a new DEST"; exit 2; }
"$PY312" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
"$PY312" -m venv "$DEST"
P="$DEST/bin/python -m pip --no-input --disable-pip-version-check"
export PYTHONNOUSERSITE=1 PIP_CACHE_DIR=$DEST/.pip-cache
$P install torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
$P install "sglang[diffusion]==0.5.21" ninja
$P install --no-deps diffusers==0.43.0 cache-dit==1.5.3 gguf==0.19.0
rm -rf "$PIP_CACHE_DIR"
$P freeze > "$DEST/freeze.txt"
"$DEST/bin/python" - <<'PY'
import importlib.metadata as md
import torch
from sglang.multimodal_gen.runtime.models.dits import minimax_h3  # noqa: F401  (SGLang's H3 DiT imports)

for p in ("sglang", "sglang-kernel", "torch", "diffusers", "transformers", "flashinfer-python", "huggingface-hub"):
    print(p, md.version(p))
print("torch cuda", torch.version.cuda, "H3 DiT module OK")
PY
echo "P6S_ENV_OK $DEST"
