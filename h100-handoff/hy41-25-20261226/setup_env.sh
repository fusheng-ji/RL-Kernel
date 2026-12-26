#!/bin/bash
# The environment of the B200 runs. Usage: bash setup_env.sh <ENV>   (needs uv and internet, no GPU)
# Creates <ENV>/venv (vLLM's wheel of commit 0b62ea77d and pinned packages) and <ENV>/ref (the
# Transformers of PR 50903, used by the reference process only). It changes no other environment.
set -euo pipefail
ENV=${1:?new directory for the environment}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ ! -e "$ENV/venv" ] || { echo "$ENV/venv exists"; exit 2; }
mkdir -p "$ENV" && ENV=$(cd "$ENV" && pwd)
export UV_CACHE_DIR=${UV_CACHE_DIR:-$ENV/uv-cache}
uv venv -q --python 3.12 "$ENV/venv"
# --no-deps: the list is complete, so nothing else is resolved or upgraded.
uv pip install -q --python "$ENV/venv/bin/python" --no-deps -r "$HERE/requirements.txt"
PR=aac86b4686cb8d29465a21ff9fb40c3c08b82098
uv pip install -q --python "$ENV/venv/bin/python" --no-deps --target "$ENV/ref" \
  "transformers @ https://github.com/huggingface/transformers/archive/$PR.tar.gz"
"$ENV/venv/bin/python" - <<'PYEOF'
import importlib.metadata as m
print("torch", m.version("torch"), "vllm", m.version("vllm"), "triton", m.version("triton"))
assert m.version("vllm").endswith("g0b62ea77d")
PYEOF
PYTHONPATH="$ENV/ref" "$ENV/venv/bin/python" -c \
  "import transformers.models.hy_v4_flash, transformers as t; print('reference transformers', t.__version__)"
echo "environment ready"
