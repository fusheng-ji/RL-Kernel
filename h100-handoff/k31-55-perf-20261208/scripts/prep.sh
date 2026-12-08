#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Stage P0, inside the Miles Kimi-K3.1 image, 1 GPU: tokenizer files at the pinned Hub revision,
# the dapo-math-17k dataset, and the synthetic fixtures (row 54's generator, Miles' MXFP4 packer).
# env: W WORK [LAYERS="4 13"]. Needs network for the two Hugging Face downloads.
set -euo pipefail
: "${W:?}" "${WORK:?}"
THIS=$W/h100-handoff/k31-55-perf-20261208
MILES_SRC=$WORK/src/miles-e48b551
LOG=$WORK/runs/k31-55-p0; mkdir -p $LOG
exec > >(tee -a $LOG/prep.log) 2>&1
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1
[ "$(git -C $MILES_SRC rev-parse HEAD)" = e48b55133a96758c4c3de47a21c4aa14882faa47 ] || { echo "Miles checkout missing or wrong: run M0"; exit 3; }
python3 - "$THIS" "$WORK" <<'PY'
import hashlib, json, os, sys
this, work = sys.argv[1:3]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.isfile(p) else None



exp = json.load(open(os.path.join(this, "reference", "expected_identity.json")))
tok = os.path.join(work, "hf-k31-tokenizer")
for f, h in exp["tokenizer_sha256"].items():
    p = os.path.join(tok, f)
    if sha(p) != h:  # files put there by hand are kept when they match
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(exp["model_repo"], f, revision=exp["model_revision"], local_dir=tok)
    got = sha(p)
    print(f, "ok" if got == h else f"MISMATCH {got}")
    if got != h:
        sys.exit(3)
d = os.path.join(work, "data", "dapo-math-17k")
jl = os.path.join(d, "dapo-math-17k.jsonl")
if not os.path.isfile(jl):
    from huggingface_hub import snapshot_download
    snapshot_download(exp["dataset_repo"], repo_type="dataset", local_dir=d)
got = sha(jl)
print("dapo-math-17k.jsonl", got, "equal to B200" if got == exp["dataset_sha256_b200"] else "DIFFERS from B200 (reported)")
PY
cd $W
export PYTHONPATH=$W:$MILES_SRC
for L in ${LAYERS:-4 13}; do
  OUT=$WORK/fixtures/k31-${L}l-896e
  if [ -f $OUT/fixture_manifest.json ]; then echo "fixture $L exists"; continue; fi
  date
  python3 -m rl_engine.validation.kimi_k31.hf_fixture --layers $L --tokenizer-dir $WORK/hf-k31-tokenizer --out $OUT > $LOG/fixture-${L}l.log 2>&1
  python3 - $OUT/fixture_manifest.json $THIS/reference/expected_identity.json $L <<'PY'
import json, sys
m, e, L = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
b = e["fixture_b200"][L]
print(f"fixture {L}L: keyset", "ok" if m["keyset_sha256"] == b["keyset_sha256"] else "MISMATCH",
      "| weights", "equal to B200" if m["weights_sha256"] == b["weights_sha256"] else "differ from B200 (reported)")
sys.exit(0 if m["keyset_sha256"] == b["keyset_sha256"] else 3)
PY
done
date; echo P0_DONE
