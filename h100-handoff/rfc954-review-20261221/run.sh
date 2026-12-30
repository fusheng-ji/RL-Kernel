#!/usr/bin/env bash
# RFC #954 review follow-up: rerun each row at its new PR head with the run.sh of its earlier H100 round.
# usage: bash run.sh <REPO> <WORK> <OUT> [arm ...]
#   REPO  clone of RL-Kernel that holds every commit below (see README.md)
#   WORK  empty directory for one detached worktree per arm
#   OUT   empty results directory
# Arms: 18 19 20 21 23 22 08 10 11 24 12 14 04 (default: all of them). Row 03 is run separately (README.md).
# Arm 04 needs CKPT=<checkpoint directory> and SQSH=<VIME image squashfs of row 03>. Uses the first visible GPU.
set -u
REPO=$(readlink -f "$1"); WORK=$(mkdir -p "$2" && readlink -f "$2"); OUT=$(mkdir -p "$3" && readlink -f "$3")
shift 3
ARMS=${*:-18 19 20 21 23 22 08 10 11 24 12 14 04}
export PYTHONDONTWRITEBYTECODE=1

head_of() {
  case $1 in
    18) echo d2d86c48b ;; 19) echo 19f5bd894 ;; 20) echo f6393f00a ;; 21) echo 6363640e1 ;;
    23) echo 0d49f788e ;; 22) echo 71edf25ae ;; 08) echo 29caef3b3 ;; 10) echo 4ba5c4117 ;;
    11) echo f904c28ab ;; 24) echo 4759ab0ad ;; 12) echo be4ff9c44 ;; 14) echo 32241ea37 ;;
    04) echo d86904529 ;;
  esac
}
# <handoff commit of the earlier round>:<path of its run.sh>
script_of() {
  local d=h100-handoff
  case $1 in
    18) echo dacdadfe0:$d/rfc954-18-20261214/run.sh ;;
    19) echo 5ff81ee80:$d/rfc954-19-20261214/run.sh ;;
    20) echo 617ed06c3:$d/rfc954-20-20261214/run.sh ;;
    21) echo d08de9259:$d/rfc954-21-20261214/run.sh ;;
    23) echo 38b26770b:$d/rfc954-23-20261215/run.sh ;;
    22) echo 83b3da847:$d/rfc954-22-20261214/run.sh ;;
    08|10|11|24) echo 56e8e31f1:$d/rfc954-10-11-08-24-tip-20261215/run.sh ;;
    12) echo 73ae8e588:$d/rfc954-12-20261215/run.sh ;;
    14) echo fc6a89d9d:$d/rfc954-14-20261217/run.sh ;;
    04) echo 190c7929a:$d/rfc954-04-engine-20261217/run.sh ;;
  esac
}
# rows 08/10/11/24 shared one script; each now runs only its own file, at its own head
file_of() {
  case $1 in
    08) echo tests/ops/embedding/test_embedding_v248320.py ;;
    10) echo tests/ops/gemm/test_det_gemm_qwen38_shapes.py ;;
    11) echo tests/layers/test_qwen38_27b_ffn.py ;;
    24) echo tests/ops/logprob/test_lm_head_selected_logp.py ;;
  esac
}

for arm in $ARMS; do
  echo "######## arm $arm"
  short=$(head_of "$arm")
  [ -n "$short" ] || { echo "unknown arm $arm"; continue; }
  sha=$(git -C "$REPO" rev-parse --verify "$short^{commit}") || { echo "arm $arm: commit $short missing"; continue; }
  wt=$WORK/$arm
  git -C "$REPO" worktree add -q --detach "$wt" "$sha" || { echo "arm $arm: worktree failed"; continue; }
  mkdir -p "$OUT/$arm"
  script=$OUT/$arm/run.sh
  git -C "$REPO" show "$(script_of "$arm")" > "$script" || { echo "arm $arm: script missing"; continue; }
  case $arm in
    08|10|11|24)
      sed -i -e "s/^PIN=.*/PIN=$sha/" -e "/^FILES=/,/py\"\$/c\\FILES=\"$(file_of "$arm")\"" "$script" ;;
    12) sed -i -e "s/^PIN=.*/PIN=$sha/" "$script" ;;
    14)  # its measurement script must sit next to run.sh
      sed -i -e "s/^PIN=.*/PIN=$sha/" "$script"
      git -C "$REPO" show fc6a89d9d:h100-handoff/rfc954-14-20261217/measure.py > "$OUT/$arm/measure.py" ;;
    04)  # the tests moved; name the three files, because the row 01 / 02 tests next to them need all 18 shards
      t=tests/models/qwen3_8
      sed -i -e "s#pytest tests/models/qwen3_5 #pytest $t/test_fixtures.py $t/test_operator_trace.py $t/test_engine_trace.py #" "$script"
      grep -q "pytest $t/test_fixtures.py" "$script" || { echo "arm 04: test path not replaced"; continue; } ;;
  esac
  git -C "$wt" rev-parse HEAD
  if [ "$arm" = 04 ]; then
    mkdir -p "$OUT/$arm/run"
    # these host paths would leak into the container step, where they do not exist
    env -u TMPDIR -u TRITON_CACHE_DIR -u TORCHINDUCTOR_CACHE_DIR -u CUDA_HOME \
      bash "$script" "$wt" "${CKPT:?arm 04 needs CKPT=<checkpoint directory>}" \
      "${SQSH:?arm 04 needs SQSH=<VIME image squashfs>}" "$OUT/$arm/run"
  else
    bash "$script" "$wt" "$OUT/$arm/run"
  fi
  echo "arm $arm script rc=$?"
done
echo "######## all done"
