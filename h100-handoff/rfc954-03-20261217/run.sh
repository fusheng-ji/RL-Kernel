#!/usr/bin/env bash
# H100 run of the RFC #954 row 03 framework gate. Usage: run.sh <RLK> <WORK> [step]
#   step: build (CPU, network), gate (1 H100, inside an allocation) or all (default).
set -euo pipefail
RLK=$(realpath "$1")
mkdir -p "$2"
WORK=$(realpath "$2")
STEP=${3:-all}
MANIFEST=sha256:a28bef767e066aae285f9f09d9e7fa49d6d8566de906aea2208a35a75d67e373
CKPT=Qwen/Qwen3.8-27B
REV=37561816e66b5b9153b1b64c10968c18c1e6f4a0
TOOLS=$RLK/tools/validation/qwen3_8_framework_gate

build() {
  mkdir -p "$WORK/meta"
  # Non-weight files only: config, tokenizer and processor.
  hf download "$CKPT" chat_template.jinja config.json crc32.txt generation_config.json merges.txt \
    preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json \
    vocab.json --revision "$REV" --local-dir "$WORK/meta"
  rm -rf "$WORK/meta/.cache"
  if [ ! -f "$WORK/vime.sqsh" ]; then
    # SCRATCH may name a node-local disk; unpacking there is faster than on a shared one.
    img=$(mktemp -d "${SCRATCH:-$WORK}/img.XXXXXX")
    trap 'rm -rf "$img"' EXIT
    python3 -I "$TOOLS/unpack_image.py" "$MANIFEST" "$img"
    mksquashfs "$img/rootfs" "$WORK/vime.sqsh.partial" -noappend -all-root -comp zstd \
      -Xcompression-level 3 -no-progress >/dev/null
    mv "$WORK/vime.sqsh.partial" "$WORK/vime.sqsh"
  fi
  ls -l "$WORK/vime.sqsh"
}

gate() {
  mkdir -p "$WORK/out"
  srun -n1 --gres=gpu:1 --container-image="$WORK/vime.sqsh" \
    --container-mounts="$RLK:/rlk,$WORK:/work" --container-workdir=/tmp --no-container-mount-home \
    bash /rlk/tools/validation/qwen3_8_framework_gate/run_gate.sh /work/meta /work/out
}

case $STEP in
  build) build ;;
  gate) gate ;;
  all) build && gate ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
