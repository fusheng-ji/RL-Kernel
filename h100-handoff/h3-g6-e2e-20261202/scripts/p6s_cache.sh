#!/bin/bash
# P6s step 2 (any node; no GPU, no internet): a Hugging Face Hub cache that holds MiniMaxAI/MiniMax-H3 as symlinks
# to the H3 files this cluster already has, so SGLang loads the model by its Hub id offline and nothing is
# downloaded. This is how the arm ran on B200.
# usage: H3CKPT=<H3CKPT> FL2VA=<CKPT>/FL2VA DEST=<WORK>/sglang-hf bash p6s_cache.sh > <WORK>/P6s-cache.log 2>&1
# Layout (as the B200 cache): the snapshot root is the base H3 checkpoint (Diffusers layout); its FL2VA/ is the
# FL2VA variant, which SGLang loads with --model-variant fl2va; the FL2VA entries it does not have (processor,
# text encoder, tokenizer) point to the base checkpoint's.
set -euo pipefail
: "${H3CKPT:?}" "${FL2VA:?}" "${DEST:?}"
REV=12253298adb81e36757eabebb81d2ba1c0cc70cc   # the snapshot name the B200 cache used
for f in "$H3CKPT/model_index.json" "$H3CKPT/transformer" "$FL2VA/model_index.json" "$FL2VA/transformer"; do
  [[ -e $f ]] || { echo "missing: $f"; exit 3; }
done
[[ -e $DEST ]] && { echo "$DEST exists: use a new DEST"; exit 2; }
M=$DEST/hub/models--MiniMaxAI--MiniMax-H3
S=$M/snapshots/$REV
mkdir -p "$S/FL2VA" "$M/refs"
printf '%s' "$REV" > "$M/refs/main"
H3CKPT=$(realpath "$H3CKPT"); FL2VA=$(realpath "$FL2VA")
for e in "$H3CKPT"/*; do [[ $(basename "$e") == FL2VA ]] || ln -s "$e" "$S/$(basename "$e")"; done
for e in "$FL2VA"/*; do ln -s "$e" "$S/FL2VA/$(basename "$e")"; done
for e in processor text_encoder tokenizer; do
  [[ -e $S/FL2VA/$e ]] || { [[ -e $S/$e ]] && ln -s "$H3CKPT/$e" "$S/FL2VA/$e"; }
done
echo "snapshot root:"; ls -l "$S" | sed 's|-> .*/|-> .../|'
echo "FL2VA:"; ls -l "$S/FL2VA" | sed 's|-> .*/|-> .../|'
broken=$(find -L "$S" -maxdepth 2 -type l | wc -l)
[[ $broken == 0 ]] || { echo "broken links: $broken"; exit 3; }
echo "P6S_CACHE_OK HF_HOME=$DEST"
