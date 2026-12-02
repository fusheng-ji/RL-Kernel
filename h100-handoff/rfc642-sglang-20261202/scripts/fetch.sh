#!/bin/bash
# Download the pinned Qwen3.6-35B-A3B files the 4-layer slice needs (about 11 GB).
# Run on a login / CPU node with internet, outside the image. Anonymous downloads only.
# usage: fetch.sh <CKPT dir>
set -euo pipefail
C=$1
REV=345d467b117d1fd5eda9b879a5988de9ae5f47a7
mkdir -p "$C"
for f in config.json model.safetensors.index.json generation_config.json tokenizer.json \
         tokenizer_config.json vocab.json merges.txt chat_template.jinja preprocessor_config.json \
         video_preprocessor_config.json model-00001-of-00026.safetensors \
         model-00002-of-00026.safetensors model-00003-of-00026.safetensors \
         model-00026-of-00026.safetensors; do
  [ -s "$C/$f" ] && continue
  curl -sSfL --retry 5 -o "$C/$f.part" "https://huggingface.co/Qwen/Qwen3.6-35B-A3B/resolve/$REV/$f"
  mv "$C/$f.part" "$C/$f"
done
(cd "$C" && sha256sum model*.safetensors* config.json)
