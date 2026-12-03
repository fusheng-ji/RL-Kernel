#!/bin/bash
# Round 2, step S (a login or CPU node with internet; no GPU): ffmpeg and ffprobe for P6s. Round 1's P6s-3 server
# stopped at start: SGLang's MiniMax H3 pipeline requires both executables on PATH (shutil.which) and this cluster
# has neither. gen_bench.sbatch puts $SGLANG_BIN first on PATH for the sglang arm, so this puts a pinned
# conda-forge ffmpeg (7.1.1, the GPL build gpl_hbbdf940_911: SGLang encodes with libx264) in its own prefix
# inside the P6s environment and links the two executables into its bin/. Nothing else changes: not <E>, not
# the conda base, not the image, not the user site.
# usage: CONDA=<a conda executable> SGL=<the P6s environment, e.g. <WORK>/sglang-0.5.21> bash r2_ffmpeg.sh \
#          > <WORK>/R2-ffmpeg.log 2>&1
set -euo pipefail
: "${CONDA:?}" "${SGL:?}"
[[ -x $SGL/bin/python && -e $SGL/freeze.txt ]] || { echo "not the P6s environment: $SGL"; exit 2; }
P=$SGL/ffmpeg
[[ -e $P ]] && { echo "$P exists"; exit 2; }
for x in ffmpeg ffprobe; do [[ -e $SGL/bin/$x ]] && { echo "$SGL/bin/$x exists"; exit 2; }; done
export CONDA_PKGS_DIRS=$SGL/.ffmpeg-pkgs PYTHONNOUSERSITE=1
"$CONDA" create -y -q -p "$P" -c conda-forge --override-channels "ffmpeg=7.1.1=gpl_hbbdf940_911"
rm -rf "$CONDA_PKGS_DIRS"
"$CONDA" list -p "$P" '^(ffmpeg|x264)$'
ln -s "$P/bin/ffmpeg" "$SGL/bin/ffmpeg"
ln -s "$P/bin/ffprobe" "$SGL/bin/ffprobe"
T=$(mktemp -d)
env -i PATH="$SGL/bin:/usr/bin:/bin" bash -c "
  which ffmpeg ffprobe | sed 's|.*/bin/|<SGL>/bin/|'
  ffmpeg -hide_banner -version | head -1
  ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc=size=384x256:rate=24 -f lavfi -i sine=f=440:sample_rate=32000 \
    -t 1 -c:v libx264 -pix_fmt yuv420p -c:a aac $T/t.mp4
  ffprobe -v error -show_entries stream=codec_name -of csv=p=0 $T/t.mp4"
rm -rf "$T"
echo "P6S_FFMPEG_OK"
