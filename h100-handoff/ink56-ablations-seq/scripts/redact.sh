#!/bin/bash
# Redact a copied results directory in place, then scan it for leftovers.
#   W=<W> PY=<PY> WORK=<WORK> bash <THIS_DIR>/scripts/redact.sh <copied results dir>
# Run it on the COPY that goes into the results branch, never on the originals.
# Exit 0 = no leftover found; exit 1 = hits printed, fix them by hand and rerun.
set -uo pipefail
DIR=${1:?results dir}
: "${W:?}" "${PY:?}" "${WORK:?}"
PREFIX=$("$PY" -c 'import sys; print(sys.prefix)')
HOST=$(hostname -s 2>/dev/null || hostname)
USER_NAME=$(id -un)
# Longest first, so <WORK> inside <W> does not split a path.
pairs=("$W|<W>" "$WORK|<WORK>" "$PREFIX|<ENV>" "$HOME|<HOME>" "$HOST|node-a" "$USER_NAME|<USER>")
mapfile -t files < <(find "$DIR" -type f \( -name '*.txt' -o -name '*.log' -o -name '*.json' -o -name '*.md' \))
for pair in "${pairs[@]}"; do
  from=${pair%%|*} to=${pair#*|}
  [ -n "$from" ] || continue
  for f in "${files[@]}"; do
    FROM="$from" TO="$to" "$PY" - "$f" <<'EOF'
import os, sys
p = sys.argv[1]
s = open(p, encoding="utf-8", errors="surrogateescape").read()
t = s.replace(os.environ["FROM"], os.environ["TO"])
if t != s:
    open(p, "w", encoding="utf-8", errors="surrogateescape").write(t)
EOF
  done
done
# Leftover scan: absolute home/data paths, IPv4, email, GPU UUID, PCI bus id, uid/gid.
hits=$(grep -rnIE \
  -e '/home/|/data/|/scratch/|/lustre/|/gpfs/' \
  -e '\b([0-9]{1,3}\.){3}[0-9]{1,3}\b' \
  -e '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}' \
  -e 'GPU-[0-9a-f]{8}-' \
  -e '\b[0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9]\b' \
  -e 'uid_[0-9]+|st_uid|st_gid|/run/user/[0-9]+|/tmp/[a-z]+-[0-9]{3,}' \
  -e 'SLURM_|slurm-|srun|sbatch' \
  "$DIR")
if [ -n "$hits" ]; then
  echo "$hits"
  echo "REDACTION: hits above, fix and rerun"
  exit 1
fi
echo "REDACTION OK"
