#!/bin/bash
# Copy a finished run into the results tree with paths and identities replaced, then scan it.
# usage: W=.. H=.. OUT=.. [WORK=..] [WEIGHTS=..] redact.sh <job log> <RESULTS_DIR>
set -euo pipefail
LOG=$1; DEST=$2
mkdir -p "$DEST"
for s in T0 T1 T2 T3 not-green-attempts; do [ -d "$OUT/$s" ] && cp -r "$OUT/$s" "$DEST/"; done
cp "$LOG" "$DEST/job.log"
SUBS=()
# Both the given path and its realpath (pytest prints the resolved rootdir).
for v in OUT H W WEIGHTS WORK; do
  if [ -n "${!v:-}" ]; then
    SUBS+=(-e "s#$(realpath "${!v}")#<$v>#g" -e "s#${!v}#<$v>#g")
  fi
done
SUBS+=(-e "s#/tmp/rlk-t25-triton-[0-9]*#<TRITON_CACHE>#g" -e "s#/envs/[A-Za-z0-9_.-]+#/envs/<ENV>#g")
SUBS+=(-e "s#$HOME#<HOME>#g" -e "s#$(hostname -s)#<NODE>#g" -e "s#$(hostname -f 2>/dev/null || hostname)#<NODE>#g"
       -e "s#\b$USER\b#<USER>#g" -e "s#\buid=$(id -u)\b#uid=<UID>#g" -e "s#\bgid=$(id -g)\b#gid=<GID>#g")
[ -n "${SLURM_JOB_ID:-}" ] && SUBS+=(-e "s#$SLURM_JOB_ID#<JOB>#g")
find "$DEST" -type f \( -name '*.txt' -o -name '*.log' -o -name '*.json' -o -name '*.md' \) \
  -exec sed -i -E "${SUBS[@]}" -e 's#GPU-[0-9a-f-]{36}#GPU-<UUID>#g' \
     -e 's#[0-9a-fA-F]{8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]#<PCI>#g' \
     -e 's#\b[0-9]{1,3}(\.[0-9]{1,3}){3}\b#<IP>#g' {} +
# Leftovers: absolute paths, e-mail addresses, SLURM ids. Check every hit by hand.
grep -rnE '(^|[ "=:(])/(home|data|scratch|lustre|mnt|gpfs|fs|work|tmp|raid|nfs)[/a-zA-Z0-9_.-]*|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|SLURM_[A-Z_]*=[0-9]+' "$DEST" \
  | grep -v 'noreply' > "$DEST/../redaction-leftovers.txt" || true
echo "leftover lines: $(wc -l < "$DEST/../redaction-leftovers.txt") (see redaction-leftovers.txt next to the results dir; do not commit it)"
