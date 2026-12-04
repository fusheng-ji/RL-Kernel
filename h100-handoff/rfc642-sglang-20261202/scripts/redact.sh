#!/bin/bash
# Copy a finished round into the results tree with paths and identities replaced, then scan it.
# usage: A=.. B=.. SGL=.. FIX=.. CKPT=.. OUT=.. [WORK=..] redact.sh <job log> <RESULTS_DIR>
#   round 3: C=.. H=.. SGL=.. FIX=.. OUT=.. WORK=.. redact.sh <job log> <RESULTS_DIR>
# Writes <RESULTS_DIR>/{S0,S1,S2,S3,job.log}; tmpwork/ (run dirs, caches, build tree) is not copied.
set -euo pipefail
LOG=$1; DEST=$2
mkdir -p "$DEST"
for s in S0 S1 S2 S3 not-green-attempts; do [ -d "$OUT/$s" ] && cp -r "$OUT/$s" "$DEST/"; done
cp "$LOG" "$DEST/job.log"
[ -f "$OUT/fetch.sha256" ] && cp "$OUT/fetch.sha256" "$DEST/"
# The build log is long and full of paths: keep its last 40 lines only.
[ -f "$DEST/S2/build.log" ] && tail -40 "$DEST/S2/build.log" > "$DEST/S2/build.tail.log" && rm "$DEST/S2/build.log"
SUBS=()
# Round 3 sets C (not A, B, CKPT); unset or empty variables are skipped.
for v in OUT H A B C SGL FIX CKPT; do if [ -n "${!v:-}" ]; then SUBS+=(-e "s#${!v}#<$v>#g"); fi; done
[ -n "${WORK:-}" ] && SUBS+=(-e "s#$WORK#<WORK>#g")
SUBS+=(-e "s#$HOME#<HOME>#g" -e "s#$(hostname -s)#<NODE>#g" -e "s#$(hostname -f 2>/dev/null || hostname)#<NODE>#g"
       -e "s#\b$USER\b#<USER>#g" -e "s#\buid=$(id -u)\b#uid=<UID>#g" -e "s#\bgid=$(id -g)\b#gid=<GID>#g")
[ -n "${SLURM_JOB_ID:-}" ] && SUBS+=(-e "s#$SLURM_JOB_ID#<JOB>#g")
find "$DEST" -type f \( -name '*.txt' -o -name '*.log' -o -name '*.json' -o -name '*.md' -o -name '*.sha256' \) \
  -exec sed -i -E "${SUBS[@]}" -e 's#GPU-[0-9a-f-]{36}#GPU-<UUID>#g' \
     -e 's#[0-9a-fA-F]{8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9]#<PCI>#g' \
     -e 's#\b[0-9]{1,3}(\.[0-9]{1,3}){3}\b#<IP>#g' {} +
# Binary files (everything the sed above does not touch, e.g. PNG) are copied byte for byte by cp.
# Record their sha256 so the committed and pushed bytes can be checked with check_binaries.sh.
(cd "$DEST" && find . -type f ! \( -name '*.txt' -o -name '*.log' -o -name '*.json' -o -name '*.md' \
   -o -name '*.sha256' \) -print0 | sort -z | xargs -0 -r sha256sum) > "$DEST/binaries.sha256"
echo "binary files: $(wc -l < "$DEST/binaries.sha256") (sha256 in binaries.sha256)"
# Leftovers: absolute paths, e-mail addresses, SLURM ids. Every hit must be checked (and fixed) by hand.
grep -rnE '(^|[ "=:(])/(home|data|scratch|lustre|mnt|gpfs|fs|work|tmp|raid|nfs)[/a-zA-Z0-9_.-]*|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|SLURM_[A-Z_]*=[0-9]+' "$DEST" \
  | grep -v 'noreply' > "$DEST/../redaction-leftovers.txt" || true
echo "leftover lines: $(wc -l < "$DEST/../redaction-leftovers.txt") (see redaction-leftovers.txt next to the results dir; do not commit it)"
