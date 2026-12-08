#!/usr/bin/env bash
# Copy the redaction-safe outputs of T24_OUT into this tree's results directory and scan them.
# usage: bash t24_collect.sh   (after t24_run.sh; then commit -s on the results branch)
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd); source "$D/t24_env.sh"
R=$D/results; rm -rf "$R"; mkdir -p "$R/build" "$R/stages"
cp "$T24_OUT/status.txt" "$T24_OUT/SUMMARY.txt" "$R/" 2>/dev/null
cp "$T24_OUT/build/build-check.txt" "$R/build/" 2>/dev/null
tail -n 60 "$T24_OUT/build/build.log" > "$R/build/build-tail.log" 2>/dev/null
cp "$T24_OUT"/stages/*.log "$T24_OUT"/stages/*.xml "$R/stages/" 2>/dev/null
U=$(id -un); G=$(id -gn); HOSTS=$(hostname -s)
sed_args=(-e "s#$T24_OUT#<T24_OUT>#g" -e "s#$T24_TREE#<TREE>#g" -e "s#$AREAL_BUNDLE#<BUNDLE>#g"
  -e "s#$HOME#<HOME>#g" -e "s#/[^ :;,=\"']*/$U/#<WORK>/#g" -e "s#\b$U\b#<USER>#g" -e "s#\b$G\b#<GROUP>#g"
  -e "s#\b$HOSTS\b#node-a#g" -e "s#\b[0-9]\{1,3\}\(\.[0-9]\{1,3\}\)\{3\}\b#<IP>#g"
  -e "s#GPU-[0-9a-f-]\{36\}#<GPU-UUID>#g" -e "s#\bhostname=\"[^\"]*\"#hostname=\"node-a\"#g")
find "$R" -type f -exec sed -i "${sed_args[@]}" {} +
# Leak scan: user, group, host, home, job ids of this account.
if grep -rIlE "$U|$G|$HOSTS|/home/|/data/|SLURM_JOB" "$R"; then echo "REDACTION CHECK FAILED"; exit 1; fi
echo "REDACTION OK"
