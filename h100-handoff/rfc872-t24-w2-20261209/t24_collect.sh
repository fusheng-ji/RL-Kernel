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
cp "$T24_OUT"/stages/*.env "$R/stages/" 2>/dev/null
U=$(id -un); G=$(id -gn); HOSTS=$(hostname -s)
PRIV_IP='(?<![0-9.])(?:10(?:\.|%2[Ee])[0-9]{1,3}|172(?:\.|%2[Ee])(?:1[6-9]|2[0-9]|3[01])|192(?:\.|%2[Ee])168)(?:(?:\.|%2[Ee])[0-9]{1,3}){2}(?![0-9])'
# Placeholders are <NAME> in text files and &lt;NAME&gt; in the JUnit .xml files (a bare < breaks the XML).
redact() {  # file open close   (open/close are sed replacement text)
  local a=$2 b=$3
  sed -i -e "s#$T24_OUT#${a}T24_OUT${b}#g" -e "s#$T24_TREE#${a}TREE${b}#g" -e "s#$AREAL_BUNDLE#${a}BUNDLE${b}#g" \
    -e "s#$HOME#${a}HOME${b}#g" -e "s#/[^ :;,=\"'<>]*/$U/#${a}WORK${b}/#g" -e "s#\b$U\b#${a}USER${b}#g" \
    -e "s#\b$G\b#${a}GROUP${b}#g" -e "s#\b$HOSTS\b#node-a#g" \
    -e "s#\b[0-9]\{1,3\}\(\.[0-9]\{1,3\}\)\{3\}\b#${a}IP${b}#g" -e "s#GPU-[0-9a-f-]\{36\}#${a}GPU-UUID${b}#g" \
    -e "s#\bhostname=\"[^\"]*\"#hostname=\"node-a\"#g" "$1"
  # Private IPs (10/8, 172.16/12, 192.168/16), also ANSI-wrapped (Ray "[1m10.0.0.2[22m") and URL-encoded (%2E);
  # \b misses those because the IP follows a letter, so anchor on "not after a digit or dot" instead.
  A="${a//\\/}" B="${b//\\/}" perl -pi -e "s/$PRIV_IP/\$ENV{A}ip\$ENV{B}/g" "$1"
}
find "$R" -type f ! -name '*.xml' -print0 | while IFS= read -r -d '' f; do redact "$f" '<' '>'; done
find "$R" -type f -name '*.xml' -print0 | while IFS= read -r -d '' f; do redact "$f" '\&lt;' '\&gt;'; done
for f in "$R"/stages/*.xml; do
  [ -e "$f" ] || continue
  python3 -c 'import sys, xml.etree.ElementTree as E; E.parse(sys.argv[1])' "$f" || { echo "INVALID XML $f"; exit 1; }
done
# Leak scan: user, group, host, home, job ids of this account, private IPs.
if grep -rIlE "$U|$G|$HOSTS|/home/|/data/|SLURM_JOB" "$R" || grep -rIlP "$PRIV_IP" "$R"; then echo "REDACTION CHECK FAILED"; exit 1; fi
echo "REDACTION OK"
