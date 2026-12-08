#!/bin/bash
# Check that every binary file of a results dir is committed byte for byte, and that PNGs are PNGs.
# usage: check_binaries.sh <results repo> <rev> <dir in the repo, e.g. results/T46r2>
# Run it on the local commit before pushing, and again on the fetched branch after pushing.
set -uo pipefail
REPO=$1; REV=$2; DIR=$3; BAD=0
LIST=$(git -C "$REPO" show "$REV:$DIR/binaries.sha256") || { echo "no $DIR/binaries.sha256 at $REV"; exit 1; }
git -C "$REPO" check-attr -a -- "$DIR/x.png" "$DIR/x.bin" | grep -E 'text|eol|filter' && \
  { echo "STOP: .gitattributes converts files under $DIR"; BAD=1; }
while read -r want path; do
  [ -z "$want" ] && continue
  p=${path#./}
  got=$(git -C "$REPO" show "$REV:$DIR/$p" | sha256sum | cut -d' ' -f1)
  if [ "$got" != "$want" ]; then echo "BAD sha256 $p"; BAD=1; continue; fi
  case "$p" in
    *.png) sig=$(git -C "$REPO" show "$REV:$DIR/$p" | head -c 8 | od -An -tx1 | tr -d ' \n')
           [ "$sig" = 89504e470d0a1a0a ] && echo "OK $p (PNG)" || { echo "BAD PNG signature $p: $sig"; BAD=1; } ;;
    *) echo "OK $p" ;;
  esac
done <<< "$LIST"
[ $BAD = 0 ] && echo "all binary files intact" || { echo "binary check FAILED"; exit 1; }
