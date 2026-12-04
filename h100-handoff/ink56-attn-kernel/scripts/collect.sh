#!/bin/bash
# Copy one stage's outputs into the results checkout, redact them, and scan for leftovers.
# usage: WORK=<WORK> THIS=<THIS_DIR> REPO=<REPO> collect.sh <results checkout> <stage> <run dir> <job log>
#   e.g. collect.sh <RESULTS> AK1 <WORK>/runs/ink56-attn/ak1_tests-r1 <WORK>/jobs/exp-<id>.out
# Writes <results checkout>/results/<stage>/ (or not-green-attempts/<stage>-<TAG>/ when NOT_GREEN=1).
# All files here are text (json / log / xml); nothing binary is collected.
set -eu
: "${WORK:?}" "${THIS:?}" "${REPO:?}"
RES=$1; STAGE=$2; RUN=$3; JOBLOG=$4
if [ "${NOT_GREEN:-0}" = 1 ]; then DEST=$RES/not-green-attempts/$STAGE-$(basename "$RUN"); else DEST=$RES/results/$STAGE; fi
mkdir -p "$DEST"
for f in git.txt gpu.txt env.json env.log pytest.log junit.xml bench.json bench.log config_sweep.json config_sweep.log \
         digest_1.json digest_2.json digest_3.json digest_1.log digest_2.log digest_3.log verdict.json; do
  [ -f "$RUN/$f" ] && cp "$RUN/$f" "$DEST/$f"
done
cp "$JOBLOG" "$DEST/job.log"
# Redaction: paths, host names (the GPU node's, from host.txt, and this machine's), user.
HOSTS=$( { cat "$RUN/host.txt" 2>/dev/null; hostname -f 2>/dev/null; hostname; } | awk 'length > 0' \
         | awk '{ print length, $0 }' | sort -rn | cut -d' ' -f2- | uniq)
for f in "$DEST"/*; do
  sed -i -e "s#$(realpath "$WORK")#<WORK>#g" -e "s#$WORK#<WORK>#g" \
         -e "s#$(realpath "$REPO")#<REPO>#g" -e "s#$REPO#<REPO>#g" \
         -e "s#$(realpath "$THIS")#<THIS_DIR>#g" -e "s#$THIS#<THIS_DIR>#g" "$f"
  for h in $HOSTS; do sed -i "s#$h#node-a#g" "$f"; done
  sed -i "s#\b$USER\b#<user>#g" "$f"
done
# Leak scan: anything left here must be removed by hand before committing.
PAT='/home/|/data/|/scratch/|/lustre/|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|\b([0-9]{1,3}\.){3}[0-9]{1,3}\b|\b[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]\b|uid=|gid=|SLURM_JOB|job ?id|exp-[0-9]+|hostname="[^"]*"'
hits=0
for f in "$DEST"/*; do
  # drop the allowed tokens first, so one long line (junit.xml) cannot hide another hit
  found=$(sed -e 's/hostname="node-a"//g' -e 's/127\.0\.0\.1//g' -e 's/0\.0\.0\.0//g' "$f" \
          | grep -n -o -E -i "$PAT" || true)
  if [ -n "$found" ]; then echo "$found" | sed "s#^#$f:#"; hits=1; fi
done
if [ "$hits" = 1 ]; then
  echo "LEAK SCAN: hits above, redact them by hand (write node-a / <WORK> / <user>) and rerun"; exit 1
fi
echo "collected $STAGE -> $DEST (scan clean)"
