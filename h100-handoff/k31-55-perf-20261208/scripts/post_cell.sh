#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Post one cell inside the image (task 0, no GPU work): step rows, #992 run manifests and compare,
# #994 report (comparison-check cells), the cell folder in #995's layout, #995 create / create-probe / verify.
# usage: post_cell.sh <run> <snap> <work> <loss> <steps>
set -uo pipefail
RUN=$1; SNAP=$2; WORK=$3; LOSS=$4; STEPS=$5
cd $SNAP; export PYTHONPATH=$SNAP
POST=$RUN/post; CELLDIR=$RUN/cell; mkdir -p $POST
DIGEST="sha256:$(cat $WORK/images/miles-kimi-k31.sqsh.sha256)"
DATASET=$(python3 -c "
import json,shlex
a=shlex.split(json.load(open('$RUN/native/launch.json'))['train_args'])
print(a[a.index('--prompt-data')+1])")
for ARM in native strict; do
  [ -f $RUN/$ARM/rc ] || { echo "$ARM: no rc"; continue; }
  python3 -m tools.validation.kimi_k31_perf_steps --probe $RUN/$ARM/perf --mem $RUN/$ARM/mem \
    --run-id $(basename $RUN)-$ARM --steps $STEPS --out $POST/$ARM-perf.jsonl > $POST/$ARM-perf.log 2>&1
  echo "$ARM perf_steps rc=$?"
  python3 -m tools.validation.kimi_k31_run_manifest --arm-dir $RUN/$ARM --arm $ARM --run-root $RUN \
    --image-digest $DIGEST --dataset $DATASET --out $POST/$ARM-run.json > $POST/$ARM-run.log 2>&1
  echo "$ARM run_manifest rc=$?"
done
SUBST=""; [ "$LOSS" = policy ] && SUBST="--substitute-loss"
python3 -m tools.validation.kimi_k31_comparison_b200 --native $POST/native-run.json --strict $POST/strict-run.json \
  --out $POST/comparison.json $SUBST > $POST/comparison.log 2>&1
echo $? > $POST/comparison.rc; echo "#992 compare rc=$(cat $POST/comparison.rc)"

# the cell folder, laid out as the B200 cells for #995
rm -rf "${CELLDIR:?}"; mkdir -p $CELLDIR
cp $POST/comparison.json $CELLDIR/ 2>/dev/null
for f in env.json revisions.json gpu-inventory.csv; do cp $RUN/$f $CELLDIR/ 2>/dev/null; done
for ARM in native strict; do
  mkdir -p $CELLDIR/$ARM/raw
  cp $POST/$ARM-run.json $CELLDIR/$ARM/run.json 2>/dev/null
  cp $POST/$ARM-perf.jsonl $CELLDIR/$ARM/perf.jsonl 2>/dev/null
  cp $POST/$ARM-perf.jsonl.meta.json $CELLDIR/$ARM/perf.jsonl.meta.json 2>/dev/null
  for f in command.txt runtime.log launch.json; do cp $RUN/$ARM/$f $CELLDIR/$ARM/ 2>/dev/null; done
  cp $RUN/$ARM/perf/*.jsonl $RUN/$ARM/mem/*.jsonl $CELLDIR/$ARM/raw/ 2>/dev/null
done
SCHEMA=$(python3 -c "import json;print(json.load(open('$POST/comparison.json')).get('schema'))" 2>/dev/null)
if [ "$SCHEMA" = kimi-k31.comparison-check.v1 ]; then
  python3 tools/validation/kimi_k31_perf_report.py --conditions $CELLDIR/comparison.json \
    --native $CELLDIR/native/perf.jsonl --strict $CELLDIR/strict/perf.jsonl \
    --out $CELLDIR/performance.json --chart $CELLDIR/performance.png > $POST/perf_report.log 2>&1
  echo $? > $POST/perf_report.rc; echo "#994 perf_report rc=$(cat $POST/perf_report.rc)"
fi
REV=$(cat $RUN/commit.txt)
ARTS=$(cd $CELLDIR && find . -type f ! -name 'bundle-*' | sed 's#^\./##' | sort); A=""; for a in $ARTS; do A="$A --artifact $a"; done
python3 tools/validation/kimi_k31_evidence_bundle.py --root $CELLDIR --manifest $CELLDIR/bundle-full.json \
  create --revision $REV $A > $CELLDIR/bundle-create-refusal.txt 2>&1
echo "exit=$?" >> $CELLDIR/bundle-create-refusal.txt
python3 tools/validation/kimi_k31_evidence_bundle.py --root $CELLDIR --manifest $CELLDIR/bundle-probe.json \
  create-probe --revision $REV $A > $POST/bundle-probe.log 2>&1 && \
python3 tools/validation/kimi_k31_evidence_bundle.py --root $CELLDIR --manifest $CELLDIR/bundle-probe.json \
  verify >> $POST/bundle-probe.log 2>&1
echo $? > $POST/bundle-probe.rc; echo "#995 create-probe + verify rc=$(cat $POST/bundle-probe.rc)"
