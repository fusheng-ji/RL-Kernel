#!/bin/bash
# usage: procs.sh <out> <node 1|2> <edit arms> <edit shard count: 7 on two nodes, 3 on one>
O=$1; node=$2; EDIT_ARMS=$3; n=$4; R=tools/validation/models/h3_image_ablation.py
run() {  # run <gpu> <name> <runner arguments...>
  g=$1; name=$2; shift 2; s=$(date +%s)
  CUDA_VISIBLE_DEVICES=$g <HOME>/datastorage/venvs/<V>/bin/python $R run --root <HOME>/datastorage/models/MiniMax-H3-Image-8ced6006 "$@" > $O/$name.log 2>&1
  echo "$name exit=$? $(( $(date +%s)-s )) s" >> $O/procs-node$node.txt
}
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 5 > $O/gpu-mem-node$node.csv &
smi=$!
p=""
if [ "$node" = 1 ]; then
  ( run 0 t2i --out $O --fixtures t2i_upscaled --shard 0/1 --chain
    mkdir -p $O/edit-untiled && cp -r $O/texts $O/edit-untiled/
    run 0 edit-untiled --out $O/edit-untiled --fixtures edit_two_refs --arms I16:untiled --shard 0/1 ) &
  p="$!"
  for g in 1 2 3; do
    k=$((g-1)); extra=""; [ $k = 0 ] && extra=--chain
    run $g edit-$k --out $O --fixtures edit_two_refs --arms $EDIT_ARMS --shard $k/$n $extra &
    p="$p $!"
  done
else
  for g in 0 1 2 3; do
    k=$((g+3))
    run $g edit-$k --out $O --fixtures edit_two_refs --arms $EDIT_ARMS --shard $k/$n &
    p="$p $!"
  done
fi
wait $p
kill $smi
