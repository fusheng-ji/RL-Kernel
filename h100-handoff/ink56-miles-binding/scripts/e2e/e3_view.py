#!/usr/bin/env python3
"""Build the directory miles_run_report.py reads, from an H6-layout stage directory.

usage: e3_view.py <stage dir> <view dir> [--readback <dir>]

The collector reads train.log, gpu_mem*.csv and sglang_metrics*.jsonl from one directory and
parses the train.log / nvidia-smi time stamps as UTC. On the H100 nodes those stamps are local
time, while the SGLang scrapes and the strict readback carry epoch seconds ("t"). So the view
links train.log (from run/) and gpu_mem*.csv, and writes copies of the scrapes and of the
readback with "t" moved by the node's UTC offset, so that every source uses one clock.

The offset is measured, not assumed: the last nvidia-smi line of each gpu_mem*.csv (sampled
every 5 s) parsed as UTC, minus the file's modification time, rounded to 15 min
(tz_offset.txt).
"""
import datetime as dt
import glob
import json
import os
import sys


def offset_of(csv_path):
    last = [x for x in open(csv_path) if x.count(", ") >= 2][-1]
    stamp = dt.datetime.strptime(last.split(", ")[0], "%Y/%m/%d %H:%M:%S.%f").replace(
        tzinfo=dt.timezone.utc
    )
    return round((stamp.timestamp() - os.path.getmtime(csv_path)) / 900) * 900


def shift(src, dst, off):
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            if line.strip():
                x = json.loads(line)
                x["t"] += off
                g.write(json.dumps(x) + "\n")


stage, view = sys.argv[1], sys.argv[2]
readback = sys.argv[sys.argv.index("--readback") + 1] if "--readback" in sys.argv else None
os.makedirs(view, exist_ok=True)
csvs = sorted(glob.glob(os.path.join(stage, "gpu_mem*.csv")))
offs = {os.path.basename(p): offset_of(p) for p in csvs}
if len(set(offs.values())) != 1:
    sys.exit(f"gpu_mem files disagree on the UTC offset: {offs}")
off = next(iter(offs.values()))
with open(os.path.join(view, "tz_offset.txt"), "w") as f:
    f.write(f"utc_offset_s {off}\nper_file {json.dumps(offs)}\n")
os.symlink(os.path.join(stage, "run", "train.log"), os.path.join(view, "train.log"))
for p in csvs:
    os.symlink(p, os.path.join(view, os.path.basename(p)))
for p in sorted(glob.glob(os.path.join(stage, "sglang_metrics*.jsonl"))):
    shift(p, os.path.join(view, os.path.basename(p)), off)
if readback:
    out = os.path.join(view, "readback")
    os.makedirs(out, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(readback, "*.jsonl"))):
        shift(p, os.path.join(out, os.path.basename(p)), off)
print(f"view {view}: utc offset {off} s")
