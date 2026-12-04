#!/bin/bash
# Scan a results tree for things that must not be pushed. Prints hits; fix them by hand
# (or rerun sanitize), then scan again until it prints LEAK_SCAN_CLEAN.
D="${1:?results dir}"
P='(/home/|/data/|/scratch|/lustre|/gpfs|/raid|/mnt/|/net/|@[A-Za-z0-9-]+\.[a-z]{2,}|\b([0-9]{1,3}\.){3}[0-9]{1,3}\b|[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]|GPU-[0-9a-f]{8}|\buid=|\bgid=|SLURM_|slurm|\bjob[ _-]?id|\bpartition\b)'
if grep -rInE "$P" "$D" --exclude-dir=.git; then echo "LEAK_SCAN_HITS (review each)"; exit 1; fi
echo LEAK_SCAN_CLEAN
