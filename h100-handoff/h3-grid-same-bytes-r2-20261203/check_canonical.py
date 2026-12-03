"""Does the one-GPU run repeat? Every rank of an h3_parallel_full_model run computes the same
one-GPU (canonical) run first, from the same inputs, in its own process: its outputs, input
gradients and snapshots must be equal on every rank (its weight-gradient digests are of each
rank's own shard, so they are not compared here). Round 1 found 2 to 4 different results per row on
H100, first differing in the token refiner.

    python check_canonical.py <S2 tree dir>     # e.g. results/S2/A2

For every row directory with digests-rank*.json (digest_wrap.py's dumps: run 0 = the one-GPU run,
run 1 = the grid), prints how many distinct one-GPU and grid results the ranks hold (1 and 1 is the
pass) and, if more than one one-GPU result, the first snapshot (in model order) where they part.
"""

import json
import sys
from pathlib import Path


def main(tree: str) -> int:
    ok = True
    for row in sorted(p for p in Path(tree).iterdir() if p.is_dir()):
        dumps = sorted(row.glob("digests-rank*.json"))
        if not dumps:
            continue
        runs = [json.loads(p.read_text()) for p in dumps]
        # leaf_digests are excluded: the one-GPU run reduces each gradient to this rank's shard
        same = ("video", "audio", "input_grads", "snapshots")
        canonical = [json.dumps({k: r[0][k] for k in same}, sort_keys=True) for r in runs]
        grid = [json.dumps({k: r[1][k] for k in ("video", "audio")}, sort_keys=True) for r in runs]
        n_can, n_grid = len(set(canonical)), len(set(grid))
        line = f"{row.name}: ranks {len(runs)}, one-GPU results {n_can}, grid results {n_grid}"
        if n_can > 1:
            first = runs[0][0]["snapshots"]
            other = next(r[0]["snapshots"] for r in runs if r[0]["snapshots"] != first)
            part = next((k for k in first if first[k] != other.get(k)), None)
            line += f", first differing snapshot {part}"
        print(line)
        ok &= n_can == 1 and n_grid == 1
    print("VERDICT", "repeat" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
