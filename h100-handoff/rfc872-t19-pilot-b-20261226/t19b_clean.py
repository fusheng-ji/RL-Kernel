"""Delete a run's evaluated checkpoints, except every 50th update and the last.

Only after all shards ended and only when every benchmark of every checkpoint has its file.
eval_heldout can delete as it goes, but each shard lists the checkpoints when it starts: one that
starts after another has deleted divides a shorter list, and checkpoints are left out.

usage: python t19b_clean.py RUN_DIR PROTOCOL
"""

import shutil
import sys
from pathlib import Path

from rl_engine.integrations.orchestrators.areal.experiments.outcome import eval_heldout as E


def main() -> int:
    run, view = Path(sys.argv[1]), E.load_view(Path(sys.argv[2]))
    checkpoints = E.find_checkpoints(run / "launch" / "fileroot")
    missing = [
        f"{bench.id}/{checkpoint.label}"
        for checkpoint in checkpoints
        if checkpoint.updates % view.cadence == 0
        for bench in view.benchmarks
        if not E.result_path(run, bench.id, checkpoint).is_file()
    ]
    if missing or not checkpoints:
        print(f"nothing deleted: {len(missing)} result files missing {missing[:3]}")
        return 0
    last, gone = checkpoints[-1].updates, 0
    for checkpoint in checkpoints:
        if checkpoint.updates % view.cadence == 0 and not E.keep_checkpoint(
            checkpoint.updates, last, view.checkpoint_keep_every
        ):
            shutil.rmtree(checkpoint.path)
            gone += 1
    print(f"deleted {gone} of {len(checkpoints)} checkpoints")
    return 0


if __name__ == "__main__":
    sys.exit(main())
