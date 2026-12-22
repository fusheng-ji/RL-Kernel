# Pilot a: matching files written again

`matching-B1-s<seed>.json` compares each seed's B1 run (candidate) with that seed's completed B0
run (reference), key by key, grouped by the protocol's matched controls (`pilot_a/`). They replace
the `matching.json` in the published run directories, which was written before the file recorded
the two runs' trial names (`trials`); a file without them is not counted by the pilot summary
(RL-Align/RL-Kernel#1302).

Written with `python -m rl_engine.integrations.orchestrators.areal.experiments.outcome.matching`
(`--reference`, `--candidate`, `--reference-tree`, `--candidate-tree`, `--allow-revision-key`):

| seed | B0 tree (RL-Kernel) | B1 tree (RL-Kernel) | allowed revision names |
|---|---|---|---|
| 1 | d2b12a2f3 | 29c88d5c6 | git.commit, git.describe, git.tree, tree_id |
| 2 | d2b12a2f3 | 1a9668e80 | git.commit, git.describe, git.tree, tree_id |
| 3 | d2b12a2f3 | db6fa2b55 | git.commit, git.describe, git.tree, tree_id |

The B1 trees reproduce the code fingerprints recorded in the B1 run directories; the data manifest
is the one published with the B0 seed 1 results. Every control matches (`"matched": true`); the
only differences are the allowed revision names listed in each file.
