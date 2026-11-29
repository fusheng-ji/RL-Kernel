# H100 results: #867 DeepSeek-V4.1 single-GPU check (handoff `78eebed33`, code `640f6574f`)

Data only; the conclusions are the owner session's. **Not started.** No GPU step ran, and nothing of #867 was cloned, built or downloaded.

## Why
- Q0 reuses the RL-Kernel env of the #635 round (`<E2E>/envs/rlk`). That round stopped at its S0 glibc check: glibc 2.35 on the login node and both GPU nodes (Ubuntu 22.04.5), and no singularity or apptainer (`handoff/h100-pr635-dsv4-cuda-results-20261129`, `not-green-attempts/S0-glibc-2.35-no-singularity/preflight.txt`). So the env does not exist (`not-green-attempts/Q0-not-started-no-rlk-env/REASON.txt`).
- The env line of the #635 round (`rlkernel env ok ...`) does not exist either.

## Head check (`git ls-remote`, 2026-11-29 14:05Z)
- `handoff/h100-pr867-dsv41-cuda-20261129` is at `78eebed3323acd2b40cf2360931309043a9af93b`; its parent is `640f6574fc87b5c08e756884e9830a3dc74c1d49`, the code this README names.
- **Upstream `refs/pull/867/head` is now `befbe9e158dcda0e142b41797441eac9eeca3a2f`**: 3 commits on top of `640f6574f` (6 files, +248 / −227):
  - `0890957c` feat(verl): engine provider for DSv4 / DSv4.1 (RL-Align/verl boundary);
  - `4b501c44` docs(dsv41): the verl engine provider boundary and its toy validation;
  - `befbe9e1` chore: stop tracking CLAUDE.md.
- Which of the two heads a later round should test is for the owner session to say.

## Steps

| Step | Verdict |
|---|---|
| Q0 tree, build, metadata | not run (no `<E2E>/envs/rlk`) |
| Q1, Q2, Q3 | not run |
