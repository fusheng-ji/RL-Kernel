# Other jobs on the same nodes during the four run windows (sacct, read only)

Read on the login node on 2026-11-28: no GPU used, no job submitted. For each node and window, this was run with the node's real name (the labels are those of `sacct/README.md`):

```
sacct -a -X -N <node> -S <start> -E <end> -P -o JobID,User,Start,End,State,AllocCPUS,AllocTRES,NNodes
```

`-a` was allowed: the output lists other users' jobs. The `User` and `JobID` columns were used locally only, to drop our own jobs (`<JOB_O1>` on node-rh and node-rw, `<JOB_O2>` on node-x1 and node-x2). The raw output is not committed. A job counts as overlapping when its own `Start`–`End` interval overlaps the window. sacct also lists jobs that were only pending during the window and started later; those are counted in the last column below and not reported further. Times are sacct local time (UTC+1).

Windows:
- W1: 2026-11-22 04:45–05:37, baseline S3 (38.47 s), node-rh + node-rw.
- W2: 2026-11-23 22:40–22:58, r3-ropefusion (15.20 s), node-rh + node-rw.
- W3: 2026-11-23 23:11–23:24, r3-nodecheck (5.34 s), node-x1 + node-x2.
- W4: 2026-11-23 23:48–00:01, r4-pinned (8.16 s), node-x1 + node-x2.

| Node | Window | Other jobs overlapping | CPUs | GPUs | Memory | Listed by sacct but started after the window |
|---|---|---:|---:|---:|---:|---:|
| node-rh | W1 | 0 | 0 | 0 | 0 | 2 |
| node-rh | W2 | 0 | 0 | 0 | 0 | 3 |
| node-rh | W3 | 0 | 0 | 0 | 0 | 3 |
| node-rh | W4 | 0 | 0 | 0 | 0 | 3 |
| node-rw | W1 | 0 | 0 | 0 | 0 | 1 |
| node-rw | W2 | 0 | 0 | 0 | 0 | 1 |
| node-rw | W3 | 0 | 0 | 0 | 0 | 1 |
| node-rw | W4 | 0 | 0 | 0 | 0 | 1 |
| node-x1 | W1 | 0 | 0 | 0 | 0 | 1 |
| node-x1 | W2 | 0 | 0 | 0 | 0 | 2 |
| node-x1 | W3 | 0 | 0 | 0 | 0 | 2 |
| node-x1 | W4 | 0 | 0 | 0 | 0 | 2 |
| node-x2 | W1 | 0 | 0 | 0 | 0 | 3 |
| node-x2 | W2 | 0 | 0 | 0 | 0 | 4 |
| node-x2 | W3 | 0 | 0 | 0 | 0 | 4 |
| node-x2 | W4 | 0 | 0 | 0 | 0 | 4 |

**Per-job details: none.** No other job overlapped any window on any of the four nodes. Every other job that sacct listed started on 2026-11-24 or later, after the original GPU jobs had ended.

For scale, from `scontrol show node`, read the same day: each of the four nodes has `CPUTot=96`, 4 GPUs and `RealMemory=750000` (MB). On each node, our job held 64 CPUs, 4 GPUs and 725 GB (`sacct/README.md`). Another job could therefore have taken at most 32 CPUs and no GPU on these nodes, and in the four windows none did.

Data only; the conclusion is the owner session's.
