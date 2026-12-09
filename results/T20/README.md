# T20 on H100: notes

The first start (2026-12-09 21:08 CET) stopped before any step because of a bug in our scheduler driver: one line
that reads the handoff checkout's SHA had been deleted, so the pre-start check compared an empty value. That line was
restored (`driver-fix.diff`, one added line, nothing else changed) and T20 was run again at 22:01 CET; the code under
test did not change (HIMG20 `2c20e937e`, W20 `b83bdd64b`, W17 `95039b3eb`). The first start's only output, its STOP
line, is in `not-green/attempt1/` with `REASON.txt`.
