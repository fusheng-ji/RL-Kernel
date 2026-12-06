# H100 round 3 (final adapter code): must-hold items

all_must_hold: **True**

| Item | Holds |
| --- | --- |
| S1 fixture load: weights verified, sha256 c407f1df, 3 GDN + 1 attention | yes |
| S2 unpatched _C build: rc 0, host -std=c++20, no -std=c++17 | yes |
| S2 _C available | yes |
| S2 tests: no failure or error | yes |
| S3 check-sglang stdout is pure JSON (overlay and image) | yes |
| S3 check-sglang overlay: rc 0, matches the pin 8a300d05 | yes |
| S3 check-sglang image SGLang: rc 1, digest 17e5b35b, refused | yes |
| tp1-partial: pass | yes |
| tp1-partial: readback clean on every rank | yes |
| tp1-partial: 48 forwards per rank | yes |
| tp1-partial: implementations as round 2 | yes |
| tp1-partial: sites per rank as round 2 | yes |
| tp1-partial: batch_repeat 64/64 bitwise | yes |
| tp1-partial: TritonAttnBackend on every rank | yes |
| tp1-partial: run.json records the fixture (c407f1df, 3 GDN + 1 attention) | yes |
| tp1-partial: fixture weights verified before the engine | yes |
| tp2-partial: pass | yes |
| tp2-partial: readback clean on every rank | yes |
| tp2-partial: 48 forwards per rank | yes |
| tp2-partial: implementations as round 2 | yes |
| tp2-partial: sites per rank as round 2 | yes |
| tp2-partial: batch_repeat 64/64 bitwise | yes |
| tp2-partial: TritonAttnBackend on every rank | yes |
| tp2-partial: capture identical across ranks | yes |
| tp2-partial: run.json records the fixture (c407f1df, 3 GDN + 1 attention) | yes |

Compared with round 2 (timing excluded):

- tp1-partial: 117 values equal, 0 differ
- tp2-partial: 215 values equal, 0 differ
