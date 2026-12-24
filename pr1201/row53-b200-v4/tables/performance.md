| Step 1 | Native | Strict v3 | Strict v4 | v4 / native |
|---|---:|---:|---:|---:|
| Step (s) | 2151.6 | 2428.0 | 19308.6 | 8.97× |
| Rollout (s) | 1389.5 | 1673.5 | 13841.1 | 9.96× |
| Train (s) | 705.5 | 697.3 | 5351.7 | 7.59× |
| Trainer logp, part of train (s) | 241.7 | 239.2 | 1121.4 | 4.64× |
| Tokens / s (whole step) | 470.4 | 414.8 | 52.7 | 0.112× |
| Peak HBM per GPU, both steps (GiB) | 124.4 | 127.3 | 179.1 | +54.7 |
| Trainer allocator peak, both steps (GiB) | 81.7 | 75.9 | 78.7 | -3.0 |
| Peak host RAM per node, both steps (TB) | 1.89 | 1.86 | 1.75 | not comparable (disk offload) |
