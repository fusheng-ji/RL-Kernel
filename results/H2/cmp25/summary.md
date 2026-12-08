| cell | PP | schedule | cuts (mid-block) | eval logp mism | train logp mism | post logp mism | LoRA grads unequal | adapters unequal | sync digests = PP1 | handoffs |
|---|---|---|---|---|---|---|---|---|---|---|
| x2_pp4_l25_mid | 4 | 1f1b | [6, 13, 18] ([6, 13, 18]) | 0/12288 | 0/12288 | 0/12288 | 0 | 0 | True | eval: agreed (24 tensors digested at both ends); train: agreed (44 tensors digested at both ends); post: agreed (24 tensors digested at both ends) |
| x2_pp8_l25_even | 8 | gpipe | [4, 7, 10, 13, 16, 19, 22] ([4, 7, 10, 13, 16, 19, 22]) | 0/12288 | 0/12288 | 0/12288 | 0 | 0 | True | eval: agreed (56 tensors digested at both ends); train: agreed (100 tensors digested at both ends); post: agreed (56 tensors digested at both ends) |
