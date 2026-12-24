# Strict v4 gradients after the two fixes

First update, trained on one saved rollout (1,020,080 tokens, 0 mismatched before and after the fixes).

| Arm | Build | Gradient norm | v4 / native | Cosine with native |
|---|---|---:|---:|---:|
| native | | 0.00838 | | |
| strict v4, as in the live run | `9338dd182` | 0.1181 | 14.1× | 0.16 |
| strict v4, both fixes | `f26c89b5a` | 0.00902 | 1.08× | 0.905 |

The replay builds add gradient logging to these commits. They do not change the training code.

## Rounding test for the remaining difference

One micro-batch of 142 causes most of the 2 to 5× difference left in layers 0 to 31. Each arm trains 32 copies of it. One copy is unchanged; in the other 31, single-ulp BF16 changes are added to the attention and MLP outputs (1 in 16 elements for 15 copies, 1 in 7 for 16). Both arms use the experts recorded in the rollout. The size is the geometric mean over layers 0 to 35 of the gradient norm at the attention input.

| Micro-batch | Arm | Unchanged copy | Median of changed copies | Range of changed copies | Mean abs logp change |
|---|---|---:|---:|---:|---:|
| the dominant one | native | 7.1 | 9.9 | 6.1 to 287 | 0.012 |
| the dominant one | strict v4 | 146 | 8.9 | 6.1 to 78 | 0.020 |
| its partner in the same step | native | 15.7 | 9.9 | 7.3 to 58 | 0.010 |
| its partner in the same step | strict v4 | 6.8 | 9.4 | 6.8 to 58 | 0.017 |

- For the dominant micro-batch, v4's unchanged copy lies inside native's range and the medians differ by 0.91×.
- **One check of the rule written before the run fails.** It asked for logp changes within 1.5× between the arms; they differ by 1.6×. By that rule this is not a formal pass.
- For the partner, v4's unchanged copy lies just below native's range (7.3).
- An earlier v4 half was discarded: it let v4 choose new experts under the added changes, which native cannot do.
- The same-input comparison of v4 and native gradients covers 18 of 93 layers. They agree within 1% there.
