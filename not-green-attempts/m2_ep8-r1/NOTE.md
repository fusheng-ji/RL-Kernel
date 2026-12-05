# Note on M2 (`m2_ep8-r1`)

训练门槛全过（`pass_bitwise_equal_native`、`bound16_ok`、`bound_real_ok`、`bound16_finite` 都是 True）；`parity_bitwise False` 是 `bc351bbec` 的 parity 工具固定用 reference backend 的 bug，后面的版本修了，会用 M2p 重新判定。

(The training gates all passed: `pass_bitwise_equal_native`, `bound16_ok`, `bound_real_ok` and `bound16_finite` are True.
`parity_bitwise False` comes from a bug in `bc351bbec`'s parity tool, which always used the reference attention / MoE
backend whatever `ARITH` was; later versions fix it, and M2p will re-judge this run from its `bound16` dump. The run
directory here is unchanged.)
