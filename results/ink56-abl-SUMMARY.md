# INK-56 ablations-seq on H100 (handoff `4f1973d0c`, code `7e370d714`), TAG r1

Run 2026-12-04/05 on node-a / node-b of the 2 x 4 holder `<JOB_6>` (H100 94 GB, SM90), inside the Miles image (`miles-inkling2-mini.sqsh`, H0 digest `sha256:0a106222...`), one Miles-image step per node holding its 4 GPUs (no `--overlap`), each stage pinned to one GPU of that step, nothing else on that GPU. Card 2 of node-a, 12-04 21:49-22:12 CET.

| Stage | Verdict | Seconds |
|---|---|---|
| A0 | PASS | 65s |
| A1 | PASS | 47s |
| A2 | PASS | 350s |
| A3 | PASS | 91s |
| A4 | PASS | 364s |
| A5 | PASS | 79s |
| A6 | PASS | 389s |
| A7 | PASS | 0s |

Versions (`A0/env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; code_head 7e370d7145a0594053131d3a6b4f0f0d9fc94bbd; code_tree 4c0f2f3f83a90ddb4e603cd814cbde8e989550f7.

A2 (`A2/check.txt`):
```
reference_rerun_bitwise ok
cached_vs_full_mismatches_0 ok 0
all_overlay_probes_covered ok []
same_probe_set_as_b200 ok
INK-44/A7/loop_pass_order/order_0_2_1 status ok measured (B200 measured)
INK-44/A4/loop_pass_count/two_passes status ok rejected: 36 logical visits, reference has 48 (B200 rejected: 36 logical visits, reference has 48)
INK-44/A4/loop_pass_count/two_passes rejected ok
INK-45/A2/loop_message_gate/bypass_attn status ok measured (B200 measured)
INK-45/A2/loop_message_gate/bypass_attn first_drift_visit ok 19 (B200 19)
INK-45/A2/loop_message_gate/bypass_k status ok measured (B200 measured)
INK-45/A2/loop_message_gate/bypass_k first_drift_visit ok 19 (B200 19)
INK-45/A2/loop_message_gate/bypass_v status ok measured (B200 measured)
INK-45/A2/loop_message_gate/bypass_v first_drift_visit ok 19 (B200 19)
INK-45/A2/loop_message_gate/bypass_mlp status ok measured (B200 measured)
INK-45/A2/loop_message_gate/bypass_mlp first_drift_visit ok 19 (B200 19)
INK-45/A2/loop_message_gate/misroute_attn_from_k status ok measured (B200 measured)
INK-45/A2/loop_message_gate/misroute_attn_from_k first_drift_visit ok 19 (B200 19)
INK-46/A7/shared_gradient_order/fold_0_2_1 status ok measured (B200 measured)
INK-46/A4/shared_weight_owner/visit30_runs_layer7 status ok rejected: core visits must share one physical weight owner (B200 rejected: core visits must share one physical weight owner)
INK-46/A4/shared_weight_owner/visit30_runs_layer7 rejected ok
INK-46/A4/shared_weight_owner/visit30_runs_layer7 first_drift_visit ok 30 (B200 30)
INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv status ok measured (B200 measured)
INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 status ok measured (B200 measured)
INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 first_drift_visit ok 19 (B200 19)
INK-48/A6/attention_residual_normalization/skip_value_norm status ok measured (B200 measured)
INK-48/A6/attention_residual_normalization/skip_value_norm first_drift_visit ok 19 (B200 19)
INK-48/A7/attention_residual_order/reverse_sources status ok measured (B200 measured)
INK-48/A7/attention_residual_order/reverse_sources first_drift_visit ok 19 (B200 19)
INK-49/A3/local_global_attention_mask/local_visit_full_window status ok measured (B200 measured)
INK-49/A3/local_global_attention_mask/local_visit_full_window first_drift_visit ok 19 (B200 19)
INK-49/A3/local_global_attention_mask/full_visit_local_window status ok measured (B200 measured)
INK-49/A3/local_global_attention_mask/full_visit_local_window first_drift_visit ok 29 (B200 29)
INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias status ok measured (B200 measured)
INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias first_drift_visit ok 19 (B200 19)
INK-49/A1/relative_bias_and_log_scaling/no_log_scaling status ok measured (B200 measured)
INK-49/A1/relative_bias_and_log_scaling/no_attention_sink status ok measured (B200 measured)
INK-49/A1/relative_bias_and_log_scaling/no_attention_sink first_drift_visit ok 19 (B200 19)
INK-50/A3/short_conv_sequence_boundary/history_crosses_documents status ok measured (B200 measured)
INK-50/A3/short_conv_sequence_boundary/history_crosses_documents first_drift_visit ok 19 (B200 19)
INK-50/A3/short_conv_sequence_boundary/reversed_taps_k status ok measured (B200 measured)
INK-50/A3/short_conv_sequence_boundary/reversed_taps_k first_drift_visit ok 19 (B200 19)
INK-51/A6/top8_router_weight_policy/bias_in_weights status ok measured (B200 measured)
INK-51/A6/top8_router_weight_policy/bias_in_weights first_drift_visit ok 19 (B200 19)
INK-51/A6/top8_router_weight_policy/reverse_tie_break status ok measured (B200 measured)
INK-51/A6/top8_router_weight_policy/wrong_scale status ok measured (B200 measured)
INK-51/A6/top8_router_weight_policy/wrong_scale first_drift_visit ok 19 (B200 19)
INK-52/A6/low_bit_precision/int8_symmetric_attention_linears status ok measured (B200 measured)
INK-52/A6/low_bit_precision/int8_symmetric_attention_linears first_drift_visit ok 19 (B200 19)
INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears status ok measured (B200 measured)
INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears first_drift_visit ok 19 (B200 19)
INK-53/A6/logit_softcap_padding/include_padding status ok measured (B200 measured)
INK-53/A6/logit_softcap_padding/omit_softcap status ok measured (B200 measured)
INK-53/A4/tp_ep_cp_ownership/ep_owner_swap status ok rejected: incomparable ep logical ownership (B200 rejected: incomparable ep logical ownership)
INK-53/A4/tp_ep_cp_ownership/ep_owner_swap rejected ok
PASS
```

A5 / A6 time and peak memory:
```
forward_full_finite ok
info forward_full_seconds 9.0 peak_gib 52.0 cached_peak_gib 51.74
forward_full_finite ok
info forward_full_seconds 115.4 peak_gib 61.91 cached_peak_gib 58.02
```

A7 (H100 vs B200, information only):
```
info INK-44/A7/loop_pass_order/order_0_2_1 first_drift visit18.attention (B200 visit18.attention) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-44/A4/loop_pass_count/two_passes first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info INK-45/A2/loop_message_gate/bypass_attn first_drift visit19.attention (B200 visit19.attention) mismatches 1373 (B200 1368) max_abs 4.6085004806518555 (B200 5.29572868347168)
info INK-45/A2/loop_message_gate/bypass_k first_drift visit19.attention (B200 visit19.attention) mismatches 1361 (B200 1368) max_abs 4.904203414916992 (B200 5.0836181640625)
info INK-45/A2/loop_message_gate/bypass_v first_drift visit19.attention (B200 visit19.attention) mismatches 1372 (B200 1378) max_abs 4.687572479248047 (B200 5.295745849609375)
info INK-45/A2/loop_message_gate/bypass_mlp first_drift visit19.moe (B200 visit19.moe) mismatches 1388 (B200 1390) max_abs 7.954627990722656 (B200 4.838796615600586)
info INK-45/A2/loop_message_gate/misroute_attn_from_k first_drift visit19.attention (B200 visit19.attention) mismatches 1305 (B200 1300) max_abs 3.389812469482422 (B200 2.6039209365844727)
info INK-46/A7/shared_gradient_order/fold_0_2_1 first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info INK-46/A4/shared_weight_owner/visit30_runs_layer7 first_drift visit30.attention (B200 visit30.attention) mismatches None (B200 None) max_abs None (B200 None)
info INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv first_drift visit06.attention (B200 visit06.attention) mismatches 23 (B200 23) max_abs 0.3825702667236328 (B200 0.36598777770996094)
info INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 first_drift visit19.attention (B200 visit19.attention) mismatches 23 (B200 22) max_abs 0.11698722839355469 (B200 0.1333141326904297)
info INK-48/A6/attention_residual_normalization/skip_value_norm first_drift visit19.attention (B200 visit19.attention) mismatches 1359 (B200 1360) max_abs 3.87106990814209 (B200 5.724393844604492)
info INK-48/A7/attention_residual_order/reverse_sources first_drift visit19.attention (B200 visit19.attention) mismatches 1294 (B200 1274) max_abs 1.9311227798461914 (B200 2.5327587127685547)
info INK-49/A3/local_global_attention_mask/local_visit_full_window first_drift visit19.attention (B200 visit19.attention) mismatches 80 (B200 81) max_abs 0.29770469665527344 (B200 0.04868125915527344)
info INK-49/A3/local_global_attention_mask/full_visit_local_window first_drift visit29.attention (B200 visit29.attention) mismatches 83 (B200 82) max_abs 0.41301727294921875 (B200 0.41366004943847656)
info INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias first_drift visit19.attention (B200 visit19.attention) mismatches 1389 (B200 1386) max_abs 7.198326110839844 (B200 4.367257118225098)
info INK-49/A1/relative_bias_and_log_scaling/no_log_scaling first_drift None (B200 None) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-49/A1/relative_bias_and_log_scaling/no_attention_sink first_drift visit19.moe (B200 visit19.moe) mismatches 1335 (B200 1327) max_abs 4.733778953552246 (B200 4.092325210571289)
info INK-50/A3/short_conv_sequence_boundary/history_crosses_documents first_drift visit19.attention (B200 visit19.attention) mismatches 455 (B200 452) max_abs 1.047342300415039 (B200 0.9788303375244141)
info INK-50/A3/short_conv_sequence_boundary/reversed_taps_k first_drift visit19.attention (B200 visit19.attention) mismatches 1379 (B200 1387) max_abs 5.498243808746338 (B200 4.507946968078613)
info INK-51/A6/top8_router_weight_policy/bias_in_weights first_drift visit19.moe (B200 visit19.moe) mismatches 1313 (B200 1300) max_abs 4.433183670043945 (B200 7.7345733642578125)
info INK-51/A6/top8_router_weight_policy/reverse_tie_break first_drift None (B200 None) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-51/A6/top8_router_weight_policy/wrong_scale first_drift visit19.moe (B200 visit19.moe) mismatches 1385 (B200 1398) max_abs 7.810543060302734 (B200 4.204792022705078)
info INK-52/A6/low_bit_precision/int8_symmetric_attention_linears first_drift visit19.attention (B200 visit19.attention) mismatches 1300 (B200 1315) max_abs 4.583152770996094 (B200 4.51319694519043)
info INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears first_drift visit19.attention (B200 visit19.attention) mismatches 1302 (B200 1303) max_abs 4.945655822753906 (B200 2.938108444213867)
info INK-53/A6/logit_softcap_padding/include_padding first_drift None (B200 None) mismatches 732 (B200 734) max_abs 23.733482360839844 (B200 23.94359588623047)
info INK-53/A6/logit_softcap_padding/omit_softcap first_drift None (B200 None) mismatches 1440 (B200 1440) max_abs 54.968544006347656 (B200 54.66850280761719)
info INK-53/A4/tp_ep_cp_ownership/ep_owner_swap first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info long-4096 mean_logprob -0.7187706828117371 (B200 -0.7149713635444641) forward_full_seconds 9.0 (B200 7.8) peak_gib 52.0 (B200 52.0)
info long-32768 mean_logprob -0.23940449953079224 (B200 -0.23952578008174896) forward_full_seconds 115.4 (B200 96.4) peak_gib 61.91 (B200 61.92)
PASS
```

Deviations: stages ran in one 4-GPU image step with `CUDA_VISIBLE_DEVICES=2` (README "Inside a 1 x 4 or 2 x 4 step"); nothing rerun.
