# INK ablations-seq at the PR head on H100: SUMMARY (TAG r1)

Code `38edd6b05` (tree `b4a5dc5fb`), handoff `82945b7ae`. One node, one 1x4 step of the Miles image; the three arms ran at the same time,
v1 / v2 / v3 on cards 0 / 1 / 2 (`CUDA_VISIBLE_DEVICES=<k>`), `EXPECTED_CAP=9.0`, `run_stage.sh A0 ... A7` each. Every stage gated against `reference/<ARITH>/`.

## v1

Versions (A0 `env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; safetensors 0.8.0; INFO 12-10 06:27:56 [RL-Kernel]: RL-Engine initialized with NVIDIA CUDA backend (Version: 13.0); INFO 12-10 06:27:56 [RL-Kernel]: KernelRegistry initialized for cuda; arith v1; imports_ok rl_engine.models.inkling2.strict rl_engine.validation.ablation.inkling2.model_probes; code_head 38edd6b05be5fdf350371cb4fd2f78dc0cb7bfc1; code_tree b4a5dc5fbb44bae55d5b5ecd9115f8ab08a65ae3; pinned_gpu_idle True; checkpoint_identical True

| stage | verdict | seconds |
|---|---|---|
| A0 | PASS | 72 |
| A1 | PASS | 82 |
| A2 | PASS | 261 |
| A3 | PASS | 94 |
| A4 | PASS | 295 |
| A5 | PASS | 79 |
| A6 | PASS | 372 |
| A7 | PASS | 0 |

A2 probes (`ink56-abl-A2/probes/report.json`):

| probe | status | first drift | mismatches | max_abs |
|---|---|---|---|---|
| INK-44/A7/loop_pass_order/order_0_2_1 | measured | visit18.attention | 0 | 0.0 |
| INK-44/A4/loop_pass_count/two_passes | rejected: 36 logical visits, reference has 48 | None | None | None |
| INK-45/A2/loop_message_gate/bypass_attn | measured | visit19.attention | 1373 | 4.6085004806518555 |
| INK-45/A2/loop_message_gate/bypass_k | measured | visit19.attention | 1361 | 4.904203414916992 |
| INK-45/A2/loop_message_gate/bypass_v | measured | visit19.attention | 1372 | 4.687572479248047 |
| INK-45/A2/loop_message_gate/bypass_mlp | measured | visit19.moe | 1388 | 7.954627990722656 |
| INK-45/A2/loop_message_gate/misroute_attn_from_k | measured | visit19.attention | 1305 | 3.389812469482422 |
| INK-46/A7/shared_gradient_order/fold_0_2_1 | measured | None | None | None |
| INK-46/A4/shared_weight_owner/visit30_runs_layer7 | rejected: core visits must share one physical weight owner | visit30.attention | None | None |
| INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv | measured | visit06.attention | 23 | 0.3825702667236328 |
| INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 | measured | visit19.attention | 23 | 0.11698722839355469 |
| INK-48/A6/attention_residual_normalization/skip_value_norm | measured | visit19.attention | 1359 | 3.87106990814209 |
| INK-48/A7/attention_residual_order/reverse_sources | measured | visit19.attention | 1294 | 1.9311227798461914 |
| INK-49/A3/local_global_attention_mask/local_visit_full_window | measured | visit19.attention | 80 | 0.29770469665527344 |
| INK-49/A3/local_global_attention_mask/full_visit_local_window | measured | visit29.attention | 83 | 0.41301727294921875 |
| INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias | measured | visit19.attention | 1389 | 7.198326110839844 |
| INK-49/A1/relative_bias_and_log_scaling/no_log_scaling | measured | None | 0 | 0.0 |
| INK-49/A1/relative_bias_and_log_scaling/no_attention_sink | measured | visit19.moe | 1335 | 4.733778953552246 |
| INK-50/A3/short_conv_sequence_boundary/history_crosses_documents | measured | visit19.attention | 455 | 1.047342300415039 |
| INK-50/A3/short_conv_sequence_boundary/reversed_taps_k | measured | visit19.attention | 1379 | 5.498243808746338 |
| INK-51/A6/top8_router_weight_policy/bias_in_weights | measured | visit19.moe | 1313 | 4.433183670043945 |
| INK-51/A6/top8_router_weight_policy/reverse_tie_break | measured | None | 0 | 0.0 |
| INK-51/A6/top8_router_weight_policy/wrong_scale | measured | visit19.moe | 1385 | 7.810543060302734 |
| INK-52/A6/low_bit_precision/int8_symmetric_attention_linears | measured | visit19.attention | 1300 | 4.583152770996094 |
| INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears | measured | visit19.attention | 1302 | 4.945655822753906 |
| INK-53/A6/logit_softcap_padding/include_padding | measured | None | 732 | 23.733482360839844 |
| INK-53/A6/logit_softcap_padding/omit_softcap | measured | None | 1440 | 54.968544006347656 |
| INK-53/A4/tp_ep_cp_ownership/ep_owner_swap | rejected: incomparable ep logical ownership | None | None | None |

A7 (`ink56-abl-A7/check.txt`):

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
info long-4096 mean_logprob -0.7187706828117371 (B200 -0.7149713635444641) forward_full_seconds 8.4 (B200 7.6) peak_gib 51.25 (B200 51.25)
info long-32768 mean_logprob -0.23940449953079224 (B200 -0.23952578008174896) forward_full_seconds 109.1 (B200 96.1) peak_gib 62.06 (B200 62.05)
PASS
```

A5: `info forward_full_seconds 8.4 peak_gib 51.25 cached_peak_gib 51.74`

A6: `info forward_full_seconds 109.1 peak_gib 62.06 cached_peak_gib 57.28`

## v2

Versions (A0 `env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; safetensors 0.8.0; INFO 12-10 06:27:55 [RL-Kernel]: RL-Engine initialized with NVIDIA CUDA backend (Version: 13.0); INFO 12-10 06:27:55 [RL-Kernel]: KernelRegistry initialized for cuda; arith v2; imports_ok rl_engine.models.inkling2.strict rl_engine.validation.ablation.inkling2.model_probes; code_head 38edd6b05be5fdf350371cb4fd2f78dc0cb7bfc1; code_tree b4a5dc5fbb44bae55d5b5ecd9115f8ab08a65ae3; pinned_gpu_idle True; checkpoint_identical True

| stage | verdict | seconds |
|---|---|---|
| A0 | PASS | 71 |
| A1 | PASS | 95 |
| A2 | PASS | 197 |
| A3 | PASS | 71 |
| A4 | PASS | 114 |
| A5 | PASS | 62 |
| A6 | PASS | 71 |
| A7 | PASS | 1 |

A2 probes (`ink56-abl-A2/probes/report.json`):

| probe | status | first drift | mismatches | max_abs |
|---|---|---|---|---|
| INK-44/A7/loop_pass_order/order_0_2_1 | measured | visit18.attention | 0 | 0.0 |
| INK-44/A4/loop_pass_count/two_passes | rejected: 36 logical visits, reference has 48 | None | None | None |
| INK-45/A2/loop_message_gate/bypass_attn | measured | visit19.attention | 1371 | 5.89511775970459 |
| INK-45/A2/loop_message_gate/bypass_k | measured | visit19.attention | 1357 | 4.770940780639648 |
| INK-45/A2/loop_message_gate/bypass_v | measured | visit19.attention | 1369 | 5.487368583679199 |
| INK-45/A2/loop_message_gate/bypass_mlp | measured | visit19.moe | 1382 | 4.794410228729248 |
| INK-45/A2/loop_message_gate/misroute_attn_from_k | measured | visit19.attention | 1307 | 7.774860382080078 |
| INK-46/A7/shared_gradient_order/fold_0_2_1 | measured | None | None | None |
| INK-46/A4/shared_weight_owner/visit30_runs_layer7 | rejected: core visits must share one physical weight owner | visit30.attention | None | None |
| INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv | measured | visit06.attention | 23 | 0.27393531799316406 |
| INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 | measured | visit19.attention | 23 | 0.14183616638183594 |
| INK-48/A6/attention_residual_normalization/skip_value_norm | measured | visit19.attention | 1356 | 3.873417854309082 |
| INK-48/A7/attention_residual_order/reverse_sources | measured | visit19.attention | 1201 | 4.877622604370117 |
| INK-49/A3/local_global_attention_mask/local_visit_full_window | measured | visit19.attention | 1162 | 4.175407409667969 |
| INK-49/A3/local_global_attention_mask/full_visit_local_window | measured | visit29.attention | 1119 | 0.7201633453369141 |
| INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias | measured | visit19.attention | 1380 | 3.4453125 |
| INK-49/A1/relative_bias_and_log_scaling/no_log_scaling | measured | None | 0 | 0.0 |
| INK-49/A1/relative_bias_and_log_scaling/no_attention_sink | measured | visit19.attention | 1331 | 4.476718902587891 |
| INK-50/A3/short_conv_sequence_boundary/history_crosses_documents | measured | visit19.attention | 449 | 1.7003202438354492 |
| INK-50/A3/short_conv_sequence_boundary/reversed_taps_k | measured | visit19.attention | 1370 | 5.328789710998535 |
| INK-51/A6/top8_router_weight_policy/bias_in_weights | measured | visit19.moe | 1309 | 5.7133283615112305 |
| INK-51/A6/top8_router_weight_policy/reverse_tie_break | measured | None | 0 | 0.0 |
| INK-51/A6/top8_router_weight_policy/wrong_scale | measured | visit19.moe | 1396 | 4.707688808441162 |
| INK-52/A6/low_bit_precision/int8_symmetric_attention_linears | measured | visit19.attention | 1320 | 3.397829055786133 |
| INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears | measured | visit19.attention | 1308 | 4.0858612060546875 |
| INK-53/A6/logit_softcap_padding/include_padding | measured | None | 716 | 24.291240692138672 |
| INK-53/A6/logit_softcap_padding/omit_softcap | measured | None | 1435 | 54.43730163574219 |
| INK-53/A4/tp_ep_cp_ownership/ep_owner_swap | rejected: incomparable ep logical ownership | None | None | None |

A7 (`ink56-abl-A7/check.txt`):

```
info INK-44/A7/loop_pass_order/order_0_2_1 first_drift visit18.attention (B200 visit18.attention) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-44/A4/loop_pass_count/two_passes first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info INK-45/A2/loop_message_gate/bypass_attn first_drift visit19.attention (B200 visit19.attention) mismatches 1371 (B200 1384) max_abs 5.89511775970459 (B200 6.388375282287598)
info INK-45/A2/loop_message_gate/bypass_k first_drift visit19.attention (B200 visit19.attention) mismatches 1357 (B200 1364) max_abs 4.770940780639648 (B200 4.758844375610352)
info INK-45/A2/loop_message_gate/bypass_v first_drift visit19.attention (B200 visit19.attention) mismatches 1369 (B200 1373) max_abs 5.487368583679199 (B200 3.3411521911621094)
info INK-45/A2/loop_message_gate/bypass_mlp first_drift visit19.moe (B200 visit19.moe) mismatches 1382 (B200 1386) max_abs 4.794410228729248 (B200 4.692188262939453)
info INK-45/A2/loop_message_gate/misroute_attn_from_k first_drift visit19.attention (B200 visit19.attention) mismatches 1307 (B200 1321) max_abs 7.774860382080078 (B200 2.6244564056396484)
info INK-46/A7/shared_gradient_order/fold_0_2_1 first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info INK-46/A4/shared_weight_owner/visit30_runs_layer7 first_drift visit30.attention (B200 visit30.attention) mismatches None (B200 None) max_abs None (B200 None)
info INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv first_drift visit06.attention (B200 visit06.attention) mismatches 23 (B200 22) max_abs 0.27393531799316406 (B200 0.4529228210449219)
info INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 first_drift visit19.attention (B200 visit19.attention) mismatches 23 (B200 22) max_abs 0.14183616638183594 (B200 0.14252281188964844)
info INK-48/A6/attention_residual_normalization/skip_value_norm first_drift visit19.attention (B200 visit19.attention) mismatches 1356 (B200 1366) max_abs 3.873417854309082 (B200 2.5526180267333984)
info INK-48/A7/attention_residual_order/reverse_sources first_drift visit19.attention (B200 visit19.attention) mismatches 1201 (B200 1298) max_abs 4.877622604370117 (B200 2.9771833419799805)
info INK-49/A3/local_global_attention_mask/local_visit_full_window first_drift visit19.attention (B200 visit19.attention) mismatches 1162 (B200 84) max_abs 4.175407409667969 (B200 0.09864997863769531)
info INK-49/A3/local_global_attention_mask/full_visit_local_window first_drift visit29.attention (B200 visit29.attention) mismatches 1119 (B200 83) max_abs 0.7201633453369141 (B200 0.38588905334472656)
info INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias first_drift visit19.attention (B200 visit19.attention) mismatches 1380 (B200 1399) max_abs 3.4453125 (B200 6.932437896728516)
info INK-49/A1/relative_bias_and_log_scaling/no_log_scaling first_drift None (B200 None) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-49/A1/relative_bias_and_log_scaling/no_attention_sink first_drift visit19.attention (B200 visit19.attention) mismatches 1331 (B200 1334) max_abs 4.476718902587891 (B200 5.31539249420166)
info INK-50/A3/short_conv_sequence_boundary/history_crosses_documents first_drift visit19.attention (B200 visit19.attention) mismatches 449 (B200 448) max_abs 1.7003202438354492 (B200 1.002777099609375)
info INK-50/A3/short_conv_sequence_boundary/reversed_taps_k first_drift visit19.attention (B200 visit19.attention) mismatches 1370 (B200 1391) max_abs 5.328789710998535 (B200 3.823863983154297)
info INK-51/A6/top8_router_weight_policy/bias_in_weights first_drift visit19.moe (B200 visit19.moe) mismatches 1309 (B200 1332) max_abs 5.7133283615112305 (B200 2.792745590209961)
info INK-51/A6/top8_router_weight_policy/reverse_tie_break first_drift None (B200 None) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-51/A6/top8_router_weight_policy/wrong_scale first_drift visit19.moe (B200 visit19.moe) mismatches 1396 (B200 1387) max_abs 4.707688808441162 (B200 4.4167327880859375)
info INK-52/A6/low_bit_precision/int8_symmetric_attention_linears first_drift visit19.attention (B200 visit19.attention) mismatches 1320 (B200 1324) max_abs 3.397829055786133 (B200 3.550567626953125)
info INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears first_drift visit19.attention (B200 visit19.attention) mismatches 1308 (B200 1314) max_abs 4.0858612060546875 (B200 4.372754096984863)
info INK-53/A6/logit_softcap_padding/include_padding first_drift None (B200 None) mismatches 716 (B200 727) max_abs 24.291240692138672 (B200 23.807659149169922)
info INK-53/A6/logit_softcap_padding/omit_softcap first_drift None (B200 None) mismatches 1435 (B200 1437) max_abs 54.43730163574219 (B200 55.199432373046875)
info INK-53/A4/tp_ep_cp_ownership/ep_owner_swap first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info long-4096 mean_logprob -0.7131475210189819 (B200 -0.7127296924591064) forward_full_seconds 2.3 (B200 2.5) peak_gib 50.49 (B200 50.49)
info long-32768 mean_logprob -0.2389373630285263 (B200 -0.23947496712207794) forward_full_seconds 3.9 (B200 2.9) peak_gib 56.2 (B200 56.2)
PASS
```

A5: `info forward_full_seconds 2.3 peak_gib 50.49 cached_peak_gib 50.22`

A6: `info forward_full_seconds 3.9 peak_gib 56.2 cached_peak_gib 56.51`

## v3

Versions (A0 `env.txt`): python 3.12.16; torch 2.14.1+cu130 cuda 13.0; triton 3.8.0; visible_gpus 1; device NVIDIA H100; capability 9.0; safetensors 0.8.0; INFO 12-10 06:27:56 [RL-Kernel]: RL-Engine initialized with NVIDIA CUDA backend (Version: 13.0); INFO 12-10 06:27:56 [RL-Kernel]: KernelRegistry initialized for cuda; arith v3; imports_ok rl_engine.models.inkling2.strict rl_engine.validation.ablation.inkling2.model_probes; code_head 38edd6b05be5fdf350371cb4fd2f78dc0cb7bfc1; code_tree b4a5dc5fbb44bae55d5b5ecd9115f8ab08a65ae3; pinned_gpu_idle True; checkpoint_identical True

| stage | verdict | seconds |
|---|---|---|
| A0 | PASS | 72 |
| A1 | PASS | 129 |
| A2 | PASS | 252 |
| A3 | PASS | 80 |
| A4 | PASS | 99 |
| A5 | PASS | 63 |
| A6 | PASS | 61 |
| A7 | PASS | 1 |

A2 probes (`ink56-abl-A2/probes/report.json`):

| probe | status | first drift | mismatches | max_abs |
|---|---|---|---|---|
| INK-44/A7/loop_pass_order/order_0_2_1 | measured | visit18.attention | 0 | 0.0 |
| INK-44/A4/loop_pass_count/two_passes | rejected: 36 logical visits, reference has 48 | None | None | None |
| INK-45/A2/loop_message_gate/bypass_attn | measured | visit19.attention | 1385 | 4.543280601501465 |
| INK-45/A2/loop_message_gate/bypass_k | measured | visit19.attention | 1370 | 4.79708194732666 |
| INK-45/A2/loop_message_gate/bypass_v | measured | visit19.attention | 1380 | 3.990633964538574 |
| INK-45/A2/loop_message_gate/bypass_mlp | measured | visit19.moe | 1397 | 4.845365524291992 |
| INK-45/A2/loop_message_gate/misroute_attn_from_k | measured | visit19.attention | 1313 | 5.344307899475098 |
| INK-46/A7/shared_gradient_order/fold_0_2_1 | measured | None | None | None |
| INK-46/A4/shared_weight_owner/visit30_runs_layer7 | rejected: core visits must share one physical weight owner | visit30.attention | None | None |
| INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv | measured | visit06.attention | 23 | 0.37363624572753906 |
| INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 | measured | visit19.attention | 22 | 0.1259479522705078 |
| INK-48/A6/attention_residual_normalization/skip_value_norm | measured | visit19.attention | 1365 | 4.642733573913574 |
| INK-48/A7/attention_residual_order/reverse_sources | measured | visit19.attention | 1283 | 4.897353172302246 |
| INK-49/A3/local_global_attention_mask/local_visit_full_window | measured | visit19.attention | 1087 | 4.84134578704834 |
| INK-49/A3/local_global_attention_mask/full_visit_local_window | measured | visit29.attention | 1123 | 2.8156070709228516 |
| INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias | measured | visit19.attention | 1389 | 4.3807172775268555 |
| INK-49/A1/relative_bias_and_log_scaling/no_log_scaling | measured | None | 0 | 0.0 |
| INK-49/A1/relative_bias_and_log_scaling/no_attention_sink | measured | visit19.attention | 1338 | 4.401888847351074 |
| INK-50/A3/short_conv_sequence_boundary/history_crosses_documents | measured | visit19.attention | 453 | 1.035757064819336 |
| INK-50/A3/short_conv_sequence_boundary/reversed_taps_k | measured | visit19.attention | 1375 | 4.72806453704834 |
| INK-51/A6/top8_router_weight_policy/bias_in_weights | measured | visit19.moe | 1310 | 1.761734962463379 |
| INK-51/A6/top8_router_weight_policy/reverse_tie_break | measured | None | 0 | 0.0 |
| INK-51/A6/top8_router_weight_policy/wrong_scale | measured | visit19.moe | 1387 | 5.007612228393555 |
| INK-52/A6/low_bit_precision/int8_symmetric_attention_linears | measured | visit19.attention | 1316 | 4.347939491271973 |
| INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears | measured | visit19.attention | 1302 | 4.091741561889648 |
| INK-53/A6/logit_softcap_padding/include_padding | measured | None | 738 | 24.117687225341797 |
| INK-53/A6/logit_softcap_padding/omit_softcap | measured | None | 1437 | 55.185508728027344 |
| INK-53/A4/tp_ep_cp_ownership/ep_owner_swap | rejected: incomparable ep logical ownership | None | None | None |

A7 (`ink56-abl-A7/check.txt`):

```
info INK-44/A7/loop_pass_order/order_0_2_1 first_drift visit18.attention (B200 visit18.attention) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-44/A4/loop_pass_count/two_passes first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info INK-45/A2/loop_message_gate/bypass_attn first_drift visit19.attention (B200 visit19.attention) mismatches 1385 (B200 1387) max_abs 4.543280601501465 (B200 5.932046890258789)
info INK-45/A2/loop_message_gate/bypass_k first_drift visit19.attention (B200 visit19.attention) mismatches 1370 (B200 1363) max_abs 4.79708194732666 (B200 4.86558723449707)
info INK-45/A2/loop_message_gate/bypass_v first_drift visit19.attention (B200 visit19.attention) mismatches 1380 (B200 1391) max_abs 3.990633964538574 (B200 4.117435455322266)
info INK-45/A2/loop_message_gate/bypass_mlp first_drift visit19.moe (B200 visit19.moe) mismatches 1397 (B200 1382) max_abs 4.845365524291992 (B200 6.762442588806152)
info INK-45/A2/loop_message_gate/misroute_attn_from_k first_drift visit19.attention (B200 visit19.attention) mismatches 1313 (B200 1299) max_abs 5.344307899475098 (B200 4.204436302185059)
info INK-46/A7/shared_gradient_order/fold_0_2_1 first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info INK-46/A4/shared_weight_owner/visit30_runs_layer7 first_drift visit30.attention (B200 visit30.attention) mismatches None (B200 None) max_abs None (B200 None)
info INK-47/A5/logical_visit_cache_identity/visit18_uses_visit6_kv first_drift visit06.attention (B200 visit06.attention) mismatches 23 (B200 22) max_abs 0.37363624572753906 (B200 0.4455738067626953)
info INK-47/A5/logical_visit_cache_identity/stale_conv_state_visit19 first_drift visit19.attention (B200 visit19.attention) mismatches 22 (B200 23) max_abs 0.1259479522705078 (B200 0.08786582946777344)
info INK-48/A6/attention_residual_normalization/skip_value_norm first_drift visit19.attention (B200 visit19.attention) mismatches 1365 (B200 1366) max_abs 4.642733573913574 (B200 6.559020042419434)
info INK-48/A7/attention_residual_order/reverse_sources first_drift visit19.attention (B200 visit19.attention) mismatches 1283 (B200 1278) max_abs 4.897353172302246 (B200 1.811142921447754)
info INK-49/A3/local_global_attention_mask/local_visit_full_window first_drift visit19.attention (B200 visit19.attention) mismatches 1087 (B200 83) max_abs 4.84134578704834 (B200 0.199188232421875)
info INK-49/A3/local_global_attention_mask/full_visit_local_window first_drift visit29.attention (B200 visit29.attention) mismatches 1123 (B200 82) max_abs 2.8156070709228516 (B200 0.3889198303222656)
info INK-49/A1/relative_bias_and_log_scaling/zero_relative_bias first_drift visit19.attention (B200 visit19.attention) mismatches 1389 (B200 1388) max_abs 4.3807172775268555 (B200 4.676774024963379)
info INK-49/A1/relative_bias_and_log_scaling/no_log_scaling first_drift None (B200 None) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-49/A1/relative_bias_and_log_scaling/no_attention_sink first_drift visit19.attention (B200 visit19.attention) mismatches 1338 (B200 1335) max_abs 4.401888847351074 (B200 6.382994651794434)
info INK-50/A3/short_conv_sequence_boundary/history_crosses_documents first_drift visit19.attention (B200 visit19.attention) mismatches 453 (B200 456) max_abs 1.035757064819336 (B200 0.9780464172363281)
info INK-50/A3/short_conv_sequence_boundary/reversed_taps_k first_drift visit19.attention (B200 visit19.attention) mismatches 1375 (B200 1382) max_abs 4.72806453704834 (B200 6.449540138244629)
info INK-51/A6/top8_router_weight_policy/bias_in_weights first_drift visit19.moe (B200 visit19.moe) mismatches 1310 (B200 1320) max_abs 1.761734962463379 (B200 1.5309696197509766)
info INK-51/A6/top8_router_weight_policy/reverse_tie_break first_drift None (B200 None) mismatches 0 (B200 0) max_abs 0.0 (B200 0.0)
info INK-51/A6/top8_router_weight_policy/wrong_scale first_drift visit19.moe (B200 visit19.moe) mismatches 1387 (B200 1384) max_abs 5.007612228393555 (B200 4.439665794372559)
info INK-52/A6/low_bit_precision/int8_symmetric_attention_linears first_drift visit19.attention (B200 visit19.attention) mismatches 1316 (B200 1315) max_abs 4.347939491271973 (B200 5.125128746032715)
info INK-52/A6/low_bit_precision/float8_e4m3fn_attention_linears first_drift visit19.attention (B200 visit19.attention) mismatches 1302 (B200 1307) max_abs 4.091741561889648 (B200 6.656252861022949)
info INK-53/A6/logit_softcap_padding/include_padding first_drift None (B200 None) mismatches 738 (B200 745) max_abs 24.117687225341797 (B200 24.012161254882812)
info INK-53/A6/logit_softcap_padding/omit_softcap first_drift None (B200 None) mismatches 1437 (B200 1441) max_abs 55.185508728027344 (B200 55.50007629394531)
info INK-53/A4/tp_ep_cp_ownership/ep_owner_swap first_drift None (B200 None) mismatches None (B200 None) max_abs None (B200 None)
info long-4096 mean_logprob -0.7154335379600525 (B200 -0.7176419496536255) forward_full_seconds 2.0 (B200 1.9) peak_gib 49.52 (B200 49.52)
info long-32768 mean_logprob -0.24033519625663757 (B200 -0.23972785472869873) forward_full_seconds 3.2 (B200 2.7) peak_gib 56.09 (B200 56.09)
PASS
```

A5: `info forward_full_seconds 2.0 peak_gib 49.52 cached_peak_gib 49.59`

A6: `info forward_full_seconds 3.2 peak_gib 56.09 cached_peak_gib 55.55`

## Deviations

- The README's B200 reference ran one single-GPU job per arm; here the three arms shared one 4-GPU step of the Miles image, each arm on its own card (card 3 idle).
- `EXPECTED_CAP=9.0` (H100). TAG `r1`; no rerun, no not-green attempt.
- Redaction: the README's `redact.sh` (prints `REDACTION OK`), then our cluster redaction pass; host names were not present. `checkpoint-bf16.sha256` left out (A0 keeps `checkpoint.diff`).
