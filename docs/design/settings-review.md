# Review of every root setting (2026-12-26)

Companion of [automatic-setup.md](automatic-setup.md). Source: the keys `core/engine_config.hpp` read at `31606044` and the maintained configs
under `configs/`, `docs/models/`, `bench/` and `tests/`. "Seen" is what those configs did with the key before the cleanup.

| | Before | Now |
|---|---|---|
| Root keys | 287 | **78**: 29 for users (`core/user_settings.hpp`), 49 advanced |
| `graph_*` settings | 146 | **65** |
| `[[gpus]]` fields | 10 | 10 |

A config that sets a removed or renamed key still starts; ZeroMoE has no such setting any more, ignores the key and warns. An unknown `graph_*` key stops the start. (The merge of 2026-12-27, `aad46ae7`, still read the old names.) Why 215 root keys went (six new: `kv_cache_type`,
`spec_draft_cpu_moe`, `spec_draft_p_min`, `moe_cache_cpu_share`, `cluster_layer_range`, `expert_pack`):

| Reason | Keys |
|---|---|
| One value was right everywhere, or the option lost its comparison: a constant | 116 |
| Every config of a model family used the same value: the family decides (`settle()` in `core/auto_setup.cpp`) | 45 |
| Follows from another setting or is worked out at startup (2026-12-27) | 10 |
| Two keys that only work together became one: `cluster_layer_range = "LO:HI"`, `expert_pack = "gate_up, down"` (2026-12-27) | 4 |
| Token files for comparing runs with a draft: the test files normal decoding already uses, `ZEROMOE_TEACHER_FORCE_TOKEN_FILE` and `ZEROMOE_GENERATED_TOKEN_FILE` (2026-12-27) | 2 |
| Three names for the draft model and its vocabulary became one each (2026-12-27) | 3 |
| KV formats: one `kv_cache_type` (3); one more constant and one family value (2026-12-27) | 5 |
| No config set them: two read from the files, three constant (2026-12-27) | 5 |
| One draft gate, `spec_draft_p_min`, instead of one each for MTP and DFlash2 (2026-12-27) | 2 |
| Thread counts: they follow `omp_max_threads` / `-t` | 4 |
| Two-host draft: `spec_draft_model` on the host with `cluster_connect` replaces nine `dspark_*` keys on two hosts (2026-12-27) | 9 |
| It never had an effect: `mem_guard_stop_mb` was read but not used, the guard always kept 10 GiB of host RAM free (or `graph_mem_guard_floor_mb`) (2026-12-27) | 1 |
| Two-host test options: command line only | 9 |

The last eight `graph_*` settings to go (2026-12-27) were set by no config or script: `early_ready_prelaunch`, `early_ready_predict` (off), `decode_gpu_hc` (on),
`cuda_schedule` (auto), `early_ready_skip_all_hot`, `graph_register` (the model and the number of GPUs decide, as their defaults did), `prefill_min_batch`,
`prefill_moe_sub` (one value per model). Looked at and kept: `dense_requant`, `decode_topk`, `mtp_target_head_subset` (speed against exact output on Qwen4),
`prefill_split` (depends on the PCIe links of the two GPUs), and five DeepSeek V4.1 switches that `deepseek_v41_100gib_ddr_17gib_vram_dual_gpu.toml` runs without.

Options that went because they lost: `qwen4exp_gpu_stage_*` (24.2 to 8.9 tok/s against 26.3 without it), `qwen4exp_cpu_offload*` (host callbacks were slower), both in
`tests/option_b_split_reverify_howto.md`; `qwen4exp_cold_gpu_assist_slots` (17% slower); `pin_core_gpu_top_n` and `dsv4_outproj_gpu` (no gain).
The engine code behind them can no longer be reached and can be deleted separately.

**Kept as an override (2026-12-27).** A comparison with llama.cpp's options showed where the clean-up went too far, or where ZeroMoE decided
alone: the right value depends on the machine or on taste, so the default is automatic and an option replaces it. These are where the experts of
a draft run (`spec_draft_cpu_moe`), which share of the missed experts the CPU computes (`moe_cache_cpu_share`), the draft gate (`spec_draft_p_min`;
the DFlash2 result of 151.5 tok/s used it), the draft's GPU (`spec_draft_device`, earlier `mtp_draft_device` and `dspark_device`; now for every kind of draft), the prompt batch
(`prefill_batch_tokens` / `-ub`, which GLM Flash, MiMo and NemoChonk ignored) and the GPUs to use (`--device`).

**The expert cache of the layer-by-layer path (2026-12-27).** 18 settings had one value per model in every maintained config of that model, apart from survey
configs and old two-host files. They are one table now, `settle_expert_cache()` in `core/auto_setup.cpp`; the graphs, which run every model with an automatic
setup, do not read most of them. `mem_guard_swapout_mib_s` stayed: one value per model would have loosened the memory guard in 7 configs. The flags
`--pin-threshold`, `--promote-threshold` and `--io-uring` went with their settings.

Also gone: ten names that maintained configs set but nothing read, and seven tuning environment variables. ZeroMoE warns about names it does not know.

Next, by the "When" column: keys that need the planner go as the hand-written profiles of a family are replaced by its automatic setup;
speculation and two-host keys are merged.

| Setting | Default | Configs | Seen | Verdict | When |
|---|---|---|---|---|---|
| `active_layer_capacity` | 256 | 50 | 4 values | fold into `vram_reserve` | **removed**: the model family decides |
| `active_layer_promote_hit_threshold` | 1 | 16 | always the default | auto: expert cache | **removed** |
| `active_layer_routing_policy` | tiered | 0 | never set | auto: expert cache | **removed** |
| `active_layer_upload_worker_threads` | 0 | 37 | 2 values | fold into `threads` | **removed**: follows `omp_max_threads` |
| `attn_pilot_vram_promote_dynamic` | false | 0 | never set | auto: storage and read-ahead | **removed** |
| `attn_pilot_vram_promote_top_k` | 0 | 7 | always the default | auto: storage and read-ahead | **removed**: constant |
| `attn_qabsorb_gpu` | false | 16 | 2 values | auto: GPU kernels | needs the planner |
| `attn_qabsorb_gpu_max_vram_gb` | 2.0 | 16 | 2 values | fold into `vram_reserve` | **removed**: Ling 1, others 2 |
| `attn_score_gpu` | false | 16 | 2 values | auto: GPU kernels | **removed**: the model family decides |
| `attn_score_gpu_max_context` | 0 | 8 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `attn_score_gpu_max_vram_gb` | 2.0 | 8 | always the default | fold into `vram_reserve` | **removed** |
| `attn_score_threads` | 0 | 39 | 2 values | fold into `threads` | **removed**: follows `omp_max_threads` |
| `cluster_boundary_in` | - | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_boundary_out` | - | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_connect` | - | 0 | never set | keep | user setting |
| `cluster_decode_tokens` | - | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_layer_hi` | 0 | 16 | 4 values | one key: `cluster_layer_range` | done 2026-12-27 |
| `cluster_layer_lo` | 0 | 16 | 4 values | one key: `cluster_layer_range` | done 2026-12-27 |
| `cluster_live_steps` | 0 | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_prompt_tokens` | - | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_serve` | - | 0 | never set | keep | user setting |
| `cluster_sim_latency_us` | 0 | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_sim_mbps` | 0 | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `cluster_split_layer` | 0 | 0 | never set | fold into `peer` | **removed**: command line only |
| `cluster_token_dir` | - | 0 | never set | move to `[advanced]` | **removed**: command line only |
| `context_size` | 4096 | 60 | 12 values | becomes `context` |  |
| `cpu_affinity_layers` | - | 31 | 3 values | fold into `moe_offload` | needs the planner |
| `cpu_offload_max_experts` | 0 | 25 | 2 values | fold into `moe_offload` | **removed**: the model family decides |
| `cpu_only` | false | 0 | never set | move to `[advanced]` | **removed**: use `zeromoe_cpu` |
| `decode_async_prewarm_max_batch` | 3 | 25 | always the default | auto: storage and read-ahead | **removed**: constant |
| `decode_async_prewarm_mode` | off | 42 | 2 values | auto: storage and read-ahead | needs the planner |
| `deepseek_cpu_lane_threads` | 0 | 0 | never set | fold into `threads` | **removed**: constant |
| `deepseek_decode_cpu_admission` | false | 0 | never set | fold into `moe_offload` | **removed** |
| `deepseek_decode_cpu_admission_copies_per_token` | 1 | 0 | never set | fold into `moe_offload` | **removed** |
| `deepseek_decode_cpu_admission_min_misses` | 2 | 0 | never set | fold into `moe_offload` | **removed** |
| `deepseek_decode_cpu_early_submit` | false | 0 | never set | fold into `moe_offload` | **removed** |
| `deepseek_decode_cpu_reuse_window` | 64 | 0 | never set | fold into `moe_offload` | **removed** |
| `deepseek_decode_evict_freq_bonus` | 64 | 0 | never set | auto: expert cache | **removed** |
| `deepseek_decode_evict_freq_cap` | 8 | 0 | never set | auto: expert cache | **removed** |
| `deepseek_decode_evict_policy` | current | 0 | never set | auto: expert cache | **removed** |
| `deepseek_decode_prefetch_layers` | - | 0 | never set | auto: storage and read-ahead | **removed** |
| `deepseek_decode_prefetch_predict` | false | 0 | never set | auto: storage and read-ahead | **removed** |
| `deepseek_decode_profile_tags` | false | 0 | never set | move to `[advanced]` | **removed**: constant |
| `deepseek_decode_upload_eft` | false | 0 | never set | auto: GPU kernels | **removed**: the automatic setup decides |
| `deepseek_miss_upload_device` | -1 | 12 | one value everywhere | fold into `devices` | step 1b: family default |
| `deepseek_pin_device` | -1 | 7 | 2 values | fold into `devices` | needs the planner |
| `deepseek_prefill_expert_rounds` | 7 | 19 | 3 values | auto: GPU kernels | needs the planner |
| `deepseek_prefill_graph_attn_sub` | 0 | 1 | one value everywhere | auto: GPU kernels | **removed**: 2,048 when the batch is larger |
| `deepseek_prefill_graph_moe_sub` | 0 | 1 | one value everywhere | auto: GPU kernels | **removed**: 2,048 when the batch is larger |
| `deepseek_prefill_graph_staging_slots` | 0 | 1 | one value everywhere | auto: GPU kernels | step 1b: family default |
| `deepseek_prefill_helper_slots` | 18 | 19 | 2 values | fold into `moe_offload` | needs the planner |
| `deepseek_prefill_read_ahead` | 0 | 7 | one value everywhere | auto: storage and read-ahead | step 1b: family default |
| `deepseek_prompt_skip` | false | 0 | never set | auto: prompt cache | **removed**: `deepseek_prompt_skip_closure` implies it |
| `deepseek_prompt_skip_closure` | false | 1 | one value everywhere | auto: prompt cache | step 1b: family default |
| `deepseek_shared_dynamic_split` | false | 1 | one value everywhere | fold into `devices` | step 1b: family default |
| `deepseek_size_class_merge_min_layers` | 2 | 0 | never set | auto: expert cache | **removed**: constant |
| `deepseek_v41_decode_moe_strategy` | auto | 19 | 3 values | move to `[advanced]` |  |
| `deepseek_v41_strategy_test_isolation` | false | 15 | 2 values | move to `[advanced]` |  |
| `dense_async_copies` | false | 0 | never set | auto: GPU kernels | **removed**: constant |
| `dense_bf16_kquant` | false | 25 | 2 values | auto: GPU kernels | **removed**: the model family decides |
| `dense_bf16_prefill_gemm` | false | 25 | 2 values | auto: GPU kernels | **removed**: the model family decides |
| `dense_model_path` | - | 0 | never set | auto: files beside the model | **removed**: nobody used a second file |
| `direct_io` | false | 55 | 2 values | auto: storage and read-ahead | needs the planner |
| `disk_batch_padding` | false | 1 | always the default | auto: storage and read-ahead | **removed** |
| `disk_batch_padding_evict_dup` | false | 1 | always the default | auto: storage and read-ahead | **removed** |
| `disk_batch_padding_target` | 8 | 1 | always the default | auto: storage and read-ahead | **removed** |
| `drop_pages` | false | 57 | 2 values | auto: storage and read-ahead | needs the planner |
| `dspark_cost` | - | 0 | never set | fold into `spec_type` | **removed**: only for batched checking, which lost to the pipeline (28.8 vs 35.2 tok/s) |
| `dspark_device` | 1 | 0 | never set (a benchmark script sets it) | keep as `spec_draft_device` | done: `spec_draft_device` |
| `dspark_draft` | - | 0 | never set | fold into `spec_type` | **removed**: a draft on the second host only worked with batched checking |
| `dspark_draft_ms` | 6.0 | 0 | never set | fold into `spec_type` | **removed**: constant |
| `dspark_draft_vocab` | - | 0 | never set | fold into `spec_type` | **merged**: now `spec_draft_vocab` |
| `dspark_dump_path` | - | 0 | never set | move to `[advanced]` |  |
| `dspark_expert_stats` | false | 0 | never set | move to `[advanced]` | **removed**: constant |
| `dspark_master_draft` | - | 0 | never set | fold into `spec_type` | **merged**: now `spec_draft_model` on the host with `cluster_connect` |
| `dspark_max_drafts` | 5 | 0 | never set | fold into `spec_type` | **removed**: only for batched checking |
| `dspark_model_path` | - | 4 | one value everywhere | fold into `spec_type` | **merged**: now `spec_draft_model` |
| `dspark_pipe` | false | 0 | never set | fold into `spec_type` | **removed**: always on, it won every comparison |
| `dspark_resident_experts` | - | 0 | never set | fold into `spec_type` | **removed**: no config or document used it; the whole draft is on the GPU |
| `dspark_send_taps` | false | 0 | never set | fold into `spec_type` | **removed**: the first host asks for them when the two connect |
| `dspark_target` | - | 0 | never set | fold into `spec_type` | **removed**: found in the model file |
| `dspark_threshold` | -1.0 | 0 | never set | fold into `spec_type` | **removed**: it only turned drafting on; `spec_draft_model` does that, `spec_draft_p_min` is the gate |
| `dsv41_kv_compressed_format` | fp4_e4m3 | 0 | never set | fold into `kv_cache_type` | **merged**: `kv_cache_type` |
| `dsv41_kv_index_format` | mxfp4 | 0 | never set | fold into `kv_cache_type` | **merged**: `kv_cache_type` |
| `dsv41_kv_window_format` | f8_e4m3 | 0 | never set | fold into `kv_cache_type` | **merged**: `kv_cache_type` |
| `dsv4_outproj_gpu` | false | 0 | never set | auto: GPU kernels | **removed**: constant |
| `dsv4_score_gpu` | false | 0 | never set | auto: GPU kernels | **removed** |
| `dsv4_score_gpu_max_vram_gb` | 1.0 | 0 | never set | fold into `vram_reserve` | **removed** |
| `embedding_device` | auto | 0 | never set | keep | **removed**: always automatic |
| `enable_thinking` | true | 23 | 2 values | request field, server default |  |
| `engram_model_path` | - | 19 | 7 values | auto: files beside the model | needs the planner |
| `expert_evict_freq_bonus` | 64 | 9 | one value everywhere | auto: expert cache | step 1b: family default |
| `expert_fetch_threads` | 4 | 53 | 3 values | fold into `threads` | **removed**: follows `omp_max_threads` |
| `expert_gpu_activation` | false | 45 | 2 values | auto: GPU kernels | **removed**: the model family decides |
| `expert_hit_decay_interval` | 4096 | 0 | never set | auto: expert cache | **removed**: the automatic setup decides |
| `expert_pack_down` | - | 1 | one value everywhere | one key: `expert_pack` | done 2026-12-27 |
| `expert_pack_gate_up` | - | 1 | one value everywhere | one key: `expert_pack` | done 2026-12-27 |
| `expert_pin_release_prewarm` | false | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `expert_promotion` | auto | 1 | one value everywhere | auto: expert cache | step 1b: family default |
| `expert_repin` | false | 9 | 2 values | auto: expert cache | needs the planner |
| `expert_repin_min_hits` | 2 | 9 | always the default | auto: expert cache | **removed** |
| `expert_repin_swaps` | 4 | 9 | always the default | auto: expert cache | **removed** |
| `free_dense_host_copies` | true | 2 | always the default | fold into `ram_limit` | **removed**: constant |
| `freeze_usage_stats` | false | 53 | 2 values | fold into `usage_file` | needs the planner |
| `full_moe_ddr_backup_slots` | 0 | 0 | never set | auto: expert cache | **removed**: re-pinning works it out |
| `full_moe_host_headroom_gb` | 0.0 | 18 | 6 values | fold into `ram_limit` | needs the planner |
| `full_moe_vram_decode_dynamic_slots` | 0 | 3 | 3 values | auto: expert cache | needs the planner |
| `full_moe_vram_dynamic_primary_weight` | 1.0 | 1 | one value everywhere | fold into `devices` | step 1b: family default |
| `full_moe_vram_dynamic_slots` | 0 | 18 | 6 values | auto: expert cache | needs the planner |
| `gdn_full_ggml` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `gdn_proj_ggml` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `glm5next_dense_prefill_fusion` | false | 7 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `glm5next_kda_gpu` | true | 7 | always the default | auto: GPU kernels | **removed** |
| `glm5next_moe_prefill_gpu` | false | 7 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `glm5next_router_gpu` | true | 9 | 2 values | auto: GPU kernels | **removed**: constant |
| `hc_ggml` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `host_ram_gb` | 0.0 | 56 | 19 values | becomes `ram_limit` |  |
| `host_ram_reserve` | - | 2 | one value everywhere | fold into `ram_limit` | step 1b: family default |
| `host_ram_startup_margin_gib` | 0.0 | 20 | 3 values | fold into `ram_limit` | needs the planner |
| `inkling_draft_checkpoint` | - | 0 | never set | fold into `spec_type` | **merged**: now `spec_draft_model` |
| `inkling_expert_placement` | - | 0 | never set | auto: files beside the model | step 6: a feature, merge it |
| `io_uring` | false | 53 | 2 values | auto: storage and read-ahead | **removed**: the model family decides |
| `io_uring_workers` | 8 | 0 | never set | fold into `threads` | **removed** |
| `log_level` | INFO | 51 | always the default | keep |  |
| `log_path` | - | 25 | 19 values | keep |  |
| `max_new_tokens` | 1024 | 60 | 19 values | request field, server default |  |
| `mem_guard` | true | 14 | always the default | move to `[advanced]` | **removed**: constant, always on |
| `mem_guard_poll_ms` | 500 | 29 | always the default | move to `[advanced]` | **removed**: constant |
| `mem_guard_stop_mb` | 10240 | 35 | 5 values | move to `[advanced]` | **removed**: it never had an effect |
| `mem_guard_swapout_mib_s` | 64.0 | 15 | one value everywhere | move to `[advanced]` |  |
| `mem_guard_warn_mb` | 32768 | 35 | 4 values | auto: 1.5 x the guard's limit | **removed** 2026-12-27 |
| `mirror_coverage_file` | - | 0 | never set | move to `[advanced]` |  |
| `mirror_model_path` | - | 3 | 2 values | move to `[advanced]` |  |
| `model_path` | - | 60 | 30 values | becomes `model` |  |
| `moe_expert_bf16_gemm` | false | 0 | never set | auto: GPU kernels | **removed**: constant |
| `moe_ggml_device` | -1 | 14 | 2 values | fold into `devices` | needs the planner |
| `moe_ggml_gpu_router` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `moe_ggml_mul_mat_id` | false | 33 | 2 values | auto: GPU kernels | **removed**: the model family decides |
| `moe_ggml_planar_copies` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `moe_ggml_shared_expert` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `moe_gpu_accum` | false | 45 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `moe_prefill_batched` | false | 9 | 2 values | auto: GPU kernels | **removed**: the model family decides |
| `moe_prefill_stream` | false | 0 | never set | auto: GPU kernels | **removed** |
| `moe_prefill_stream_chunk` | 32 | 0 | never set | auto: GPU kernels | **removed** |
| `move_on_promotion` | true | 38 | 2 values | auto: expert cache | **removed**: the model family decides |
| `mtp_draft_device` | -1 | 1 | one value everywhere | keep as `spec_draft_device` | done: `spec_draft_device` |
| `mtp_graph` | true | 6 | always the default | fold into `spec_type` | **removed**: constant |
| `omp_max_threads` | 0 | 54 | 5 values | becomes `threads` |  |
| `pilot_widen_all_tokens` | false | 0 | never set | auto: storage and read-ahead | **removed** |
| `pin_core_gpu_top_n` | 0 | 0 | never set | fold into `devices` | **removed**: constant |
| `pin_file` | .zeromoe_usage | 53 | 21 values | becomes `usage_file` |  |
| `pin_global_floor_per_layer` | 1 | 38 | 2 values | auto: expert cache | **removed**: constant |
| `pin_global_tiers` | false | 22 | one value everywhere | auto: expert cache | **removed**: the model family decides |
| `pin_ram_fraction` | 0.0 | 51 | 5 values | fold into `ram_limit` | needs the planner |
| `pin_strategy` | per_layer_topk | 39 | one value everywhere | auto: expert cache | **removed**: the model family decides |
| `pin_threshold` | 8 | 37 | 3 values | auto: expert cache | **removed**: the model family decides |
| `pin_topk_per_layer` | 0 | 42 | 3 values | auto: expert cache | **removed**: the model family decides |
| `pin_vram_lru_fraction` | 0.0 | 51 | 5 values | fold into `vram_reserve` | needs the planner |
| `pinned_vram_capacity` | 1024 | 53 | 11 values | fold into `vram_reserve` | needs the planner |
| `predict_gpu1_cap_per_layer` | 1 | 7 | always the default | fold into `devices` | **removed** |
| `predict_gpu1_rank_end` | -1 | 7 | one value everywhere | fold into `devices` | **removed**: GLM-5.3: 4 |
| `predict_gpu1_rank_start` | -1 | 7 | always the default | fold into `devices` | **removed** |
| `prefetch_attn_pilot` | false | 20 | always the default | auto: storage and read-ahead | **removed** |
| `prefetch_attn_pilot_k` | 8 | 1 | always the default | auto: storage and read-ahead | **removed** |
| `prefetch_pilot_depth` | 1 | 13 | always the default | auto: storage and read-ahead | **removed** |
| `prefetch_pilot_k` | 8 | 25 | 2 values | auto: storage and read-ahead | **removed**: the model family decides |
| `prefetch_pilot_k_adaptive` | false | 21 | one value everywhere | auto: storage and read-ahead | **removed**: the model family decides |
| `prefetch_pilot_k_adaptive_min_samples` | 30 | 21 | always the default | auto: storage and read-ahead | **removed** |
| `prefetch_pilot_k_adaptive_threshold` | 0.50 | 21 | always the default | auto: storage and read-ahead | **removed** |
| `prefetch_pilot_k_depth2` | 8 | 2 | one value everywhere | auto: storage and read-ahead | **removed**: constant |
| `prefetch_pilot_k_per_layer` | - | 0 | never set | auto: storage and read-ahead | **removed** |
| `prefetch_widen_all_tokens` | false | 0 | never set | auto: storage and read-ahead | **removed** |
| `prefetch_worker_threads` | 2 | 53 | 3 values | fold into `threads` | **removed**: follows `omp_max_threads` |
| `prefill_batch_tokens` | 0 | 3 | 3 values | move to `[advanced]` |  |
| `prefill_hint_order_by_earliest_token` | true | 0 | never set | auto: storage and read-ahead | **removed** |
| `prefill_pin_file` | - | 50 | 17 values | fold into `usage_file` | needs the planner |
| `prefill_retention_decay` | true | 0 | never set | auto: expert cache | **removed** |
| `prefill_retention_flat_cut` | 0.636 | 0 | never set | auto: expert cache | **removed** |
| `prefill_retention_min_demand` | 1 | 0 | never set | auto: expert cache | **removed** |
| `prefill_retention_peaky_cut` | 0.693 | 0 | never set | auto: expert cache | **removed** |
| `prefill_retention_top_n` | 0 | 0 | never set | auto: expert cache | **removed** |
| `prefill_retention_weight` | 0 | 0 | never set | auto: expert cache | **removed** |
| `prefill_warm_via_prefetcher` | false | 16 | one value everywhere | auto: storage and read-ahead | **removed**: the model family decides |
| `prefill_window_cap` | false | 14 | one value everywhere | fold into `vram_reserve` | **removed**: on for both GLM families |
| `prefill_window_extra_gb` | 8.0 | 14 | one value everywhere | fold into `vram_reserve` | **removed**: constant 12 |
| `promote_hit_threshold` | 1 | 36 | 3 values | auto: expert cache | **removed**: the model family decides |
| `prompt_cache` | false | 25 | always the default | auto: prompt cache | step 3: used by a local config, script or recorded result |
| `qwen4exp_cold_gpu_assist_slots` | 0 | 0 | never set | fold into `moe_offload` | **removed**: constant |
| `qwen4exp_cpu_fused_grouped` | false | 11 | one value everywhere | fold into `moe_offload` | **removed**: the model family decides |
| `qwen4exp_cpu_ggml_moe` | false | 11 | one value everywhere | fold into `moe_offload` | **removed**: the model family decides |
| `qwen4exp_cpu_gpu_overlap` | false | 11 | one value everywhere | fold into `moe_offload` | **removed**: the model family decides |
| `qwen4exp_cpu_gpu_overlap_max_layers` | 16 | 11 | one value everywhere | fold into `moe_offload` | **removed**: the model family decides |
| `qwen4exp_cpu_offload` | false | 10 | always the default | fold into `moe_offload` | **removed**: constant |
| `qwen4exp_cpu_offload_layers` | - | 10 | always the default | fold into `moe_offload` | **removed**: constant |
| `qwen4exp_cpu_offload_ring_slots` | 2 | 0 | never set | fold into `moe_offload` | **removed** |
| `qwen4exp_cpu_shared_device` | false | 11 | one value everywhere | fold into `devices` | **removed**: the model family decides |
| `qwen4exp_cpu_strided_grouped` | false | 11 | one value everywhere | fold into `moe_offload` | **removed**: the model family decides |
| `qwen4exp_decode_batch_stage` | false | 0 | never set | auto: GPU kernels | **removed**: constant |
| `qwen4exp_decode_cpu_threads` | 0 | 0 | never set | fold into `threads` | **removed**: constant, follows the thread count |
| `qwen4exp_decode_device_hc` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `qwen4exp_decode_ggml_moe` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `qwen4exp_full_graph` | true | 1 | always the default | auto: GPU kernels | **removed**: constant |
| `qwen4exp_full_graph_decode` | true | 1 | always the default | auto: GPU kernels | **removed**: constant |
| `qwen4exp_gdn_conv_gpu` | false | 11 | one value everywhere | auto: GPU kernels | **removed**: the model family decides |
| `qwen4exp_gpu_stage_enabled` | false | 10 | always the default | auto: GPU kernels | **removed**: constant |
| `qwen4exp_gpu_stage_layers` | - | 10 | always the default | auto: GPU kernels | **removed**: constant |
| `qwen4exp_graph_expert_vram_budget_gb` | 0.0 | 1 | one value everywhere | fold into `vram_reserve` | step 1b: family default |
| `qwen4exp_option_b_concentrated_only` | false | 0 | never set | auto: expert cache | **removed** |
| `qwen4exp_option_b_disable_legacy_cache` | false | 0 | never set | auto: expert cache | **removed** |
| `qwen4exp_option_b_fill_vram` | false | 0 | never set | auto: expert cache | **removed** |
| `qwen4exp_option_b_global_floor_per_layer` | 1 | 10 | always the default | auto: expert cache | **removed** |
| `qwen4exp_option_b_global_top_k` | 0 | 10 | 4 values | auto: expert cache | needs the planner |
| `qwen4exp_option_b_global_top_k_auto` | false | 0 | never set | auto: expert cache | **removed**: constant |
| `qwen4exp_option_b_layer` | -1 | 11 | always the default | auto: expert cache | **removed**: constant |
| `qwen4exp_option_b_max_layers` | 0 | 0 | never set | auto: expert cache | **removed** |
| `qwen4exp_option_b_min_coverage` | 0.80f | 11 | always the default | auto: expert cache | **removed** |
| `qwen4exp_option_b_right_size_top_n` | false | 10 | always the default | auto: expert cache | **removed**: constant |
| `qwen4exp_option_b_selected_layers` | - | 10 | 3 values | auto: every expert layer this host runs | done 2026-12-27 |
| `qwen4exp_option_b_stage_count` | 1 | 11 | always the default | auto: expert cache | **removed** |
| `qwen4exp_option_b_stage_expert` | -1 | 11 | always the default | auto: expert cache | **removed** |
| `qwen4exp_option_b_top_n` | 0 | 11 | 2 values | auto: the model's expert count | done 2026-12-27 |
| `qwen4exp_prefill_state_handoff` | false | 1 | one value everywhere | constant: off | done 2026-12-27, measured |
| `qwen4exp_router_pilot` | false | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_router_pilot_k` | 10 | 0 | never set | auto: storage and read-ahead | **removed** |
| `qwen4exp_router_pilot_predict_layers` | - | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_router_pilot_prefetch` | false | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_router_pilot_prefetch_exclude_layers` | - | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_router_pilot_prefetch_k` | 0 | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_router_pilot_skip_fully_cached` | false | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_router_pilot_skip_prefetch_excluded_layers` | false | 0 | never set | auto: storage and read-ahead | **removed**: constant |
| `qwen4exp_sparse_attention` | false | 1 | always the default | auto: GPU kernels | step 3: used by a local config, script or recorded result |
| `qwen4exp_track_router_usage` | false | 10 | always the default | move to `[advanced]` |  |
| `ram_cache_layer_adaptive` | false | 26 | 2 values | fold into `ram_limit` | **removed**: GLM-5.3: on |
| `ram_cache_total_experts` | 0 | 27 | 5 values | fold into `ram_limit` | needs the planner |
| `ram_copy_reclaim_threshold` | 0.0 | 0 | never set | fold into `ram_limit` | **removed** |
| `ram_pin_eager_preregister` | false | 0 | never set | fold into `ram_limit` | **removed** |
| `ram_pinned_budget_gb` | 0.0 | 54 | 16 values | fold into `ram_limit` | needs the planner |
| `ram_preload_all_experts` | false | 56 | 2 values | auto: expert cache | needs the planner |
| `ram_vram_promote_adaptive` | false | 19 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_adaptive_threshold` | 0.30 | 0 | never set | auto: expert cache | **removed** |
| `ram_vram_promote_dynamic_cold_start_k` | 2 | 7 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_dynamic_k_floor` | 0 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_k_tier1` | 1 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_k_tier2` | 2 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_k_tier3` | 3 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_k_tier4` | 4 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_layer` | false | 7 | one value everywhere | auto: expert cache | **removed**: GLM-5.3: on |
| `ram_vram_promote_dynamic_min_samples` | 30 | 7 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_dynamic_threshold_1` | 0.50 | 7 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_dynamic_threshold_2` | 0.70 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_threshold_3` | 0.80 | 7 | one value everywhere | auto: expert cache | **removed**: constant |
| `ram_vram_promote_dynamic_threshold_4` | 0.90 | 7 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_layer_gate` | false | 28 | 2 values | auto: expert cache | **removed**: on with `ram_vram_promote_top_k` |
| `ram_vram_promote_layer_gate_min_samples` | 30 | 20 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_layer_gate_threshold` | 0.65 | 20 | always the default | auto: expert cache | **removed** |
| `ram_vram_promote_layer_gate_top_fraction` | 0.0 | 19 | one value everywhere | auto: expert cache | **removed**: constant 0.3 |
| `ram_vram_promote_min_samples` | 30 | 0 | never set | auto: expert cache | **removed** |
| `ram_vram_promote_top_k` | 0 | 20 | 2 values | auto: expert cache | **removed**: the model family decides |
| `raw_prompt` | false | 13 | 2 values | move to `[advanced]` |  |
| `reactive_promote_gpu1_every_n` | 0 | 7 | always the default | fold into `devices` | **removed** |
| `reasoning_effort` | max | 10 | 2 values | request field, server default |  |
| `repeat_penalty` | 1.0f | 0 | never set | request field, server default |  |
| `require_full_moe_residency` | false | 18 | 2 values | auto: expert cache | needs the planner |
| `spec_dflash2_config` | - | 0 | never set | fold into `spec_type` | **automatic**: `config.json` beside the draft |
| `spec_dflash2_gate` | - | 0 | never set | keep as `spec_draft_p_min` | done: `spec_draft_p_min` |
| `spec_dflash2_weights` | - | 0 | never set | fold into `spec_type` | **removed**: constant |
| `spec_draft_model` | - | 6 | 3 values | keep |  |
| `spec_draft_n_max` | - | 12 | 3 values | move to `[advanced]` |  |
| `spec_draft_vocab` | - | 0 | never set | fold into `spec_type` | step 6: a feature, merge it |
| `spec_follow_dump` | - | 0 | never set | test file `ZEROMOE_GENERATED_TOKEN_FILE` | done 2026-12-27 |
| `spec_follow_tokens` | - | 0 | never set | test file `ZEROMOE_TEACHER_FORCE_TOKEN_FILE` | done 2026-12-27 |
| `spec_mtp_gate` | - | 0 | never set | keep as `spec_draft_p_min` | done: `spec_draft_p_min` |
| `spec_type` | - | 16 | 2 values | keep |  |
| `speculative_active_layer_max_k` | 2 | 7 | one value everywhere | auto: expert cache | **removed**: GLM-5.3: 4 |
| `speculative_active_layer_promote_on_confirm` | false | 7 | always the default | auto: expert cache | **removed** |
| `speculative_promote_to_active_layer` | false | 26 | one value everywhere | auto: expert cache | **removed**: the model family decides |
| `system_prompt` | - | 0 | never set | request field, server default |  |
| `temperature` | 0.7f | 58 | 3 values | request field, server default |  |
| `top_k` | 0 | 0 | never set | request field, server default |  |
| `top_p` | 0.90f | 54 | 2 values | request field, server default |  |
| `unpacked_expert_format` | false | 0 | never set | auto: files beside the model | **automatic**: read from the model file |
| `use_active_layer_area` | true | 56 | 2 values | auto: expert cache | needs the planner |
| `vram_cache_full_layer_prefix` | 0 | 7 | 2 values | auto: expert cache | needs the planner |
| `vram_evict_demote_to_ram` | false | 34 | 2 values | auto: expert cache | **removed**: the model family decides |
| `vram_min_free_mb` | 256 | 7 | always the default | fold into `vram_reserve` | **removed** |
| `vram_preload_prefix_layers` | 0 | 7 | 2 values | auto: expert cache | **removed**: same as `vram_cache_full_layer_prefix` |
| `vram_reserve` | - | 0 | never set | keep |  |
