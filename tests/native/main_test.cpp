#include "native_tests.hpp"


int main(int argc, char **argv) {
    // The engine configures the host-memory admission ledger at startup (EngineRunner::init_host_and_gpu). Without a
    // startup snapshot the guard fails closed and refuses every pinned/staging buffer, which made the GPU tests that
    // stage through pinned host memory fail. 0 = auto (no explicit process cap).
    MemoryGuard::configure_host_budget(0);
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--glm53-dir") {
            if (i + 1 >= argc) {
                std::cerr << "--glm53-dir requires a path\n";
                return 2;
            }
            test_glm53_dir() = argv[++i];
        } else if (arg.rfind("--glm53-dir=", 0) == 0) {
            test_glm53_dir() = arg.substr(sizeof("--glm53-dir=") - 1);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: zeromoe_tests [--bench] [--glm53-dir <path>]\n"
                         "  --bench            Run optional CPU throughput and THP benchmarks\n"
                         "  --glm53-dir <path> Directory holding the GLM-5.3 real-model fixtures\n";
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg
                      << " (use --help)\n";
            return 2;
        }
    }
    if (std::getenv("ZEROMOE_TEST_ONLY_CPU_IQ_MATMUL"))
        return test_cpu_iq_matmul_paths() ? 0 : 1;
    if (std::getenv("ZEROMOE_TEST_ONLY_AVX512_DEQUANT_IQ"))
        return test_avx512_dequant_iq() ? 0 : 1;
    if (std::getenv("ZEROMOE_TEST_ONLY_DSPARK_CONFIG"))
        return test_dspark_config() ? 0 : 1;
    if (std::getenv("ZEROMOE_TEST_ONLY_COMPACT_VRAM"))
        return test_compact_vram_slot_planner() ? 0 : 1;
    if (!test_spec_taps()) return 1;
    if (!test_graph_config()) return 1;
    if (!test_qwen_q2_0_vnni_kernel()) return 1;
    std::cout << "========================================\n";
    std::cout << "  ZeroMoE Native Test Harness\n";
    std::cout << "========================================\n";

    if (std::getenv("ZEROMOE_TEST_ONLY_QWEN_STATE_HANDOFF_CONFIG")) {
        return test_qwen_prefill_state_handoff_config() ? 0 : 1;
    }

    // Diagnostic-only escape hatch (2026-09-10): run just Test 35 in
    // isolation so compute-sanitizer's overhead is tractable -- the full
    // suite's CPU-only tests dominate wall time and add nothing to a
    // race-condition investigation scoped to GgmlQwenSharedRunner.
    if (std::getenv("ZEROMOE_TEST_ONLY_35")) {
        bool ok = test_qwen_shared_expert_runner();
        return ok ? 0 : 1;
    }
    if (std::getenv("ZEROMOE_TEST_ONLY_36")) {
        bool ok = test_qwen_hc_runner();
        return ok ? 0 : 1;
    }
    if (std::getenv("ZEROMOE_TEST_ONLY_37")) {
        bool ok = test_qwen_hc_runner_q8_exact();
        return ok ? 0 : 1;
    }
    if (std::getenv("ZEROMOE_TEST_ONLY_QWEN_CPU_BENCH")) {
        bool ok = bench_qwen_cpu_moe();
        return ok ? 0 : 1;
    }
    test_cpu_matrix_ops();
    test_graph_initializer();
    test_attention_extraction();
    test_cuda_execution();
    bool fused_kernels_ok = test_cuda_fused_kernels();
    bool avx512_dequant_ok = test_avx512_dequant();
    bool avx512_dequant_iq_ok = test_avx512_dequant_iq();
    bool cpu_iq_matmul_ok = test_cpu_iq_matmul_paths();
    bool qwen_cpu_moe_graph_ok = test_qwen_cpu_moe_graph();
    bool qwen_cpu_moe_iq1m_graph_ok = test_qwen_cpu_moe_iq1m_graph();
    bool qwen_cpu_moe_mixed_strided_graph_ok =
        test_qwen_cpu_moe_mixed_strided_graph();
    bool qwen_cpu_moe_iq2_strided_graph_ok =
        test_qwen_cpu_moe_iq2_strided_graph();
    // Test 8 is throughput-only (no pass/fail verdict, see its own header
    // comment) and runs many timed dequant/matmul passes -- by far the
    // slowest thing in this binary, and irrelevant to every other test's
    // pass/fail verdict. Skipped by default so a normal `make test`/targeted
    // re-run (e.g. Test 11's real-expert comparison via
    // ZEROMOE_REAL_EXPERT_BIN/ZEROMOE_REAL_ACTIVATION_BIN) stays fast;
    // set zeromoe_tests --bench to opt into the CPU throughput and THP benchmark suite.
    if (run_bench) {
        bench_cpu_dequant_matmul();
        bench_qabsorb_cpu_vs_gpu();
        bench_iq2xxs_vnni_prototype();
        bench_iq3xxs_avx2_prototype();
        bench_q3k_cpu_only();
#ifdef __linux__
        bench_q3k_thp_cpu_only();
#endif
    } else {
        std::cout << "\n[Test 8] SKIPPED by default (pass --bench to run CPU benchmarks)\n";
    }
    bool bf16_dense_ok = test_bf16_cublas_dense_matmul();
    bool bf16_matched_dense_ok = test_bf16_matched_cublas_dense_matmul();
    bool bf16_batched_qabsorb_ok = test_bf16_batched_qabsorb();
    bool score_gpu_ok = test_score_gpu();
    bool score_gpu_nope_only_ok = test_score_gpu_nope_only();
    bool wuv_batched_gpu_ok = test_wuv_batched_gpu();
    bool wuv_int8_batched_gpu_ok = test_wuv_int8_batched_gpu();
    bool wuv_int8_batched_prefill_ok = test_wuv_int8_batched_gpu_prefill();
    bool expert_gpu_accum_ok = test_expert_gpu_accum();
    bool dense_bf16_kquant_ok = test_dense_bf16_kquant();
    bool gdn_conv1d_gpu_ok = test_gdn_conv1d_gpu();
    bool gdn_conv_fused_ok = test_gdn_conv_fused();
    bool qwen_shared_expert_ok = test_qwen_shared_expert_runner();
    bool qwen_hc_runner_ok = test_qwen_hc_runner();
    bool qwen_hc_q8_exact_ok = test_qwen_hc_runner_q8_exact();
    bool score_gpu_prefill_ok = test_score_gpu_prefill();
    bool wuv_batched_prefill_ok = test_wuv_batched_gpu_prefill();
    bool real_expert_iq2xxs_ok = test_real_expert_iq2xxs_dequant();
    bool mixed_precision_layer_ok = test_mixed_precision_layer();
    bool unpacked_relaxed_check_ok = test_unpacked_format_relaxed_check();
    bool slab_bytes_max_ok = test_compute_expert_slab_bytes_max();
    bool compact_vram_planner_ok = test_compact_vram_slot_planner();
    bool mixed_quant_slot_stride_ok = test_mixed_quant_slot_stride();
    bool ram_async_source_hold_ok = test_ram_async_source_hold();
    bool ram_preload_history_retention_ok = test_ram_preload_history_retention();
    bool vram_mixed_sizes_ok = test_vram_cache_mixed_sizes();
    bool upload_async_pinned_src_ok = test_upload_async_already_pinned_src();
    bool glm5next_kda_gpu_ok = test_glm5next_kda_gpu();
    bool glm5next_router_gpu_ok = test_glm5next_router_gpu();
    bool glm5next_dense_projection_fusion_ok =
        test_glm5next_dense_projection_fusion();
    bool gpu_device_allowlist_ok = test_gpu_device_allowlist();
    bool qwen_state_handoff_config_ok = test_qwen_prefill_state_handoff_config();

    std::cout << "========================================\n";
    if (!fused_kernels_ok) {
        std::cout << "❌ CUDA fused kernel correctness test FAILED -- see [Test 5] output above.\n";
        return 1;
    }
    if (!avx512_dequant_ok) {
        std::cout << "❌ AVX-512 dequant correctness test FAILED -- see [Test 6] output above.\n";
        return 1;
    }
    if (!avx512_dequant_iq_ok) {
        std::cout << "❌ AVX-512 IQ dequant correctness test FAILED -- see [Test 7] output above.\n";
        return 1;
    }
    if (!cpu_iq_matmul_ok) {
        std::cout << "❌ CPU IQ1_M/IQ2_XXS/IQ3_XXS matmul test FAILED -- see [Test 7b] output above.\n";
        return 1;
    }
    if (!qwen_cpu_moe_graph_ok) {
        std::cout << "❌ Qwen persistent CPU GGML MoE graph test FAILED -- see [Test 7c] output above.\n";
        return 1;
    }
    if (!qwen_cpu_moe_iq1m_graph_ok) {
        std::cout << "❌ Qwen IQ1_M CPU GGML MoE graph test FAILED -- see [Test 7d] output above.\n";
        return 1;
    }
    if (!qwen_cpu_moe_mixed_strided_graph_ok) {
        std::cout << "❌ Qwen mixed-type strided CPU GGML MoE graph test FAILED -- see [Test 7e] output above.\n";
        return 1;
    }
    if (!qwen_cpu_moe_iq2_strided_graph_ok) {
        std::cout << "❌ Qwen IQ2_XXS strided CPU GGML MoE graph test FAILED -- see [Test 7f] output above.\n";
        return 1;
    }
    if (!bf16_dense_ok) {
        std::cout << "❌ Test 9: cuBLAS unexpectedly ACCEPTED the mismatched-type call AND produced a "
                     "wrong result -- see [Test 9] output above (this is not the normal 'rejected as "
                     "expected' outcome).\n";
        return 1;
    }
    if (!bf16_matched_dense_ok) {
        std::cout << "❌ BF16 matched-precision cuBLAS dense matmul correctness test FAILED -- see [Test 10] output above.\n";
        return 1;
    }
    if (!bf16_batched_qabsorb_ok) {
        std::cout << "❌ BF16 strided-batched qabsorb correctness test FAILED -- see [Test 12] output above.\n";
        return 1;
    }
    if (!score_gpu_prefill_ok) {
        std::cout << "❌ Score GPU prefill (S>1, causal mask) correctness test FAILED -- see [Test 16] output above.\n";
        return 1;
    }
    if (!wuv_batched_prefill_ok) {
        std::cout << "❌ WUV batched prefill (S>1 scatter) correctness test FAILED -- see [Test 17] output above.\n";
        return 1;
    }
    if (!score_gpu_ok) {
        std::cout << "❌ Score GPU path correctness test FAILED -- see [Test 13] output above.\n";
        return 1;
    }
    if (!score_gpu_nope_only_ok) {
        std::cout << "❌ Score GPU nope-only/DSA path FAILED -- see [Test 33] output above.\n";
        return 1;
    }
    if (!wuv_batched_gpu_ok) {
        std::cout << "❌ WUV batched GPU path correctness test FAILED -- see [Test 14] output above.\n";
        return 1;
    }
    if (!wuv_int8_batched_gpu_ok) {
        std::cout << "❌ WUV int8 batched GPU path correctness test FAILED -- see [Test 15] output above.\n";
        return 1;
    }
    if (!dense_bf16_kquant_ok) {
        std::cout << "❌ Dense BF16 Q5_K/Q6_K path FAILED -- see [Test 27] output above.\n";
        return 1;
    }
    if (!gdn_conv1d_gpu_ok) {
        std::cout << "❌ GDN causal conv1d+SiLU GPU path FAILED -- see [Test 28] output above.\n";
        return 1;
    }
    if (!gdn_conv_fused_ok) {
        std::cout << "❌ GDN proj+conv1d fused GPU path FAILED -- see [Test 29] output above.\n";
        return 1;
    }
    if (!qwen_shared_expert_ok) {
        std::cout << "❌ Qwen4Exp shared-expert GGML runner FAILED -- see [Test 35] output above.\n";
        return 1;
    }
    if (!qwen_hc_runner_ok) {
        std::cout << "❌ Qwen4Exp HC GGML runner FAILED -- see [Test 36] output above.\n";
        return 1;
    }
    if (!qwen_hc_q8_exact_ok) {
        std::cout << "❌ Qwen4Exp HC exact Q8_0 path FAILED -- see [Test 37] output above.\n";
        return 1;
    }
    if (!expert_gpu_accum_ok) {
        std::cout << "❌ MoE GPU-side expert accumulation FAILED -- see [Test 26] output above.\n";
        return 1;
    }
    if (!wuv_int8_batched_prefill_ok) {
        std::cout << "❌ WUV int8 batched GPU path FAILED at S>1 -- see [Test 22] output above.\n";
        return 1;
    }
    if (!real_expert_iq2xxs_ok) {
        std::cout << "❌ Real-Data IQ2_XXS dequant consistency test FAILED -- see [Test 11] output above.\n";
        return 1;
    }
    if (!mixed_precision_layer_ok) {
        std::cout << "❌ Mixed-precision-within-one-layer test FAILED -- see [Test 18] output above.\n";
        return 1;
    }
    if (!unpacked_relaxed_check_ok) {
        std::cout << "❌ sanity_check_unpacked_format() relaxation test FAILED -- see [Test 19] output above.\n";
        return 1;
    }
    if (!slab_bytes_max_ok) {
        std::cout << "❌ compute_expert_slab_bytes() max-size test FAILED -- see [Test 20] output above.\n";
        return 1;
    }
    if (!compact_vram_planner_ok) {
        std::cout << "❌ compact VRAM slot planner test FAILED -- see [Test 20b] output above.\n";
        return 1;
    }
    if (!mixed_quant_slot_stride_ok) {
        std::cout << "❌ mixed-quant shared slot stride test FAILED -- see its [Test 20c] output above.\n";
        return 1;
    }
    if (!ram_async_source_hold_ok) {
        std::cout << "❌ RAM async source hold test FAILED -- see [Test 20c] output above.\n";
        return 1;
    }
    if (!ram_preload_history_retention_ok) {
        std::cout << "❌ RAM preload history-retention test FAILED -- see its [Test] output above.\n";
        return 1;
    }
    if (!vram_mixed_sizes_ok) {
        std::cout << "❌ VRAM cache mixed-sizes test FAILED -- see [Test 21] output above.\n";
        return 1;
    }
    if (!upload_async_pinned_src_ok) {
        std::cout << "❌ upload_expert_async already-pinned-source test FAILED -- see [Test 23] output above.\n";
        return 1;
    }
    if (!glm5next_kda_gpu_ok) {
        std::cout << "❌ GLM5NEXT KDA GPU path FAILED -- see [Test 30] output above.\n";
        return 1;
    }
    if (!glm5next_router_gpu_ok) {
        std::cout << "❌ GLM5NEXT native router GPU path FAILED -- see [Test 31] output above.\n";
        return 1;
    }
    if (!glm5next_dense_projection_fusion_ok) {
        std::cout << "❌ GLM5NEXT KDA dense projection fusion FAILED -- see [Test 34] output above.\n";
        return 1;
    }
    if (!gpu_device_allowlist_ok) {
        std::cout << "❌ GPU config allow-list test FAILED -- see [Test 32] output above.\n";
        return 1;
    }
    if (!qwen_state_handoff_config_ok) {
        std::cout << "❌ Qwen prefill state handoff config test FAILED.\n";
        return 1;
    }
    std::cout << "✅ All core engine tests passed successfully!\n";
    return 0;
}
