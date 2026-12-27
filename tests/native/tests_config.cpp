#include <tuple>
// Native test harness: tests_config (split from tests/native/main_test.cpp).
#include "native_tests.hpp"

// Test 32: a config allow-list must prevent an omitted physical adapter from
// becoming an ExpertVault. This is intentionally a topology-only test: it
// creates streams but no model, RAM tier, or expert cache allocation.
bool test_gpu_device_allowlist() {
    std::cout << "[Test 32] GPU config allow-list (omitted adapters stay unused)...\n";
    CudaManager gpu;
    gpu.topology.configured_device_ids = {0};
    if (!gpu.initialize()) {
        std::cout << "  -> Skipped (No CUDA Device Found on system)\n";
        return true;
    }
    bool ok = gpu.topology.core_gpu >= 0 &&
              gpu.topology.devices[(size_t)gpu.topology.core_gpu].id == 0 &&
              gpu.topology.vault_gpus.size() == 1 &&
              gpu.topology.vault_gpus[0] == gpu.topology.core_gpu;
    for (const auto& dev : gpu.topology.devices) {
        if (dev.id == 0) {
            ok = ok && dev.role == GpuRole::CoreEngine;
        } else {
            ok = ok && dev.role == GpuRole::Unused;
        }
    }
    std::cout << "  -> " << (ok ? "PASSED" : "FAILED")
              << " (configured IDs={0}, physical devices="
              << gpu.topology.devices.size() << ")\n";
    return ok;
}

bool test_config_file() {
    std::cout << "[Test] Config file: values, old names, removed settings...\n";
    char config_path[] = "/tmp/zeromoe_state_handoff_config_XXXXXX";
    const int config_fd = mkstemp(config_path);
    if (config_fd < 0)
        return false;
    close(config_fd);
    bool ok = true;
    // kv_cache_type: the trained formats, one format for every part, or one per part.
    for (const auto &[line, window, index] : {std::tuple{"", "f8_e4m3", "mxfp4"}, std::tuple{"kv_cache_type = \"turboquant5\"\n", "turboquant5", "turboquant5"},
                                              std::tuple{"kv_cache_type = \"f8_e4m3/turboquant5/iq4_nl\"\n", "f8_e4m3", "iq4_nl"}}) {
        std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\n" << line << "[advanced]\nmem_guard_swapout_mib_s = 99.0\nmem_guard_stop_mb = 3072\npin_threshold = 3\n";
        EngineConfig config;
        ok = config.load(config_path) && config.dsv41_kv_window_format == window && config.dsv41_kv_index_format == index &&
             config.mem_guard_swapout_mib_s == 99.0 && config.pin_threshold == 8 && ok;  // a retired name is ignored
    }
    std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\nkv_cache_type = \"f8_e4m3/mxfp4\"\n";
    EngineConfig two_parts;
    ok = !two_parts.load(config_path) && ok;
    std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\nmoe_cache_cpu_share = 0.25\nspec_dflash2_gate = 0.38\n"
                                  "graph_mtp_cpu_experts = true\nmtp_draft_device = 1\n";
    EngineConfig kept;  // a file that does not name an automatic value must not reset it
    ok = kept.load(config_path, [](EngineConfig &c) {
             c.qwen4exp_option_b_global_top_k = 99;
             c.prefill_batch_tokens = 1234;
         }) && kept.qwen4exp_option_b_global_top_k == 99 &&
         kept.prefill_batch_tokens == 1234 && ok;
    EngineConfig overrides;
    ok = overrides.load(config_path) && overrides.moe_cache_cpu_share == 0.25 && overrides.spec_draft_p_min == 0.38 &&
         overrides.spec_draft_cpu_moe == 1 && overrides.mtp_draft_device == 1 && ok;
    for (const char *name : {"spec_draft_device", "mtp_draft_device", "dspark_device"}) {
        std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\n" << name << " = 1\n";
        EngineConfig draft;
        ok = draft.load(config_path) && draft.mtp_draft_device == 1 && ok;
    }
    // The earlier two-host draft settings: the draft keeps working under its new name, the rest is ignored.
    std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\ndspark_master_draft = \"/a/draft.gguf\"\ndspark_threshold = 0.55\ndspark_pipe = true\n";
    EngineConfig old_draft;
    ok = old_draft.load(config_path) && old_draft.dspark_model_path == "/a/draft.gguf" && zeromoe::is_retired_setting("dspark_threshold") && ok;
    for (const char *line : {"cluster_layer_range = \"20:43\"\n", "cluster_layer_lo = 20\ncluster_layer_hi = 43\n"}) {
        std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\nexpert_pack = \"/a/gate_up.zmx, /b/down.zmx\"\n" << line;
        EngineConfig two_hosts;
        ok = two_hosts.load(config_path) && two_hosts.cluster_layer_lo == 20 && two_hosts.cluster_layer_hi == 43 &&
             two_hosts.expert_pack_gate_up == "/a/gate_up.zmx" && two_hosts.expert_pack_down == "/b/down.zmx" && ok;
    }
    for (const char *line : {"cluster_layer_range = \"43:20\"\n", "cluster_layer_range = \"20\"\n", "expert_pack = \"one.zmx\"\n", "moe_cache_cpu_share = 1.5\n", "spec_draft_p_min = 1.0\n", "spec_draft_cpu_moe = \"maybe\"\n"}) {
        std::ofstream(config_path) << "model_path = \"/test/model.gguf\"\n" << line;
        EngineConfig wrong;
        ok = !wrong.load(config_path) && ok;
    }
    ok = zeromoe::is_user_setting("context_size") && !zeromoe::is_user_setting("mem_guard_swapout_mib_s") && zeromoe::is_retired_setting("pin_threshold") && ok;
    EngineConfig::write_starter(config_path);
    EngineConfig sample;
    ok = sample.load(config_path) && ok;
    std::remove(config_path);
    std::cout << "  -> " << (ok ? "PASSED" : "FAILED") << "\n";
  return ok;
}


bool test_graph_config() {
    std::cout << "[Test] graph_config env readers and registry...\n";
    namespace gc = zeromoe::graphcfg;
    const char *k = "ZEROMOE_TEST_GRAPH_CONFIG_KNOB";
    unsetenv(k);
    bool ok = !gc::present(k) && !gc::flag_on(k) && gc::flag_unless_off(k) &&
              gc::integer(k, 7) == 7 && gc::real(k, 1.5) == 1.5 &&
              gc::path(k) == nullptr;
    setenv(k, "1", 1);
    ok = ok && gc::present(k) && gc::flag_on(k) && gc::flag_unless_off(k) &&
         gc::integer(k, 7) == 1 && std::string(gc::env(k)) == "1";
    setenv(k, "0", 1);
    ok = ok && !gc::flag_on(k) && !gc::flag_unless_off(k) && gc::integer(k, 7) == 0;
    setenv(k, "12x", 1);  // strict whole-string parse, falls back to default
    ok = ok && gc::integer(k, 7) == 7;
    setenv(k, "", 1);     // empty is "set" for present() but not for path()
    ok = ok && gc::present(k) && gc::path(k) == nullptr && gc::integer(k, 9) == 9;
    setenv(k, "2.5", 1);
    ok = ok && gc::real(k, 0.0) == 2.5;
    // The registry saw the name once, with the value of the FIRST lookup.
    const auto snap = gc::Registry::get().snapshot();
    const auto it = snap.find(k);
    ok = ok && it != snap.end() && !it->second.set && it->second.reads >= 1;
    unsetenv(k);
    std::cout << "  -> " << (ok ? "PASSED" : "FAILED") << "\n";
    return ok;
}

