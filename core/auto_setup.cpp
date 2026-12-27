#include "auto_setup.hpp"
#include "iq2_planes.hpp"

#include "engine_config.hpp"
#include "hardware_facts.hpp"
#include "hardware_policy.hpp"
#include "logger.hpp"
#include "model_family.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

namespace zeromoe::autosetup {
namespace {

struct Pending {
  ModelFamily family = ModelFamily::Unknown;
  Machine machine;
  Model model;
};
std::unique_ptr<Pending> g_pending;  // set by apply_defaults(), used once by finish()

Model read_model(const GGUFFile &file) {
  Model m;
  // The header alone: architecture_config is filled later, by the graph initializer.
  const int n_experts = file.get_config_int("expert_count"),
            used = file.get_config_int("expert_used_count");
  int layers = 0;
  size_t experts = 0, dense = 0;
  double copies = 0.0;
  const ModelFamily family = detect_model_family(file);
  for (const auto &[name, tensor] : file.tensors) {
    if (name.find("_exps.") != std::string::npos) {
      experts += tensor.size_bytes;
      const auto type = static_cast<ggml_type>(tensor.type);
      if (family == ModelFamily::Qwen4Exp && name.find("ffn_down_exps.") == std::string::npos &&
          zeromoe::iq2planes::supported(type))
        copies +=
            (double)zeromoe::iq2planes::row_bytes(tensor.size_bytes / ggml_type_size(type) * 256);
      layers += name.find("ffn_down_exps.") != std::string::npos ? 1 : 0;
    } else if (name != "token_embd.weight" && name != "per_layer_token_embd.weight" &&
               name.find("engram_embd") == std::string::npos) {
      dense += tensor.size_bytes;
    }
  }
  m.expert_gb = (double)experts / 1.0e9;
  m.cpu_copies_gb = copies / 1.0e9;
  m.dense_gb = (double)dense / 1.0e9;
  if (layers > 0 && n_experts > 0)
    m.expert_mb = (double)experts / 1.0e6 / ((double)layers * n_experts);
  m.experts_per_token = layers * used;
  m.kv_bytes_per_token = 3840.0;       // V4.1 native key formats: 960 MiB at 256K tokens
  if (family == ModelFamily::MiMo2) {  // plain 16-bit keys and values
    m.kv_bytes_per_token = 0.0;
    for (const int64_t heads : file.get_config_int_array("attention.head_count_kv"))
      m.kv_bytes_per_token += 2.0 * (double)heads *
                              (file.get_config_int("attention.key_length") +
                               file.get_config_int("attention.value_length"));
  }
  return m;
}

// Where this model's expert use is remembered between runs. Empty when there is no home folder.
std::string usage_path(const std::string &model_path) {
  namespace fs = std::filesystem;
  const char *cache = std::getenv("XDG_CACHE_HOME"), *home = std::getenv("HOME");
  fs::path dir = cache && *cache ? fs::path(cache)
                 : home && *home ? fs::path(home) / ".cache"
                                 : fs::path();
  if (dir.empty()) return {};
  dir /= "zeromoe";
  std::error_code ec;
  fs::create_directories(dir, ec);
  return ec ? std::string() : (dir / (fs::path(model_path).stem().string() + ".usage")).string();
}

// Settings every family with an automatic setup shares.
void common_defaults(EngineConfig &config, int threads) {
  config.context_size = 16384;
  config.drop_pages = true;
  config.host_ram_startup_margin_gib = 2.0;
  config.omp_max_threads = threads;
}

void graph_defaults(EngineConfig &config,
                    std::initializer_list<std::pair<const char *, std::string>> values) {
  for (const auto &[name, value] : values) config.graph_settings.try_emplace(name, value);
}

// Whether a shipped survey ("layer expert count" lines) was made with a model of this shape:
// another model of the same architecture ranks its experts differently.
bool survey_matches(const std::string &path, const GGUFFile &model) {
  const int layers = model.get_config_int("block_count"),
            experts = model.get_config_int("expert_count");
  std::ifstream in(path);
  int layer = 0, expert = 0, last_layer = -1, last_expert = -1;
  double count = 0.0;
  while (in >> layer >> expert >> count) {
    last_layer = std::max(last_layer, layer);
    last_expert = std::max(last_expert, expert);
  }
  return last_expert == experts - 1 && last_layer < layers &&
         last_layer >= layers - 4;  // MTP layers are not surveyed
}

// How often each expert is used: this user's own file, one beside the model, or the survey shipped
// for the model.
std::string survey_file(const GGUFFile &file, const std::string &model_path,
                        std::initializer_list<const char *> shipped) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const fs::path &p :
       {fs::path(usage_path(model_path)), fs::path(model_path).replace_extension(".usage")})
    if (!p.empty() && fs::file_size(p, ec) > 0 && !ec) return p.string();
  for (const char *name : shipped) {
    const std::string general = (fs::path(ZEROMOE_SURVEY_DIR) / name).string();
    if (survey_matches(general, file)) return general;
  }
  LOG_WARN(
      "[PLAN] no expert survey for this model: the experts kept in VRAM are arbitrary at first\n");
  return {};
}

// Without a survey: every expert counts the same, so that the VRAM is filled all the same.
std::string even_survey(const GGUFFile &file, const std::string &model_path) {
  namespace fs = std::filesystem;
  const std::string own = usage_path(model_path);
  if (own.empty()) return {};
  const fs::path path = fs::path(own).replace_extension(".even");
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  std::ofstream out(path);
  const int layers =
                file.get_config_int("block_count") - file.get_config_int("nextn_predict_layers"),
            experts = file.get_config_int("expert_count");
  for (int layer = 0; layer < layers; ++layer)
    if (file.tensors.count("blk." + std::to_string(layer) + ".ffn_down_exps.weight"))
      for (int expert = 0; expert < experts; ++expert) out << layer << ' ' << expert << " 1\n";
  return out ? path.string() : std::string{};
}

int first_expert_layer(const GGUFFile &file) {
  for (int layer = 0; layer < 1000; ++layer)
    if (file.tensors.count("blk." + std::to_string(layer) + ".ffn_down_exps.weight")) return layer;
  return 0;
}

void deepseek41_defaults(EngineConfig &config, const std::string &model_path,
                         const Machine &machine) {
  // The same for every V4.1 file and machine (docs/models/deepseek41-flash.md). The remaining
  // values come from the plan.
  config.prefill_batch_tokens = 4096;  // 8,192 needs about 3 GB more VRAM on each GPU
  config.deepseek_prefill_expert_rounds = 16;
  config.deepseek_prefill_helper_slots = 18;
  config.deepseek_prefill_read_ahead = 4;
  config.deepseek_decode_upload_eft = true;
  config.deepseek_v41_decode_moe_strategy =
      "balance";  // has no effect while cache_moe_cpu_cold_decode is off
  config.deepseek_shared_dynamic_split = machine.gpus.size() > 1;
  config.ram_preload_all_experts = true;
  config.mem_guard_swapout_mib_s = 128.0;
  config.pin_file = usage_path(model_path);
  config.prefill_pin_file.clear();
  config.pin_vram_lru_fraction = 0.0;
  config.pin_ram_fraction = 1.0;
  config.pinned_vram_capacity = 4000;
  config.use_active_layer_area = false;
  config.decode_async_prewarm_mode = "off";
  config.expert_evict_freq_bonus = 4096;
  config.expert_hit_decay_interval = 8192;
  for (const auto &[name, value] : std::initializer_list<std::pair<const char *, const char *>>{
           {"gpu_prefill", "true"},
           {"cache_moe_graph", "true"},
           {"cache_moe_decode", "true"},
           {"cache_moe_async_upload", "true"},
           {"engram_storage_mode", "1"},
           {"engram_cache_mb", "400"},
           {"mem_guard_floor_mb", "4608"}})
    config.graph_settings.try_emplace(name, value);
}

// docs/models/glm53-flash.md: hot experts in VRAM (also on a second GPU), all others in a RAM pool
// that sizes itself.
void glm53_flash_defaults(EngineConfig &config, const GGUFFile &file,
                          const std::string &model_path) {
  const std::string survey =
      survey_file(file, model_path, {"glm-5.3-flash.usage", "glm-5.3.usage"});
  config.host_ram_reserve = "20GiB";
  config.ram_preload_all_experts = true;
  config.freeze_usage_stats = true;
  config.pin_file = survey;
  config.prefill_pin_file.clear();
  config.pinned_vram_capacity = 2400;
  config.pin_vram_lru_fraction = 0.2;
  config.pin_ram_fraction = 1.0;
  config.use_active_layer_area = true;
  config.attn_qabsorb_gpu = true;
  graph_defaults(config, {{"offload_first_layer", std::to_string(first_expert_layer(file))},
                          {"offload_usage_file", survey},
                          {"gpu1_hot_gib", "auto"},
                          {"alloc_floor_mib", "512"},
                          {"prefill_op_offload", "true"}});
  config.prefill_batch_tokens = 2048;  // the reserve on a second GPU is sized for this batch
}

// docs/models/glm53.md: the full model on the graph of GLM Flash. Its experts (219 GB in UD-IQ2_M)
// exceed RAM and VRAM together, so the least used ones are read from storage, predicted a layer
// ahead.
void glm53_defaults(EngineConfig &config, const GGUFFile &file, const std::string &model_path) {
  glm53_flash_defaults(config, file, model_path);
  config.host_ram_reserve =
      "24GiB";  // with 16, a 1,430-token prompt left 10 GiB: the memory guard stopped allocations
  config.ram_preload_all_experts = false;  // the graph's pool holds them; explicit, or the engine's
                                           // own cache would load them too
  config.ram_preload_all_experts_explicit = true;
  config.direct_io = true;
  config.use_active_layer_area = false;
  config.attn_qabsorb_gpu = false;
  config.prefill_batch_tokens = 512;  // below 64 the prompt runs one token at a time
  // Copying the predicted experts to the GPU as well is slower: 1.54 against 1.66 tok/s.
  graph_defaults(config, {{"dsa_cpu_lane", "true"},
                          {"offload_async", "true"},
                          {"gpu_assist2_slots", "3"},
                          {"pilot_stage", "3"},
                          {"pilot_prefetch", "3"},
                          {"pilot_copy", "false"}});
}

// docs/models/ling31-flash.md: experts in the VRAM of every GPU, all others in a RAM pool.
void ling31_flash_defaults(EngineConfig &config, const GGUFFile &file,
                           const std::string &model_path) {
  const std::string survey = survey_file(file, model_path, {"ling-3.1-flash.usage"});
  config.host_ram_reserve = "20GiB";
  config.ram_pinned_budget_gb = 15.0;
  config.ram_preload_all_experts = true;
  config.freeze_usage_stats = true;
  config.direct_io = true;
  config.pin_file = survey;
  config.prefill_pin_file.clear();
  config.pinned_vram_capacity = 0;  // finish_one_gpu(): what the caches hold
  config.pin_ram_fraction = 1.0;
  config.pin_vram_lru_fraction = 0.0;
  config.attn_qabsorb_gpu = true;
  config.prefill_batch_tokens = 2048;
  config.use_active_layer_area = false;
  graph_defaults(config, {{"offload_first_layer", std::to_string(first_expert_layer(file))},
                          {"offload_usage_file", survey},
                          {"offload_byte_cap", "true"},
                          {"offload_pin_dma", "true"},
                          {"offload_async", "true"},
                          {"dynamic_cache", "false"},
                          {"gpu_assist_slots", "3"},
                          {"gpu_assist2_slots", "1"}});
}

// docs/models/mimo26-flash.md: the most used experts in the VRAM of every GPU, all others in a RAM
// pool.
void mimo26_flash_defaults(EngineConfig &config, const GGUFFile &file,
                           const std::string &model_path) {
  config.host_ram_reserve = "20GiB";
  config.ram_pinned_budget_gb = 8.0;
  config.ram_preload_all_experts = false;  // the graph's pool holds them; explicit, or the engine's
                                           // own cache would load them too
  config.ram_preload_all_experts_explicit = true;
  config.freeze_usage_stats = true;
  config.pin_file = survey_file(file, model_path, {"mimo-2.6-flash.usage"});
  config.prefill_pin_file.clear();
  config.pinned_vram_capacity = 0;
  config.pin_vram_lru_fraction = 0.0;
  config.pin_ram_fraction = 0.0;
  config.use_active_layer_area = true;
  graph_defaults(config,
                 {{"offload_usage_file",
                   config.pin_file}});  // without it the pool starts empty and keeps nothing
  // Every batch copies about 75 GB of experts, whatever its size: 327 tok/s against 206 with 2,048
  // (15,634 tokens, RTX 3090).
  config.prefill_batch_tokens = 4096;
}

// Time of one expert on the CPU, copied to the first GPU and copied to the second one, in
// microseconds: "cpu,first,second". Fixed for the whole run and rounded, so that the measurement
// noise of a start seldom changes which device computes an expert.
std::string expert_costs(const Machine &machine, const Model &model, int device) {
  const auto rounded = [&](double gbps) {
    return std::to_string(std::max(1L, std::lround(model.expert_mb * 1000.0 / gbps / 50.0)) * 50);
  };
  double first = 0.0, second = 0.0;
  for (const Gpu &g : machine.gpus)
    (g.device == device ? first : second) =
        std::max(g.device == device ? first : second, g.copy_gbps);
  const double cpu = std::max(machine.cpu_gbps, machine.cpu_group_gbps);
  if (cpu <= 0.0 || first <= 0.0) return {};
  return rounded(cpu) + "," + rounded(first) + "," + rounded(second > 0.0 ? second : first);
}

// docs/models/nemochonk-flash.md: hot experts in the VRAM of every GPU, more of them on the first
// one after the prompt, all others in a RAM pool; up to two missing experts of a layer are copied
// and computed on the GPU.
void nemochonk_defaults(EngineConfig &config, const GGUFFile &file, const std::string &model_path) {
  config.host_ram_reserve = "20GiB";
  config.ram_preload_all_experts = false;  // the graph's pool holds them; explicit, or the engine's
                                           // own cache would load them too
  config.ram_preload_all_experts_explicit = true;
  config.use_active_layer_area = false;
  config.drop_pages = false;
  config.pin_file = survey_file(file, model_path, {"nemochonk-flash.usage"});
  config.prefill_batch_tokens = 2048;
  graph_defaults(config,
                 {{"offload_usage_file", config.pin_file},
                  {"gpu_assist_slots", "2"},
                  {"gpu_assist2_slots", "1"},
                  {"phase_cache_mib", "12288"}});  // cut to the VRAM that is free after the prompt
}

// docs/models/qwen38-flash.md: the hottest experts of all layers fill the VRAM of one GPU, the CPU
// computes the rest. A second GPU made it 32% slower (docs/design/config-simplification.md, section
// 7).
void qwen38_defaults(EngineConfig &config, const GGUFFile &file, const std::string &model_path) {
  config.ram_preload_all_experts = true;
  config.freeze_usage_stats = true;
  config.pin_file = survey_file(file, model_path, {"qwen3.8-flash.usage", "qwen4-35b.usage"});
  if (config.pin_file.empty()) config.pin_file = even_survey(file, model_path);
  config.prefill_pin_file.clear();
  config.pinned_vram_capacity = 128;
  config.pin_vram_lru_fraction = 0.1;
  config.pin_ram_fraction = 0.9;
  config.use_active_layer_area = true;
  config.decode_async_prewarm_mode = "off";
  config.qwen4exp_option_b_global_top_k =
      file.get_config_int("block_count") *
      file.get_config_int("expert_count");  // cut to the free VRAM
  graph_defaults(config, {{"device_expert_layers", "0"}});
}

// spec_draft_cpu_moe = "auto" for an MTP draft: compares both places with this machine's measured
// speeds.
void place_draft_experts(EngineConfig &config, const Pending &pending, const OneGpuPlan &plan) {
  GGUFFile draft;
  if (config.spec_draft_cpu_moe >= 0 || !config.mtp_enabled) return;
  if (pending.family == ModelFamily::Qwen4Exp && config.mtp_draft_device >= 0 &&
      config.mtp_draft_device != plan.device) {
    config.spec_draft_cpu_moe =
        0;  // the draft has a GPU of its own: it takes nothing from the model
    return;
  }
  if (!draft.load_header(config.mtp_model_path)) return;
  DraftExperts experts;
  for (const auto &[name, tensor] : draft.tensors)
    if (name.find("_exps.") != std::string::npos)
      experts.total_gb += (double)tensor.size_bytes / 1.0e9;
  experts.per_step = draft.get_config_int("expert_used_count");
  const HardwareFacts facts = measure_hardware({}, usual_expert(draft));
  experts.cpu_ms = facts.cpu_group_ms > 0.0 ? facts.cpu_group_ms : facts.cpu_expert_ms;
  double cache_gb = plan.cache_gb, copy_gbps = 0.0;
  for (const Gpu &g : pending.machine.gpus)
    if (g.device == plan.device) copy_gbps = g.copy_gbps;
  if (pending.family != ModelFamily::Qwen4Exp)  // Qwen uses one GPU
    for (const auto &other : plan.other_caches) cache_gb += other.second;
  std::vector<double> counts;
  std::ifstream in(config.pin_file);
  int layer = 0, expert = 0;
  for (double count = 0.0; in >> layer >> expert >> count;) counts.push_back(count);
  const double slots = cache_gb * 1000.0 / pending.model.expert_mb,
               freed = experts.total_gb * 1000.0 / pending.model.expert_mb;
  const double more = hit_share(counts, slots) - hit_share(counts, slots - freed);
  const DraftChoice choice = draft_experts_on_cpu(
      experts, pending.model, std::max(pending.machine.cpu_gbps, pending.machine.cpu_group_gbps),
      copy_gbps, more);
  config.spec_draft_cpu_moe = choice.on_cpu;
  LOG_INFO(
      "[PLAN] draft experts on the %s: on the CPU they cost about %.1f ms per token, and the %.1f "
      "GB of VRAM they leave saves about %.1f ms\n",
      choice.on_cpu ? "CPU" : "GPU", choice.cost_ms, experts.total_gb, choice.gain_ms);
}

// The VRAM of the model's GPU that a GLM draft needs beyond the plan's reserve, which holds an MTP
// draft without its experts. Qwen and NemoChonk work out their own.
double draft_vram_gb(const EngineConfig &config, const Pending &pending, const OneGpuPlan &plan) {
  if (pending.family != ModelFamily::GLM5NEXT ||
      (config.mtp_draft_device >= 0 && config.mtp_draft_device != plan.device))
    return 0.0;
  if (config.dflash2_enabled) {
    std::error_code ec;
    const auto bytes = std::filesystem::file_size(config.dflash2_model_path, ec);
    return ec ? 0.0 : 1.25 * (double)bytes / 1.0e9;  // 2.34 GB file: 2.9 GB with its workspace
  }
  GGUFFile draft;
  if (!config.mtp_enabled || config.spec_draft_cpu_moe == 1 ||
      !draft.load_header(config.mtp_model_path))
    return 0.0;
  double gb = 0.0;
  for (const auto &[name, tensor] : draft.tensors)
    if (name.find("_exps.") != std::string::npos) gb += (double)tensor.size_bytes / 1.0e9;
  return gb;
}

double draft_file_gb(const EngineConfig &config) {
  std::error_code ec;
  const auto bytes = std::filesystem::file_size(
      config.dflash2_enabled ? config.dflash2_model_path : config.mtp_model_path, ec);
  return ec || !(config.mtp_enabled || config.dflash2_enabled) ? 0.0 : (double)bytes / 1.0e9;
}

// Qwen, when spec_draft_n_max is not set. With the whole model on the GPU a decode step is short,
// and a second and a third draft token often cost more than they save, but not on repetitive text.
// The graphs for every length fit in the VRAM that is left, so each step picks its own
// (mtp_draft_dynamic). Otherwise those graphs would take VRAM from the experts: 3, always.
int automatic_draft_tokens(const EngineConfig &) { return 3; }

// GLM Flash and Qwen: one GPU in the config; their graphs place the experts themselves (GLM also on
// a second GPU).
void finish_one_gpu(EngineConfig &config, const Pending &pending) {
  Limits limits;
  limits.host_ram_gb = config.host_ram_gb;
  limits.context = config.context_size;
  limits.draft_gb = draft_file_gb(config);
  if (pending.family == ModelFamily::GLM_DSA)
    limits.process_gb += 1.2 * pending.model.dense_gb;  // keeps the dense weights in RAM too
  OneGpuPlan plan = make_one_gpu_plan(pending.machine, pending.model, limits);
  if (!plan.ok)
    LOG_WARN("[PLAN] no automatic setup: %s\n", plan.why_not.c_str());
  else
    place_draft_experts(config, pending, plan);
  if (const double gb = plan.ok ? draft_vram_gb(config, pending, plan) : 0.0; gb > 0.0) {
    plan.cache_gb = std::max(0.0, plan.cache_gb - gb);
    LOG_INFO("[PLAN] %.1f GB of VRAM on GPU %d kept free for the draft\n", gb, plan.device);
  }
  // With two GPUs, GLM reads the next layer's experts ahead during a prompt, if the first GPU has
  // room for it beside a full batch: 4.05 GiB for 2,048 tokens, where the plan left 3.40, and 0.2
  // less with a draft. Without it the prompt runs at half the speed.
  if (plan.ok && pending.family == ModelFamily::GLM5NEXT && !plan.other_caches.empty())
    plan.cache_gb =
        std::max(0.0, plan.cache_gb - (config.mtp_enabled || config.dflash2_enabled ? 1.0 : 0.8));
  GpuConfig gc;
  gc.device_id = std::max(0, plan.device);
  gc.role = "dense+moe";
  if (plan.ok) {
    config.gpus.clear();
    gc.dense_gb = pending.model.dense_gb;
    gc.kv_cache_gb = 2.0;
    gc.moe_cache_gb = plan.cache_gb;
    if (pending.family == ModelFamily::Qwen4Exp) {
      const bool given = config.host_ram_gb > 0.0;
      config.host_ram_gb = plan.host_ram_gb;
      if (config.ram_pinned_budget_gb <= 0.0) config.ram_pinned_budget_gb = plan.host_ram_gb / 2;
      config.moe_ggml_device = plan.device;
      LOG_INFO("[PLAN] RAM: up to %.1f GB (%s); experts %.1f GB\n", plan.host_ram_gb,
               given ? "set by you" : "what the model needs", pending.model.expert_gb);
      if (plan.host_ram_gb < plan.needed_ram_gb - 3.0)
        LOG_ERROR(
            "[PLAN] this model needs about %.0f GB of RAM on this setup and may use only %.0f GB: "
            "%s\n",
            plan.needed_ram_gb, plan.host_ram_gb,
            given ? "raise --ram / host_ram_gb" : "close other programs or use a smaller file");
    } else {
      if (plan.pool_gib > 0.0) {
        graph_defaults(config, {{"offload_ddr_gib", std::to_string(plan.pool_gib)}});
        LOG_INFO("[PLAN] RAM: up to %.1f GB (set by you), %.1f GiB of it for experts\n",
                 plan.host_ram_gb, plan.pool_gib);
      } else {
        LOG_INFO(
            "[PLAN] RAM: a pool for the experts that are not in VRAM (%.1f GB in total), leaving "
            "%s free\n",
            pending.model.expert_gb, config.host_ram_reserve.c_str());
      }
      // The GLM and MiMo graphs have their own pool: this limits only the old expert cache beside
      // it.
      config.host_ram_gb =
          pending.family == ModelFamily::BailingMoE3 ? plan.host_ram_gb : limits.process_gb;
      if (pending.family == ModelFamily::NemoChonk || pending.family == ModelFamily::GLM5NEXT ||
          pending.family == ModelFamily::GLM_DSA)
        if (const std::string costs = expert_costs(pending.machine, pending.model, plan.device);
            !costs.empty())
          graph_defaults(config, {{"assist_cost_us", costs}});
      if (pending.family == ModelFamily::GLM_DSA) {  // its graph fills the free VRAM itself; the
                                                     // old cache's slots would be 216 MB each
        gc.moe_cache_gb = 0.0;
        gc.moe_cache_disabled = true;
      }
      if (pending.family == ModelFamily::MiMo2) {
        config.moe_ggml_device = plan.device;
        gc.moe_cache_reserve_gb = kMimoReserveGb + pending.model.kv_bytes_per_token *
                                                       std::max(0, config.context_size - 2048) /
                                                       1.0e9;
        gc.moe_cache_gb = std::max(0.0, plan.cache_gb + kHybridReserveGb - gc.moe_cache_reserve_gb);
      }
      if (config.ram_pinned_budget_gb <= 0.0) config.ram_pinned_budget_gb = limits.process_gb;
    }
    if (gpu_for_whole_model(pending.machine, pending.model, limits.draft_gb) == plan.device)
      LOG_INFO("[PLAN] GPU %d: dense layers, KV and all experts\n", plan.device);
    else
      LOG_INFO(
          "[PLAN] GPU %d: dense layers, KV and about %.1f GB of the most used experts; the CPU "
          "computes the others\n",
          plan.device, pending.family == ModelFamily::GLM_DSA ? plan.cache_gb : gc.moe_cache_gb);
    LOG_INFO("[PLAN] expert survey: %s; %d CPU threads; context %d\n",
             config.pin_file.empty() ? "none" : config.pin_file.c_str(), config.omp_max_threads,
             config.context_size);
  }
  config.gpus.push_back(gc);
  if ((pending.family != ModelFamily::BailingMoE3 && pending.family != ModelFamily::MiMo2) ||
      !plan.ok)
    return;
  double cache_total_gb = plan.cache_gb;
  for (const auto &[device, cache_gb] : plan.other_caches) {
    GpuConfig other;
    other.device_id = device;
    other.role = "moe";
    other.moe_cache_gb = cache_gb;
    config.gpus.push_back(other);
    cache_total_gb += cache_gb;
    LOG_INFO("[PLAN] GPU %d: about %.1f GB of experts\n", device, cache_gb);
  }
  if (config.pinned_vram_capacity <= 0 && pending.family == ModelFamily::BailingMoE3)
    config.pinned_vram_capacity = (int)(cache_total_gb * 1000.0 / pending.model.expert_mb);
}

}  // namespace

bool apply_defaults(EngineConfig &config, const std::string &model_path,
                    const std::vector<int> &only) {
  g_pending.reset();
  GGUFFile file;
  if (model_path.empty() || !file.load_header(model_path)) return false;
  const ModelFamily family = detect_model_family(file);
  if (family != ModelFamily::DeepSeek_V41 && family != ModelFamily::GLM5NEXT &&
      family != ModelFamily::GLM_DSA && family != ModelFamily::Qwen4Exp &&
      family != ModelFamily::BailingMoE3 && family != ModelFamily::MiMo2 &&
      family != ModelFamily::NemoChonk)
    return false;

  auto pending = std::make_unique<Pending>();
  pending->model = read_model(file);
  pending->machine.cpu_threads = hardware::automatic_cpu_thread_count();
  const ExpertShape expert = usual_expert(file);
  const HardwareFacts &facts = measured_hardware(expert);
  if (facts.cpu_group_ms > 0.0)
    pending->machine.cpu_group_gbps = (double)expert.bytes() / facts.cpu_group_ms / 1.0e6;
  if (facts.cpu_expert_ms > 0.0)
    pending->machine.cpu_gbps = (double)expert.bytes() / facts.cpu_expert_ms / 1.0e6;
  pending->machine.ram_available_gb = (double)facts.ram_available / 1.0e9;
  for (const auto &g : facts.gpus) {
    if (!only.empty() && std::find(only.begin(), only.end(), g.device) == only.end()) continue;
    // Memory other programs already hold counts as gone.
    const double used = std::max(0.0, (double)(g.total_vram - g.free_vram) / 1.0e9 - 0.8);
    pending->machine.gpus.push_back(
        {g.device, (double)g.total_vram / 1.0e9 - used, g.together_gbps, g.compute_major >= 8});
    if (g.compute_major < 8)
      LOG_INFO("[PLAN] GPU %d %s is not used: too old for this setup\n", g.device, g.name.c_str());
  }

  if (only.size() == 1) {  // --main-gpu: these graphs would use a second GPU by themselves
    graph_defaults(config, {{"gpu1_hot_gib", "0"}});
    config.mtp_draft_device = only.front();
  }
  pending->family = family;
  common_defaults(config, pending->machine.cpu_threads);
  if (family == ModelFamily::DeepSeek_V41)
    deepseek41_defaults(config, model_path, pending->machine);
  if (family == ModelFamily::GLM5NEXT) glm53_flash_defaults(config, file, model_path);
  if (family == ModelFamily::GLM_DSA) glm53_defaults(config, file, model_path);
  if (family == ModelFamily::Qwen4Exp) qwen38_defaults(config, file, model_path);
  if (family == ModelFamily::Qwen4Exp)
    config.mtp_draft_tokens = 0;  // finish(): automatic_draft_tokens(), unless the user sets it
  if (family == ModelFamily::BailingMoE3) ling31_flash_defaults(config, file, model_path);
  if (family == ModelFamily::MiMo2) mimo26_flash_defaults(config, file, model_path);
  if (family == ModelFamily::NemoChonk) nemochonk_defaults(config, file, model_path);
  g_pending = std::move(pending);
  return true;
}

void choose_draft(EngineConfig &config) {
  if (config.mtp_model_path.empty() || config.mtp_enabled || config.dflash2_enabled ||
      config.spec_type == "none")
    return;
  const std::string path = config.mtp_model_path;
  GGUFFile target, draft;
  const ModelFamily family =
      target.load_header(config.model_path) ? detect_model_family(target) : ModelFamily::Unknown;
  const bool tensors_only = path.ends_with(".safetensors");
  const auto arch = !tensors_only && draft.load_header(path)
                        ? draft.kv_string["general.architecture"]
                        : std::string{};
  const bool dspark =
      config.spec_type == "dspark" ||
      ((family == ModelFamily::DeepSeek_V41 || family == ModelFamily::Inkling2Loop) &&
       arch == "dflash");
  if (tensors_only && family != ModelFamily::GLM5NEXT) {
    config.inkling_draft_checkpoint = path;
  } else if (dspark) {
    config.dspark_model_path = path;
  } else if (tensors_only || arch == "dflash") {
    config.dflash2_enabled = true;
    config.dflash2_model_path = path;
    config.dflash2_vocab = config.dspark_draft_vocab;  // spec_draft_vocab
  } else {
    config.mtp_enabled = true;
    LOG_INFO("[PLAN] speculative decoding: MTP draft %s\n", path.c_str());
    return;
  }
  config.mtp_model_path.clear();
  LOG_INFO("[PLAN] speculative decoding: %s draft %s\n",
           config.dflash2_enabled ? "DFlash2" : "DSpark", path.c_str());
}

// The expert cache of the layer-by-layer path and what the start preloads: one tested value per
// model. The ggml graphs, which run every model with an automatic setup, place their experts
// themselves.
static void settle_expert_cache(EngineConfig &config, ModelFamily family) {
  using enum ModelFamily;
  const auto is = [family](std::initializer_list<ModelFamily> list) {
    return std::find(list.begin(), list.end(), family) != list.end();
  };
  const bool glm = is({GLM_DSA, GLM5NEXT}), deepseek = family == DeepSeek_V41;
  const bool other = !glm && !deepseek &&
                     !is({Qwen4Exp, Qwen, BailingMoE3, MiMo2, Inkling2Loop, MiniCPM5, NemoChonk});
  config.pin_strategy =
      glm || deepseek || is({BailingMoE3, MiMo2}) ? "global_topn" : "per_layer_topk";
  config.pin_global_tiers = is({DeepSeek_V41, MiMo2});
  config.pin_topk_per_layer = glm ? 12 : other ? 8 : 0;
  config.pin_threshold = glm || other ? 6 : 8;
  config.promote_hit_threshold = glm ? 6 : is({DeepSeek_V41, BailingMoE3}) ? 3 : other ? 2 : 1;
  config.active_layer_capacity = is({DeepSeek_V41, GLM5NEXT, BailingMoE3}) ? 64
                                 : family == MiMo2                         ? 16
                                 : family == Qwen4Exp                      ? 10
                                                                           : 256;
  config.move_on_promotion = family != GLM_DSA;
  config.vram_evict_demote_to_ram = glm || family == MiMo2;
  config.ram_vram_promote_top_k = deepseek ? 2 : 0;
  config.speculative_promote_to_active_layer = is({DeepSeek_V41, GLM_DSA});
  config.prefetch_pilot_k_adaptive = is({DeepSeek_V41, BailingMoE3});
  config.prefill_warm_via_prefetcher = glm || family == BailingMoE3;
  config.cpu_offload_max_experts = deepseek ? 6 : 0;
  config.moe_gpu_accum =
      is({DeepSeek_V41, GLM5NEXT, Qwen4Exp, Qwen, BailingMoE3, MiMo2, NemoChonk});
  config.expert_gpu_activation = config.moe_gpu_accum && family != BailingMoE3;
  config.moe_ggml_mul_mat_id = is({Qwen4Exp, Qwen, MiMo2});
  config.moe_prefill_batched = family == MiMo2;
  config.io_uring = glm || is({DeepSeek_V41, BailingMoE3,
                               MiMo2});  // for reads from storage; an old kernel gets normal reads
}

void settle(EngineConfig &config) {
  const int threads =
      config.omp_max_threads > 0 ? config.omp_max_threads : hardware::automatic_cpu_thread_count();
  GGUFFile file;
  const ModelFamily family = !config.model_path.empty() && file.load_header(config.model_path)
                                 ? detect_model_family(file)
                                 : ModelFamily::Unknown;
  if (config.spec_draft_cpu_moe < 0)
    config.spec_draft_cpu_moe =
        family == ModelFamily::GLM5NEXT;  // a manual setup: as measured on the test hosts
  if (config.moe_cache_cpu_share >= 0.0 && family == ModelFamily::DeepSeek_V41) {
    config.graph_settings["cache_moe_cpu_cold_decode"] =
        config.moe_cache_cpu_share > 0.0 ? "true" : "false";
    config.deepseek_v41_decode_moe_strategy = "balance";
  } else if (config.moe_cache_cpu_share >= 0.0 && family == ModelFamily::Qwen4Exp) {
    LOG_WARN(
        "[CONFIG] moe_cache_cpu_share has no effect on this model: the CPU computes every expert "
        "that is not in VRAM\n");
  }
  config.attn_score_threads = std::min(8, threads);
  config.expert_fetch_threads = threads;
  config.prefetch_worker_threads = std::min(family == ModelFamily::Qwen4Exp ? 4 : 6, threads);
  config.active_layer_upload_worker_threads = std::min(2, threads);
  if (family == ModelFamily::BailingMoE3) config.attn_qabsorb_gpu_max_vram_gb = 1.0;
  settle_expert_cache(config, family);
  config.ram_vram_promote_layer_gate = config.ram_vram_promote_top_k > 0;
  config.vram_preload_prefix_layers = config.vram_cache_full_layer_prefix;
  config.prefill_window_cap = family == ModelFamily::GLM5NEXT || family == ModelFamily::GLM_DSA;
  if (family == ModelFamily::DeepSeek_V41 &&
      config.prefill_batch_tokens > 2048)  // larger batches only fit in slices
    config.deepseek_prefill_graph_attn_sub = config.deepseek_prefill_graph_moe_sub = 2048;
  if (family == ModelFamily::GLM_DSA) {
    config.predict_gpu1_rank_end = config.speculative_active_layer_max_k = 4;
    config.ram_cache_layer_adaptive = config.ram_vram_promote_dynamic_layer = true;
  }
  if (family == ModelFamily::GLM5NEXT) {
    config.glm5next_moe_prefill_gpu = config.glm5next_dense_prefill_fusion =
        config.dense_bf16_prefill_gemm = true;
    config.attn_score_gpu = true;
    config.attn_score_gpu_max_context = 512;
  }
  if (family == ModelFamily::Qwen4Exp &&
      config.qwen4exp_option_b_global_top_k >
          0) {  // the most used experts of every layer that runs here
    const int layers = file.get_config_int("block_count"),
              end =
                  config.cluster_layer_hi > 0 ? std::min(config.cluster_layer_hi, layers) : layers;
    for (int l = config.cluster_layer_lo; l < end; ++l)
      if (file.tensors.count("blk." + std::to_string(l) + ".ffn_down_exps.weight"))
        config.qwen4exp_option_b_selected_layers.push_back(l);
    config.qwen4exp_option_b_top_n = file.get_config_int("expert_count");
  }
  if (family == ModelFamily::Qwen4Exp) {
    config.dense_bf16_prefill_gemm = config.dense_bf16_kquant = true;
    config.prefetch_pilot_k = 10;
    // Every stage runs on the ggml graph, and the CPU computes its experts while the GPU computes
    // the others.
    config.moe_ggml_shared_expert = config.moe_ggml_planar_copies = config.moe_ggml_gpu_router =
        true;
    config.hc_ggml = config.gdn_full_ggml = config.gdn_proj_ggml = config.qwen4exp_gdn_conv_gpu =
        true;
    config.qwen4exp_decode_device_hc = config.qwen4exp_decode_ggml_moe =
        config.qwen4exp_cpu_ggml_moe = true;
    config.qwen4exp_cpu_strided_grouped = config.qwen4exp_cpu_fused_grouped =
        config.qwen4exp_cpu_shared_device = true;
    config.qwen4exp_cpu_gpu_overlap = true;
    config.qwen4exp_cpu_gpu_overlap_max_layers = 0;  // no limit
  }
}

void finish(EngineConfig &config) {
  if (!g_pending) return;
  const auto pending = std::move(g_pending);
  const double model_gb = pending->model.expert_gb + pending->model.dense_gb;
  const int whole = gpu_for_whole_model(pending->machine, pending->model, draft_file_gb(config));
  if (whole >= 0)
    LOG_INFO("[PLAN] the whole model (%.1f GB) fits in the VRAM of GPU %d\n", model_gb, whole);
  else
    LOG_INFO(
        "[PLAN] the model (%.1f GB) does not fit in the VRAM of one GPU: only its most used "
        "experts go there\n",
        model_gb);
  if (config.mtp_draft_tokens < 1) {
    config.mtp_draft_tokens = automatic_draft_tokens(config);
    config.mtp_draft_dynamic = config.mtp_enabled && whole >= 0 && !config.dflash2_enabled &&
                               config.spec_draft_p_min <= 0.0;
    if (config.mtp_draft_dynamic)
      LOG_INFO("[PLAN] every step drafts 1 to %d tokens, whatever is fastest\n",
               config.mtp_draft_tokens);
  }
  if (pending->family != ModelFamily::DeepSeek_V41) return finish_one_gpu(config, *pending);
  const Plan plan = make_deepseek41_plan(pending->machine, pending->model,
                                         {config.host_ram_gb, config.context_size});
  const bool decided =
      config.graph_settings
          .try_emplace("cache_moe_cpu_cold_decode", plan.cpu_shares_misses ? "true" : "false")
          .second;
  if (!plan.ok) {
    LOG_WARN("[PLAN] no automatic setup: %s\n", plan.why_not.c_str());
    if (config.gpus.empty()) {
      GpuConfig gc;
      gc.device_id = 0;
      gc.role = "dense+moe";
      config.gpus.push_back(gc);
    }
    return;
  }
  const bool ram_limit_given = config.host_ram_gb > 0.0;
  config.host_ram_gb = plan.host_ram_gb;
  if (config.ram_pinned_budget_gb <= 0.0) config.ram_pinned_budget_gb = plan.pinned_ram_gb;
  if (!config.full_moe_host_headroom_gb_explicit) {
    config.full_moe_host_headroom_gb = plan.request_headroom_gb;
    config.full_moe_host_headroom_gb_explicit = true;
  }
  if (config.full_moe_vram_dynamic_slots <= 0)
    config.full_moe_vram_dynamic_slots = plan.dynamic_slots;
  config.full_moe_vram_dynamic_slots_explicit = true;
  // Otherwise apply_expert_preload_default() fills VRAM and RAM and leaves the coldest experts on
  // storage.
  if (!config.require_full_moe_residency_explicit)
    config.require_full_moe_residency = plan.full_residency;
  if (config.deepseek_miss_upload_device < 0) config.deepseek_miss_upload_device = plan.miss_device;
  if (config.deepseek_pin_device < 0) config.deepseek_pin_device = plan.pin_device;
  if (decided)
    LOG_INFO("[PLAN] missed experts: %s (CPU %.1f GB/s of expert weights)\n",
             plan.cpu_shares_misses
                 ? "copied to the GPU or computed on the CPU, whichever is done first"
                 : "copied to the GPU",
             pending->machine.cpu_gbps);
  double cache_gb = 0.0;
  for (const auto &g : plan.gpus) {
    GpuConfig gc;
    gc.device_id = g.device;
    gc.role = g.dense ? "dense+moe" : "moe";
    gc.dense_gb = g.dense ? pending->model.dense_gb : 0.0;
    gc.kv_cache_gb = g.dense ? 2.0 : 0.0;
    // vram_reserve, when set, replaces the planned reserve in validate().
    if (config.vram_reserve.empty()) gc.moe_cache_reserve_gb = g.reserve_gb;
    config.gpus.push_back(gc);
    cache_gb += g.cache_gb;
    LOG_INFO("[PLAN] GPU %d: %s about %.1f GB of experts, %.1f GB kept free%s%s\n", g.device,
             g.dense ? "dense layers, KV and" : "", g.cache_gb, g.reserve_gb,
             g.device == plan.miss_device ? "; receives missed experts" : "",
             g.device == plan.pin_device ? "; keeps the hottest experts" : "");
  }
  LOG_INFO("[PLAN] RAM: up to %.1f GB (%s); experts %.1f GB, %s\n", plan.host_ram_gb,
           ram_limit_given ? "set by you" : "available minus 8 GB", pending->model.expert_gb,
           plan.full_residency ? "all of them in VRAM and RAM" : "the coldest stay on storage");
  LOG_INFO(
      "[PLAN] expert cache: about %d on the GPUs, %d of them evictable; %d CPU threads; context "
      "%d\n",
      (int)(cache_gb * 1000.0 / pending->model.expert_mb), config.full_moe_vram_dynamic_slots,
      config.omp_max_threads, config.context_size);
}

}  // namespace zeromoe::autosetup
