#pragma once

// Typed graph settings with one resolved value per knob and its source.
// Design: docs/design/settings-resolver.md. Implemented layers: defaults,
// family overrides, root TOML keys and compatibility environment aliases.
//
// Pure: no logger, no CUDA, no getenv. The environment is an injected view so
// tests never call setenv; graph_settings_global.hpp binds the real one.
//
// Defaults preserve existing behaviour: every default and override equals the
// value the code used before, and every legacy env var keeps its old parse
// semantics (strict strtol, atoi, "on unless 0", ...).

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <charconv>
#include <cmath>
#include <limits>
#include <iterator>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>

namespace zeromoe::graphsettings {
// Lowest supported live-host reserve for explicit experiments. Keep the
// config validator and MemoryGuard override on this same floor.
inline constexpr long kMinimumConfigurableMemGuardFloorMiB = 4608;

// Concrete model families for settings resolution. Glm covers GLM-5.x and
// GLM-DSA. The GLM graph implementation is shared with Ling, but that is a
// topology fact, not a settings family: Ling has its own row and inherits the
// Glm one through family_inherits().
enum class Family : uint8_t { Other, MiMo2, Ling, Glm, Qwen, NemoChonk };
inline constexpr Family kFamilies[] = {Family::Other, Family::MiMo2, Family::Ling, Family::Glm, Family::Qwen, Family::NemoChonk};
inline constexpr size_t kFamilyCount = std::size(kFamilies);
enum class Source : uint8_t { Default, Family, Toml, Env, Cli };

// Which adapters consume a setting. This is declared per field instead of being
// inferred from aliases: alias visibility and capability differ for Ling, which
// reads the Glm names in its shared-graph modes while the native Ling graph does
// not consume the GLM offload tier.
using FamilyMask = uint8_t;
constexpr FamilyMask family_bit(Family f) {
  return static_cast<FamilyMask>(1u << static_cast<unsigned>(f));
}
template <class... Fs> constexpr FamilyMask claims_for(Fs... fs) {
  return (FamilyMask{0} | ... | family_bit(fs));
}
inline constexpr FamilyMask kClaimAll =
    claims_for(Family::Other, Family::MiMo2, Family::Ling, Family::Glm, Family::Qwen, Family::NemoChonk);

// Ling's default and hybrid graph modes run the GLM graph, so Ling starts from
// the Glm settings row. The link is one-directional: Glm never reads Ling names
// or Ling defaults.
constexpr bool family_inherits(Family child, Family parent) {
  return child == Family::Ling && parent == Family::Glm;
}

inline const char *source_name(Source s) {
  switch (s) {
  case Source::Default: return "default";
  case Source::Family: return "family";
  case Source::Toml: return "toml";
  case Source::Env: return "env";
  case Source::Cli: return "cli";
  }
  return "?";
}

template <class T> struct Resolved {
  T value{};
  Source src = Source::Default;
  std::string origin; // canonical TOML key or legacy environment name
  std::string reason; // family overrides only
};

inline constexpr long kMimoMaxPrefillChunk = 4096;

// Tunables: may change performance or numerics. Only these feed the drift hash.
struct GraphSettings {
  Resolved<long> device_expert_layers;
  Resolved<long> device_expert_trailing;
  Resolved<long> phase_cache_mib;          // optional decode-only extension, 0 = disabled
  Resolved<long> phase_cache_reserve_mib;  // free VRAM kept for decode workspace
  Resolved<long> prefill_chunk;            // 0 = family/engine decides
  Resolved<long> prefill_min_batch;
  Resolved<long> prefill_op_offload;       // -1 auto, 0 off, 1 on
  Resolved<long> prefill_offload_min_tokens;
  Resolved<long> prefill_moe_sub;          // rows per GPU expert slice in long prefill chunks, 0 = off
  Resolved<long> offload_pinned_pct;
  Resolved<long> offload_pin;              // bool
  Resolved<long> offload_async;            // bool
  Resolved<long> offload_retarget;         // bool, default on
  Resolved<long> offload_pin_transient;    // bool, default off
  Resolved<long> offload_seed_par;
  Resolved<long> offload_transient_par;
  Resolved<long> mem_guard_floor_mb;
  Resolved<long> dense_scratch_reserve_mb;
  Resolved<long> offload_first_layer;      // -1 = no offload tier
  Resolved<long> gpu_assist_slots;
  Resolved<std::string> assist_cost_us;  // "cpu,assist0,assist1" fixed per-expert costs for the balanced split
  Resolved<long> use_gpu1;                 // bool
  // GLM graph offload tier (GLM-5.x, GLM-DSA, Ling); MiMo's own knobs are the fields above.
  Resolved<long> offload_thp;              // bool: huge pages for the arena
  Resolved<long> offload_split_reads;      // bool
  Resolved<long> offload_byte_cap;         // bool: pool capacity counted in bytes
  Resolved<long> offload_pin_dma;          // -1 = pin when GPU assist is on, 0 off, 1 on
  Resolved<long> offload_seed_gpu1_hot;    // bool
  // GLM graph lane / staging switches.
  Resolved<long> early_ready;              // -1 = on when the layer has overlap work, 0 off, 1 forced
  Resolved<long> early_ready_skip_all_hot;
  Resolved<long> early_ready_async_output;
  Resolved<long> early_ready_prelaunch;  // launch the GPU split after the lane before the lane runs (ggml patch host-node/0004); default off, experimental
  Resolved<long> early_ready_resident_tables;
  Resolved<long> early_ready_stage_verify;
  Resolved<long> early_ready_all_split;
  Resolved<long> early_ready_predict;
  Resolved<long> early_ready_predict_layer;
  Resolved<std::string> early_ready_stage_layer;
  Resolved<std::string> early_ready_ridge;
  Resolved<long> split_load, lane_with_gpu1, pilot_copy;  // bool, on by default
  Resolved<long> dynamic_cache;                          // bool, off by default
  Resolved<long> ingraph_moe;
  Resolved<long> pilot_stage;
  Resolved<long> pilot_prefetch;
  Resolved<long> assist_device;
  Resolved<long> assist2_device;
  Resolved<long> prefill_gpu1;
  Resolved<long> cpu_lm_head;
  Resolved<long> dsa_cpu_lane;
  Resolved<long> sparse_decode_reserve;
  Resolved<long> prefill_prefetch;
  Resolved<double> prefill_split;
  Resolved<long> prefill_ahead;
  Resolved<long> promote_budget;
  Resolved<long> window_assist_slots;
  Resolved<long> window_assist2_slots;
  Resolved<double> gpu1_hot_gib;
  Resolved<double> core_hot_gib;
  Resolved<std::string> gpu1_whole_layers;  // Qwen: comma list of layers whose every expert not on GPU 0 goes to GPU 1 (first claim on graph_gpu1_hot_gib)
  Resolved<std::string> remote_experts;     // Qwen: host:port of an expert_worker serving the gpu1 pool (empty = off)
  Resolved<std::string> remote_expert_set;
  Resolved<double> graph_pin_gb;
  Resolved<double> graph_resident_gb;
  Resolved<long> gpu_assist2_slots;
  Resolved<double> offload_pinned_fraction;
  Resolved<double> offload_probation_fraction;
  Resolved<std::string> offload_policy;    // "lru" or "seg"
  Resolved<std::string> offload_mirror, offload_store, offload_model;
  Resolved<double> offload_ddr_gib;        // < 0 = auto
  Resolved<std::string> offload_usage_file;
  Resolved<std::string> route_tap;
  Resolved<std::string> full_graph_usage_file;
  Resolved<std::string> offload_evict;
  Resolved<std::string> cuda_schedule;
  Resolved<std::string> gpu1_layers;
  Resolved<long> gpu1_min_layer;
  // Soft pin tier for split expert arenas (decode only): GiB of the last layers'
  // experts kept in separately freeable buffers so prefill can reclaim them.
  Resolved<double> soft_pin_gib;
  // Qwen4Exp adaptive expert promotion (docs/design/expert-promotion.md).
  Resolved<long> promo_cap;          // promotions per committed token
  Resolved<long> decode_reserve_trim_mib;  // Qwen4Exp: MiB taken off the decode-time VRAM reserves so the hot set can use them
  Resolved<long> promo_burst;        // extra promotions per step during the burst window
  Resolved<long> promo_min_misses;   // misses before an expert becomes a promotion candidate
  Resolved<long> promo_freq_weight;  // eviction-score weight for hit counts
  Resolved<long> promo_decay_every;  // halve all hit counts after this many hits
  // Qwen4Exp graph-native MTP: overlap the draft setup with prompt prefill.
  Resolved<long> mtp_prefill_overlap;
  Resolved<std::string> mtp_draft_vocab;  // Qwen4Exp graph-native MTP: file of u32 token ids the draft head scores (empty = the whole vocabulary)
  // Qwen4Exp graph-native MTP: score the TARGET head on the same token subset
  // too, scattering its logits into a persistent -1e30-floored full-vocabulary
  // row. Replaces one ~400 MB head matvec with ~67 MB per decode window, so no
  // token outside the subset can ever be sampled.
  Resolved<long> mtp_target_head_subset;
  // Qwen4Exp decode dense arena requantization: "off" keeps the file's Q8_0
  // dense weights; "q6_k"/"q5_k" requantize them on upload. The dense arena is
  // read once per decode window (2.25 GiB), so this trades output precision for
  // bandwidth and VRAM. Diagnostic/experimental; validate logits before use.
  Resolved<long> decode_topk;  // Qwen4Exp: device top-k width for decode logits (0 = off)
  Resolved<std::string> dense_requant;
  Resolved<long> mtp_prompt_window;  // draft catches up on only the last N prompt tokens (0 = all)
  Resolved<long> mtp_cpu_experts;
  // Graph allocator admission floor in MiB. 0 leaves the built-in default
  // (family-specific). Replaces the family-specific alloc-floor env knobs.
  Resolved<long> alloc_floor_mib;
  Resolved<long> storage_timeout_ms;
  Resolved<long> ring_spin_us;
  Resolved<long> ple_row_cache;
  Resolved<long> batch_d2d_unpack;
  Resolved<long> shared_cpu_oracle;
  Resolved<long> hc_async_readback;
  Resolved<long> hc_disable_fused_post;
  Resolved<long> router_compare;
  Resolved<long> disable_router_bf16;
  Resolved<long> wuv_int8;
  Resolved<long> device_route;
  Resolved<long> adaptive_policy;
  Resolved<long> prefill_device_state;
  Resolved<long> host_node;
  Resolved<long> graph_host_offset;
  Resolved<long> graph_mlock;
  Resolved<long> graph_register;
  Resolved<long> mtp_window;
  Resolved<long> partial_gate_up;
  Resolved<long> decode_kv_capacity;
  Resolved<long> outproj_gpu;
  Resolved<long> native_f32_graph;
  Resolved<long> decode_gpu_hc;
  Resolved<long> gpu_prefill;
  Resolved<long> cache_moe_graph;
  Resolved<long> cache_moe_decode;
  Resolved<long> cache_moe_async_upload;
  Resolved<long> cache_moe_async_bounce_upload;
  Resolved<long> cache_moe_cpu_cold;
  Resolved<long> cache_moe_cpu_cold_decode;
  Resolved<long> full_graph_decode;
  Resolved<long> full_graph_use_ram_cache;
  // DeepSeek V4.1 Engram (conditional-memory) table storage:
  // -1 = auto (default): mmap if DDR has room for MoE + >=40% of Engram,
  //      else buffered on-demand reads with bounded LRU cache.
  // 0 = mmap NVMe, 1 = buffered on-demand reads with bounded LRU cache.
  Resolved<long> engram_storage_mode;
  Resolved<long> engram_cache_mb;   // 0 = default row count (8192) for mode 1
  Resolved<long> pilot_k;
  Resolved<long> pilot_cold_k;
  Resolved<long> pilot_gate;
  Resolved<double> pilot_ddr_threshold;
  Resolved<double> pilot_vram_threshold;
  Resolved<long> pilot_gate_min_samples;
  Resolved<long> pilot_promote_mode;
};

// Diagnostics: never hashed, never drift-checked.
struct DiagnosticSettings {
  Resolved<std::string> usage_record_file;  // survey mode: write per-expert route counts here at shutdown
  Resolved<std::string> diag_dump_dir;     // CPU graph boundary snapshot directory
  Resolved<std::string> prefill_boundary_dump; // prefill boundary dump directory
  Resolved<std::string> decode_logits_dump; // decode logits dump file
  Resolved<std::string> prefill_final_hidden_dump; // prefill final hidden dump file
  Resolved<long> prefill_boundary_layer;     // -1 = all layers
  Resolved<long> prefill_boundary_first_pos;
  Resolved<long> prefill_boundary_last_pos;  // -1 = no upper bound
  Resolved<std::string> hc_compare_dump;   // HC compare dump directory
  Resolved<long> hc_compare;               // HC compare oracle (default off)
  Resolved<long> preflight_strict;         // bool: a preflight finding aborts instead of warning
};

struct ResolvedSettings {
  Family family = Family::Other;
  GraphSettings tun;
  DiagnosticSettings diag;
  std::vector<std::string> warnings;
};

using EnvView = std::function<const char *(const char *)>;
using ConfigValues = std::map<std::string, std::string>;
using CliValues = std::map<std::string, std::string>;

enum class Parse { IntStrict, IntAtoi, FlagOn, FlagUnlessOff, TriState, EqualsOne, RealOrAuto, Text };

struct Alias {
  const char *env;
  Family only; // scope, ignored when `all`
  bool all;
};
inline Alias any_family(const char *env) { return {env, Family::Other, true}; }
inline Alias only_family(Family f, const char *env) { return {env, f, false}; }

inline std::string cli_option(const char *name) {
  std::string option = "--graph-";
  for (const char *p = name; *p; ++p)
    option += *p == '_' ? '-' : *p;
  return option;
}

template <class T> struct Field {
  const char *name;
  Resolved<T> &(*ref)(ResolvedSettings &);
  T dflt;
  Parse parse;
  FamilyMask claims;          // adapters that consume it; 0 is a table error
  std::vector<Alias> aliases; // priority order; the first present value wins
  bool diagnostic;
};

#define ZEROMOE_SETTINGS_REF(member_path) \
  [](ResolvedSettings &r) -> decltype((r.member_path)) { return r.member_path; }

inline const std::vector<Field<long>> &long_fields() {
  using F = Family;
  static const std::vector<Field<long>> t = {
      {"device_expert_layers", ZEROMOE_SETTINGS_REF(tun.device_expert_layers), 2, Parse::IntStrict,
       claims_for(F::Qwen, F::Glm, F::Ling),
{}, false},
      {"device_expert_trailing", ZEROMOE_SETTINGS_REF(tun.device_expert_trailing), 0, Parse::FlagOn,
       claims_for(F::Qwen),
{}, false},
      {"phase_cache_mib", ZEROMOE_SETTINGS_REF(tun.phase_cache_mib), 0, Parse::IntStrict,
       kClaimAll, {}, false},
      {"phase_cache_reserve_mib", ZEROMOE_SETTINGS_REF(tun.phase_cache_reserve_mib), 512, Parse::IntStrict,
       kClaimAll, {}, false},
      {"prefill_chunk", ZEROMOE_SETTINGS_REF(tun.prefill_chunk), 0, Parse::IntAtoi,
       claims_for(F::MiMo2, F::Ling, F::Glm, F::Other, F::NemoChonk), {}, false},
      {"prefill_min_batch", ZEROMOE_SETTINGS_REF(tun.prefill_min_batch), 64, Parse::IntStrict,
       claims_for(F::MiMo2, F::Ling), {}, false},
      {"prefill_op_offload", ZEROMOE_SETTINGS_REF(tun.prefill_op_offload), -1, Parse::TriState,
       claims_for(F::MiMo2, F::Glm, F::Qwen, F::NemoChonk),
       {}, false},
      {"prefill_offload_min_tokens", ZEROMOE_SETTINGS_REF(tun.prefill_offload_min_tokens), 256, Parse::IntStrict,
       claims_for(F::MiMo2, F::NemoChonk), {}, false},
      {"prefill_moe_sub", ZEROMOE_SETTINGS_REF(tun.prefill_moe_sub), 2048, Parse::IntStrict,
       claims_for(F::MiMo2, F::Glm, F::Ling), {}, false},
      {"offload_pinned_pct", ZEROMOE_SETTINGS_REF(tun.offload_pinned_pct), 50, Parse::IntStrict,
       claims_for(F::MiMo2, F::NemoChonk), {}, false},
      {"offload_pin", ZEROMOE_SETTINGS_REF(tun.offload_pin), 1, Parse::FlagUnlessOff,
       claims_for(F::MiMo2, F::NemoChonk), {}, false},
      {"offload_async", ZEROMOE_SETTINGS_REF(tun.offload_async), 0, Parse::FlagOn,
       claims_for(F::Glm), {}, false},
      {"offload_retarget", ZEROMOE_SETTINGS_REF(tun.offload_retarget), 1, Parse::FlagUnlessOff,
       kClaimAll, {}, false},
      {"offload_pin_transient", ZEROMOE_SETTINGS_REF(tun.offload_pin_transient), 0, Parse::FlagOn,
       kClaimAll, {}, false},
      {"offload_seed_par", ZEROMOE_SETTINGS_REF(tun.offload_seed_par), 8, Parse::IntStrict,
       kClaimAll, {}, false},
      {"offload_transient_par", ZEROMOE_SETTINGS_REF(tun.offload_transient_par), 8, Parse::IntStrict,
       kClaimAll, {}, false},
      {"mem_guard_floor_mb", ZEROMOE_SETTINGS_REF(tun.mem_guard_floor_mb), -1, Parse::IntAtoi,
       kClaimAll, {}, false},
      {"dense_scratch_reserve_mb", ZEROMOE_SETTINGS_REF(tun.dense_scratch_reserve_mb), 256, Parse::IntStrict,
       kClaimAll, {}, false},
      {"offload_first_layer", ZEROMOE_SETTINGS_REF(tun.offload_first_layer), -1, Parse::IntAtoi,
       claims_for(F::Glm), {}, false},
      {"gpu_assist_slots", ZEROMOE_SETTINGS_REF(tun.gpu_assist_slots), 0, Parse::IntStrict,
       claims_for(F::MiMo2, F::Glm, F::NemoChonk),
       {}, false},
      {"use_gpu1", ZEROMOE_SETTINGS_REF(tun.use_gpu1), 1, Parse::FlagUnlessOff,
       claims_for(F::MiMo2), {}, false},
      {"ingraph_moe", ZEROMOE_SETTINGS_REF(tun.ingraph_moe), 1, Parse::FlagUnlessOff,
       claims_for(F::MiMo2), {}, false},
      {"offload_thp", ZEROMOE_SETTINGS_REF(tun.offload_thp), 0, Parse::EqualsOne,
       claims_for(F::Glm), {}, false},
      {"offload_split_reads", ZEROMOE_SETTINGS_REF(tun.offload_split_reads), 0, Parse::EqualsOne,
       claims_for(F::Glm), {}, false},
      {"offload_byte_cap", ZEROMOE_SETTINGS_REF(tun.offload_byte_cap), 0, Parse::EqualsOne,
       claims_for(F::Glm), {}, false},
      {"offload_pin_dma", ZEROMOE_SETTINGS_REF(tun.offload_pin_dma), -1, Parse::EqualsOne,
       claims_for(F::Glm), {}, false},
      {"offload_seed_gpu1_hot", ZEROMOE_SETTINGS_REF(tun.offload_seed_gpu1_hot), 1, Parse::EqualsOne,
       claims_for(F::Glm), {}, false},
      {"early_ready", ZEROMOE_SETTINGS_REF(tun.early_ready), -1, Parse::TriState,
       claims_for(F::Glm, F::NemoChonk), {}, false},
      {"early_ready_skip_all_hot", ZEROMOE_SETTINGS_REF(tun.early_ready_skip_all_hot), 0, Parse::FlagOn,
       claims_for(Family::Other, Family::MiMo2, Family::Ling, Family::Glm, Family::Qwen), {}, false},
      {"early_ready_async_output", ZEROMOE_SETTINGS_REF(tun.early_ready_async_output), 1, Parse::FlagUnlessOff,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_resident_tables", ZEROMOE_SETTINGS_REF(tun.early_ready_resident_tables), 1, Parse::FlagUnlessOff,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_stage_verify", ZEROMOE_SETTINGS_REF(tun.early_ready_stage_verify), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_all_split", ZEROMOE_SETTINGS_REF(tun.early_ready_all_split), 1, Parse::FlagUnlessOff,
       claims_for(Family::Qwen), {}, false},
      {"decode_topk", ZEROMOE_SETTINGS_REF(tun.decode_topk), 0, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_prelaunch", ZEROMOE_SETTINGS_REF(tun.early_ready_prelaunch), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_predict", ZEROMOE_SETTINGS_REF(tun.early_ready_predict), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_predict_layer", ZEROMOE_SETTINGS_REF(tun.early_ready_predict_layer), -1, Parse::IntAtoi,
       claims_for(Family::Qwen), {}, false},
      {"split_load", ZEROMOE_SETTINGS_REF(tun.split_load), 1, Parse::FlagUnlessOff,
       claims_for(F::Glm), {}, false},
      {"lane_with_gpu1", ZEROMOE_SETTINGS_REF(tun.lane_with_gpu1), 1, Parse::FlagUnlessOff,
       claims_for(F::Glm), {}, false},
      {"pilot_copy", ZEROMOE_SETTINGS_REF(tun.pilot_copy), 1, Parse::FlagUnlessOff,
       claims_for(F::Glm), {}, false},
      {"dynamic_cache", ZEROMOE_SETTINGS_REF(tun.dynamic_cache), 0, Parse::FlagOn,
       claims_for(F::Glm), {}, false},
      {"pilot_stage", ZEROMOE_SETTINGS_REF(tun.pilot_stage), 0, Parse::IntStrict,
       claims_for(F::Glm), {}, false},
      {"pilot_prefetch", ZEROMOE_SETTINGS_REF(tun.pilot_prefetch), 0, Parse::IntStrict,
       claims_for(F::Glm), {}, false},
      {"assist_device", ZEROMOE_SETTINGS_REF(tun.assist_device), -1, Parse::IntAtoi,
       claims_for(F::Glm), {}, false},
      {"assist2_device", ZEROMOE_SETTINGS_REF(tun.assist2_device), -1, Parse::IntAtoi,
       claims_for(F::Glm), {}, false},
      {"prefill_gpu1", ZEROMOE_SETTINGS_REF(tun.prefill_gpu1), 1, Parse::FlagUnlessOff,
       claims_for(F::Glm), {}, false},
      {"gpu1_min_layer", ZEROMOE_SETTINGS_REF(tun.gpu1_min_layer), 0, Parse::IntStrict,
       claims_for(F::Glm, F::Qwen), {}, false},
      {"dsa_cpu_lane", ZEROMOE_SETTINGS_REF(tun.dsa_cpu_lane), 0, Parse::FlagOn,
       claims_for(F::Glm), {}, false},
      {"sparse_decode_reserve", ZEROMOE_SETTINGS_REF(tun.sparse_decode_reserve), 1024, Parse::IntStrict,
       claims_for(F::Glm), {}, false},
      {"prefill_prefetch", ZEROMOE_SETTINGS_REF(tun.prefill_prefetch), -1, Parse::TriState,
       claims_for(F::Glm), {}, false},
      {"promote_budget", ZEROMOE_SETTINGS_REF(tun.promote_budget), 0, Parse::IntStrict,
       claims_for(Family::Glm), {}, false},
      {"window_assist_slots", ZEROMOE_SETTINGS_REF(tun.window_assist_slots), 6, Parse::IntStrict,
       claims_for(Family::Glm, Family::NemoChonk), {}, false},
      {"window_assist2_slots", ZEROMOE_SETTINGS_REF(tun.window_assist2_slots), 2, Parse::IntStrict,
       claims_for(Family::Glm, Family::NemoChonk), {}, false},
      {"prefill_ahead", ZEROMOE_SETTINGS_REF(tun.prefill_ahead), 2, Parse::IntStrict,
       claims_for(F::Glm), {}, false},
      {"cpu_lm_head", ZEROMOE_SETTINGS_REF(tun.cpu_lm_head), 0, Parse::FlagOn,
       claims_for(F::Glm), {}, false},
      {"gpu_assist2_slots", ZEROMOE_SETTINGS_REF(tun.gpu_assist2_slots), 1, Parse::IntAtoi,
       claims_for(F::Glm, F::MiMo2, F::NemoChonk),
       {}, false},
      {"promo_cap", ZEROMOE_SETTINGS_REF(tun.promo_cap), 12, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"decode_reserve_trim_mib", ZEROMOE_SETTINGS_REF(tun.decode_reserve_trim_mib), 0, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"promo_burst", ZEROMOE_SETTINGS_REF(tun.promo_burst), 20, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"promo_min_misses", ZEROMOE_SETTINGS_REF(tun.promo_min_misses), 2, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"promo_freq_weight", ZEROMOE_SETTINGS_REF(tun.promo_freq_weight), 4096, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"promo_decay_every", ZEROMOE_SETTINGS_REF(tun.promo_decay_every), 16000000, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"mtp_cpu_experts", ZEROMOE_SETTINGS_REF(tun.mtp_cpu_experts), 0, Parse::FlagOn,
       claims_for(Family::Glm, Family::NemoChonk), {}, false},
      {"mtp_prefill_overlap", ZEROMOE_SETTINGS_REF(tun.mtp_prefill_overlap), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"mtp_target_head_subset", ZEROMOE_SETTINGS_REF(tun.mtp_target_head_subset), 1, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"mtp_prompt_window", ZEROMOE_SETTINGS_REF(tun.mtp_prompt_window), 2048, Parse::IntStrict,
       claims_for(Family::Qwen, Family::NemoChonk), {}, false},
      {"alloc_floor_mib", ZEROMOE_SETTINGS_REF(tun.alloc_floor_mib), 1024, Parse::IntStrict,
       claims_for(F::Qwen, F::Glm, F::Other), {}, false},
      {"storage_timeout_ms", ZEROMOE_SETTINGS_REF(tun.storage_timeout_ms), 100, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"ring_spin_us", ZEROMOE_SETTINGS_REF(tun.ring_spin_us), 0, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"ple_row_cache", ZEROMOE_SETTINGS_REF(tun.ple_row_cache), 1, Parse::FlagUnlessOff,
       claims_for(Family::Qwen), {}, false},
      {"batch_d2d_unpack", ZEROMOE_SETTINGS_REF(tun.batch_d2d_unpack), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"shared_cpu_oracle", ZEROMOE_SETTINGS_REF(tun.shared_cpu_oracle), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"hc_async_readback", ZEROMOE_SETTINGS_REF(tun.hc_async_readback), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"hc_disable_fused_post", ZEROMOE_SETTINGS_REF(tun.hc_disable_fused_post), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"router_compare", ZEROMOE_SETTINGS_REF(tun.router_compare), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"device_route", ZEROMOE_SETTINGS_REF(tun.device_route), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"adaptive_policy", ZEROMOE_SETTINGS_REF(tun.adaptive_policy), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"wuv_int8", ZEROMOE_SETTINGS_REF(tun.wuv_int8), 0, Parse::FlagOn,
       kClaimAll, {}, false},
      {"disable_router_bf16", ZEROMOE_SETTINGS_REF(tun.disable_router_bf16), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"prefill_device_state", ZEROMOE_SETTINGS_REF(tun.prefill_device_state), 1, Parse::FlagUnlessOff,
       claims_for(Family::Qwen), {}, false},
      {"host_node", ZEROMOE_SETTINGS_REF(tun.host_node), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"graph_host_offset", ZEROMOE_SETTINGS_REF(tun.graph_host_offset), 32, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"graph_mlock", ZEROMOE_SETTINGS_REF(tun.graph_mlock), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"graph_register", ZEROMOE_SETTINGS_REF(tun.graph_register), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"mtp_window", ZEROMOE_SETTINGS_REF(tun.mtp_window), 1, Parse::FlagUnlessOff,
       claims_for(Family::Qwen), {}, false},
      {"partial_gate_up", ZEROMOE_SETTINGS_REF(tun.partial_gate_up), 0, Parse::FlagOn,
       claims_for(Family::Qwen), {}, false},
      {"decode_kv_capacity", ZEROMOE_SETTINGS_REF(tun.decode_kv_capacity), 2048, Parse::IntStrict,
       claims_for(Family::Qwen), {}, false},
      {"outproj_gpu", ZEROMOE_SETTINGS_REF(tun.outproj_gpu), 1, Parse::FlagUnlessOff,
       claims_for(Family::Other), {}, false},
      {"native_f32_graph", ZEROMOE_SETTINGS_REF(tun.native_f32_graph), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"decode_gpu_hc", ZEROMOE_SETTINGS_REF(tun.decode_gpu_hc), 1, Parse::FlagUnlessOff,
       claims_for(Family::Other), {}, false},
      {"gpu_prefill", ZEROMOE_SETTINGS_REF(tun.gpu_prefill), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"cache_moe_graph", ZEROMOE_SETTINGS_REF(tun.cache_moe_graph), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"cache_moe_decode", ZEROMOE_SETTINGS_REF(tun.cache_moe_decode), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"cache_moe_async_upload", ZEROMOE_SETTINGS_REF(tun.cache_moe_async_upload), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"cache_moe_async_bounce_upload", ZEROMOE_SETTINGS_REF(tun.cache_moe_async_bounce_upload), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"cache_moe_cpu_cold", ZEROMOE_SETTINGS_REF(tun.cache_moe_cpu_cold), 0, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"cache_moe_cpu_cold_decode", ZEROMOE_SETTINGS_REF(tun.cache_moe_cpu_cold_decode), 1, Parse::FlagOn,
       claims_for(Family::Other), {}, false},
      {"full_graph_decode", ZEROMOE_SETTINGS_REF(tun.full_graph_decode), 1, Parse::FlagUnlessOff,
       claims_for(Family::Other), {}, false},
      {"full_graph_use_ram_cache", ZEROMOE_SETTINGS_REF(tun.full_graph_use_ram_cache), 0, Parse::FlagOn,
       kClaimAll, {}, false},
      {"engram_storage_mode", ZEROMOE_SETTINGS_REF(tun.engram_storage_mode), -1, Parse::IntStrict,
       claims_for(Family::Other), {}, false},
      {"engram_cache_mb", ZEROMOE_SETTINGS_REF(tun.engram_cache_mb), 0, Parse::IntStrict,
       claims_for(Family::Other), {}, false},
      {"pilot_k", ZEROMOE_SETTINGS_REF(tun.pilot_k), 0, Parse::IntStrict,
       claims_for(Family::Other), {}, false},
      {"pilot_cold_k", ZEROMOE_SETTINGS_REF(tun.pilot_cold_k), 0, Parse::IntStrict,
       claims_for(Family::Other), {}, false},
      {"pilot_gate", ZEROMOE_SETTINGS_REF(tun.pilot_gate), 1, Parse::FlagUnlessOff,
       claims_for(Family::Other), {}, false},
      {"pilot_gate_min_samples", ZEROMOE_SETTINGS_REF(tun.pilot_gate_min_samples), 30, Parse::IntStrict,
       claims_for(Family::Other), {}, false},
      {"pilot_promote_mode", ZEROMOE_SETTINGS_REF(tun.pilot_promote_mode), 0, Parse::IntStrict,
       claims_for(Family::Other), {}, false},
      {"preflight_strict", ZEROMOE_SETTINGS_REF(diag.preflight_strict), 0, Parse::FlagOn,
       kClaimAll, {}, true},
      {"hc_compare", ZEROMOE_SETTINGS_REF(diag.hc_compare), 0, Parse::FlagOn,
       kClaimAll, {}, true},
      {"prefill_boundary_layer", ZEROMOE_SETTINGS_REF(diag.prefill_boundary_layer), 0, Parse::IntAtoi,
       kClaimAll, {}, true},
      {"prefill_boundary_first_pos", ZEROMOE_SETTINGS_REF(diag.prefill_boundary_first_pos), 0, Parse::IntStrict,
       kClaimAll, {}, true},
      {"prefill_boundary_last_pos", ZEROMOE_SETTINGS_REF(diag.prefill_boundary_last_pos), -1, Parse::IntAtoi,
       kClaimAll, {}, true},
  };
  return t;
}

inline const std::vector<Field<double>> &real_fields() {
  static const std::vector<Field<double>> t = {
      {"offload_ddr_gib", ZEROMOE_SETTINGS_REF(tun.offload_ddr_gib), -1.0, Parse::RealOrAuto,
       claims_for(Family::MiMo2, Family::Glm, Family::NemoChonk),
       {}, false},
      {"offload_pinned_fraction", ZEROMOE_SETTINGS_REF(tun.offload_pinned_fraction), 0.5, Parse::RealOrAuto,
       claims_for(Family::Glm), {}, false},
      {"offload_probation_fraction", ZEROMOE_SETTINGS_REF(tun.offload_probation_fraction), 0.25, Parse::RealOrAuto,
       claims_for(Family::Glm), {}, false},
      {"pilot_ddr_threshold", ZEROMOE_SETTINGS_REF(tun.pilot_ddr_threshold), 0.5, Parse::RealOrAuto,
       claims_for(Family::Other), {}, false},
      {"pilot_vram_threshold", ZEROMOE_SETTINGS_REF(tun.pilot_vram_threshold), 0.9, Parse::RealOrAuto,
       claims_for(Family::Other), {}, false},
      {"soft_pin_gib", ZEROMOE_SETTINGS_REF(tun.soft_pin_gib), 6.0, Parse::RealOrAuto,
       claims_for(Family::Qwen), {}, false},
      {"gpu1_hot_gib", ZEROMOE_SETTINGS_REF(tun.gpu1_hot_gib), 0.0, Parse::RealOrAuto,
       claims_for(Family::Glm, Family::Qwen, Family::NemoChonk), {}, false},
      {"core_hot_gib", ZEROMOE_SETTINGS_REF(tun.core_hot_gib), -1.0, Parse::RealOrAuto,
       claims_for(Family::Glm, Family::NemoChonk), {}, false},
      {"graph_pin_gb", ZEROMOE_SETTINGS_REF(tun.graph_pin_gb), 0.0, Parse::RealOrAuto,
       claims_for(Family::Glm), {}, false},
      {"graph_resident_gb", ZEROMOE_SETTINGS_REF(tun.graph_resident_gb), 0.0, Parse::RealOrAuto,
       claims_for(Family::Glm), {}, false},
      {"prefill_split", ZEROMOE_SETTINGS_REF(tun.prefill_split), 0.63, Parse::RealOrAuto,
       claims_for(Family::Glm), {}, false},
  };
  return t;
}

inline const std::vector<Field<std::string>> &text_fields() {
  static const std::vector<Field<std::string>> t = {
      {"offload_usage_file", ZEROMOE_SETTINGS_REF(tun.offload_usage_file), std::string(), Parse::Text,
       claims_for(Family::MiMo2, Family::Glm, Family::NemoChonk),
       {}, false},
      {"route_tap", ZEROMOE_SETTINGS_REF(tun.route_tap), std::string(), Parse::Text,
       claims_for(Family::Glm), {}, false},
      {"full_graph_usage_file", ZEROMOE_SETTINGS_REF(tun.full_graph_usage_file), std::string(), Parse::Text,
       claims_for(Family::Glm), {}, false},
      {"offload_evict", ZEROMOE_SETTINGS_REF(tun.offload_evict), std::string("dontneed"), Parse::Text,
       kClaimAll, {}, false},
      {"cuda_schedule", ZEROMOE_SETTINGS_REF(tun.cuda_schedule), std::string("auto"), Parse::Text,
       kClaimAll, {}, false},
      {"gpu1_layers", ZEROMOE_SETTINGS_REF(tun.gpu1_layers), std::string(), Parse::Text,
       claims_for(Family::Glm, Family::Qwen), {}, false},
      {"usage_record_file", ZEROMOE_SETTINGS_REF(diag.usage_record_file), std::string(), Parse::Text,
       claims_for(Family::MiMo2, Family::Glm, Family::NemoChonk), {}, true},
      {"diag_dump_dir", ZEROMOE_SETTINGS_REF(diag.diag_dump_dir), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, true},
      {"prefill_boundary_dump", ZEROMOE_SETTINGS_REF(diag.prefill_boundary_dump), std::string(), Parse::Text,
       kClaimAll, {}, true},
      {"decode_logits_dump", ZEROMOE_SETTINGS_REF(diag.decode_logits_dump), std::string(), Parse::Text,
       kClaimAll, {}, true},
      {"prefill_final_hidden_dump", ZEROMOE_SETTINGS_REF(diag.prefill_final_hidden_dump), std::string(), Parse::Text,
       kClaimAll, {}, true},
      {"hc_compare_dump", ZEROMOE_SETTINGS_REF(diag.hc_compare_dump), std::string(), Parse::Text,
       kClaimAll, {}, true},
      {"gpu1_whole_layers", ZEROMOE_SETTINGS_REF(tun.gpu1_whole_layers), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"mtp_draft_vocab", ZEROMOE_SETTINGS_REF(tun.mtp_draft_vocab), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"assist_cost_us", ZEROMOE_SETTINGS_REF(tun.assist_cost_us), std::string(), Parse::Text,
       claims_for(Family::Glm, Family::NemoChonk), {}, false},
      {"dense_requant", ZEROMOE_SETTINGS_REF(tun.dense_requant), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"remote_experts", ZEROMOE_SETTINGS_REF(tun.remote_experts), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"remote_expert_set", ZEROMOE_SETTINGS_REF(tun.remote_expert_set), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_stage_layer", ZEROMOE_SETTINGS_REF(tun.early_ready_stage_layer), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"early_ready_ridge", ZEROMOE_SETTINGS_REF(tun.early_ready_ridge), std::string(), Parse::Text,
       claims_for(Family::Qwen), {}, false},
      {"offload_policy", ZEROMOE_SETTINGS_REF(tun.offload_policy), std::string("lru"), Parse::Text,
       claims_for(Family::Glm), {}, false},
      {"offload_mirror", ZEROMOE_SETTINGS_REF(tun.offload_mirror), std::string(), Parse::Text,
       claims_for(Family::Glm), {}, false},
      {"offload_store", ZEROMOE_SETTINGS_REF(tun.offload_store), std::string(), Parse::Text,
       claims_for(Family::Glm), {}, false},
      {"offload_model", ZEROMOE_SETTINGS_REF(tun.offload_model), std::string(), Parse::Text,
       claims_for(Family::Glm), {}, false},
  };
  return t;
}

// Capability: a TOML key is accepted only if one of the model's adapters
// consumes it. `claims` is explicit because alias visibility is wider for Ling
// (it reads the Glm names when the shared graph is active) while the native
// Ling graph does not consume the GLM offload tier. The loader adds the Glm
// adapter to the list for Ling's shared-graph modes.
template<class T> inline bool applies(const Field<T> &f, Family fam) {
  return (f.claims & family_bit(fam)) != 0;
}

inline bool boolean(Parse p) {
  return p == Parse::FlagOn || p == Parse::FlagUnlessOff || p == Parse::EqualsOne;
}
inline bool auto_flag(const std::string &name, Parse p) {
  return p == Parse::TriState || name == "offload_pin_dma";
}

inline bool valid_integer(const std::string &name, long n) {
  // 0 is the explicit "no whole-layer block" sentinel (global-pool recipe);
  // an enabled block needs at least 2 complete layers.
  if (name == "device_expert_layers") return n == 0 || (n >= 2 && n <= 48);
  if (name == "offload_first_layer") return n >= -1 && n <= 1000000;
  if (name == "prefill_min_batch") return n > 0 && n <= 1000000;
  if (name == "offload_pinned_pct") return n >= 0 && n <= 100;
  if (name == "gpu_assist2_slots") return n >= 0 && n <= 8;
  if (name == "pilot_stage" || name == "pilot_prefetch") return n >= 0 && n <= 8;
  if (name == "alloc_floor_mib") return n >= 0 && n <= 4096;
  if (name == "storage_timeout_ms") return n >= 0 && n <= 30000;
  if (name == "ring_spin_us") return n >= 0 && n <= 1000;
  if (name.starts_with("prefill_boundary_")) return n >= -1 && n <= 1000000;
  if (name == "early_ready_predict_layer") return n >= -1 && n <= 1000000;
  if (name == "graph_host_offset") return n >= 0 && n <= 4096;
  if (name == "sparse_decode_reserve") return n >= 0 && n <= 1000000;
  if (name == "decode_reserve_trim_mib") return n >= 0 && n <= 4096;
  if (name == "decode_topk") return n >= 0 && n <= 1024;
  if (name == "assist_device") return n >= -1 && n <= 1000;
if (name == "mem_guard_floor_mb")
  return n == -1 || n >= kMinimumConfigurableMemGuardFloorMiB;
  if (name == "engram_storage_mode") return n >= -1 && n <= 1;
  if (name == "gpu1_min_layer") return n >= 0 && n <= 1000000;
  if (name == "gpu1_min_layer") return n >= 0 && n <= 1000000;
  if (name == "assist2_device") return n >= -1 && n <= 1000;
  if (name == "prefill_ahead") return n >= 0 && n <= 1000;
  if (name == "promote_budget") return n >= 0 && n <= 1024;
  if (name == "window_assist_slots" || name == "window_assist2_slots") return n >= 0 && n <= 8;
  if (name == "pilot_k") return n >= 0 && n <= 16;
  if (name == "pilot_cold_k") return n >= 0 && n <= 8;
  if (name == "pilot_gate_min_samples") return n >= 1 && n <= 1000000;
  if (name == "pilot_promote_mode") return n >= 0 && n <= 2;
  // Default is 16,000,000: "effectively never" for a session, but still a uint32 knob.
  if (name == "promo_decay_every") return n >= 0 && n <= 4294967295L;
  return n >= 0 && n <= 1048576;
}

template<class Fn> inline void each_field(Fn fn) {
  for (const auto &f : long_fields()) fn(f);
  for (const auto &f : real_fields()) fn(f);
  for (const auto &f : text_fields()) fn(f);
}

inline bool cli_setting_name(const std::string &option, std::string &name) {
  bool found = false;
  each_field([&](const auto &f) {
    if (option == cli_option(f.name)) { name = f.name; found = true; }
  });
  return found;
}

inline const char *family_name(Family fam) {
  switch (fam) {
  case Family::Other: return "shared";
  case Family::MiMo2: return "mimo2";
  case Family::Ling: return "ling";
  case Family::Glm: return "glm";
  case Family::Qwen: return "qwen4exp";
  case Family::NemoChonk: return "nemochonk";
  }
  throw std::invalid_argument("unknown graph family");
}

inline const char *meaning(const std::string &name) {
  static const std::map<std::string, const char *> descriptions{
      {"device_expert_layers", "Whole expert layers resident on GPU (0, or 2..48); 0 keeps shared-cache/global-pool placement. Separate partial hotset budget."},
      {"device_expert_trailing", "Place the whole GPU-resident expert block at the end (llama.cpp -ncmoe style) rather than the start; only used when device_expert_layers is nonzero."},
      {"phase_cache_mib", "Optional decode-hot VRAM extension, in MiB; 0 disables it. Additional to the main expert cache."},
      {"phase_cache_reserve_mib", "Free VRAM retained for decode workspace when sizing the phase cache, in MiB."},
      {"prefill_chunk", "Prompt tokens per graph chunk (MiMo maximum: 4096; GLM cluster default 63; DeepSeek two-host: chunks pipelined across the hosts, multiple of 8); 0 lets the family/engine decide. Not a context limit."},
      {"prefill_min_batch", "Smallest multi-token prefill graph batch; smaller batches use single-token steps."},
      {"prefill_op_offload", "Copy host experts to GPU for prefill: true, false or \"auto\". Requires family support and workspace."},
      {"prefill_offload_min_tokens", "Minimum prompt batch in tokens for MiMo GPU expert op-offload."},
      {"prefill_moe_sub", "Prefill chunks longer than this many tokens run their GPU expert branches in slices of this size, which bounds the workspace; 0 disables slicing."},
      {"offload_pinned_pct", "MiMo host arena percentage backed by pinned RAM (0..100); raises nonpageable memory usage."},
      {"offload_pin", "Allow MiMo expert-arena pinning for DMA; false can reduce host-to-GPU bandwidth."},
      {"offload_async", "Overlap GLM/Ling offload reads rather than performing them synchronously."},
      {"offload_retarget", "Offload page-reusing eviction (default on)."},
      {"offload_pin_transient", "Pin transient offload experts (default off)."},
      {"offload_seed_par", "Offload seed parallelism (default 8)."},
      {"offload_transient_par", "Offload transient read parallelism (default 8)."},
      {"mem_guard_floor_mb", "Memory guard stop floor in MB (-1 default; >=4608 overrides)."},
      {"dense_scratch_reserve_mb", "Dense scratch reserve in MB (default 256)."},
      {"offload_first_layer", "First GLM/Ling layer in the host offload tier; -1 leaves the tier disabled."},
      {"gpu_assist_slots", "Concurrent staging slots for host experts computed on GPU; consumes extra VRAM."},
      {"assist_cost_us", "Balanced GPU assist: fixed per-expert costs \"cpu,assist0,assist1\" in microseconds; empty = 417,600,980 (RTX 3090 + RTX 5060 Ti) for GLM, unbalanced for NemoChonk. \"learn\" estimates them from timings, which makes the CPU/GPU split, and so the output, differ from run to run."},
      {"gpu_assist2_slots", "Second assist-ring staging slots (0..8); used by GLM and MiMo."},
      {"use_gpu1", "Allow MiMo's second-GPU path when the configured topology provides one."},
      {"ingraph_moe", "MiMo in-graph MoE (default on)."},
      {"offload_thp", "Request transparent huge pages for the GLM/Ling host expert arena."},
      {"offload_split_reads", "Use the GLM/Ling split expert-read path."},
      {"offload_byte_cap", "Account GLM/Ling offload-pool capacity in bytes rather than uniform slots."},
      {"offload_pin_dma", "Pin GLM/Ling host DMA storage: true, false or \"auto\" (when GPU assist is active)."},
      {"offload_seed_gpu1_hot", "Seed the GLM/Ling second-GPU hot set during startup."},
      {"early_ready", "GLM and NemoChonk early-ready overlap lane: true, false or \"auto\" when the layer has overlap work."},
      {"early_ready_skip_all_hot", "Shared early-ready lane: skip the cold CPU graph on all-hot steps (default off)."},
      {"early_ready_async_output", "Qwen early-ready async output copy (default on)."},
      {"early_ready_resident_tables", "Qwen early-ready resident tables (default on)."},
      {"early_ready_stage_verify", "Qwen early-ready stage verification (default off)."},
      {"early_ready_all_split", "Qwen early-ready all-split (default on)."},
      {"gpu1_whole_layers", "Qwen: comma list of layers fully resident via GPU 1 (all experts GPU 0 does not hold); charged to graph_gpu1_hot_gib first."},
      {"early_ready_prelaunch", "Qwen: launch the GPU split after the early lane before the lane runs (ggml patch host-node/0004). Experimental: measured slower than the serial order on Qwen 3.8 16K MTP; default off."},
      {"early_ready_predict", "Qwen early-ready predict (default off)."},
      {"early_ready_predict_layer", "Qwen early-ready predict layer (-1 = all)."},
      {"remote_experts", "Qwen: host:port of an expert_worker that serves the graph_gpu1_hot_gib pool (empty = local)."},
      {"remote_expert_set", "Qwen: path the planned remote expert set is written to (pass it to expert_worker --set-file)."},
      {"early_ready_stage_layer", "Qwen early-ready stage layer (empty disables; 'all' or layer number)."},
      {"early_ready_ridge", "Qwen early-ready ridge table path (empty disables)."},
      {"early_ready_ridge", "Qwen early-ready ridge table path (empty disables)."},
      {"split_load", "Allow GLM split expert-load scheduling; false changes the overlap strategy."},
      {"lane_with_gpu1", "Allow the GLM overlap lane alongside second-GPU expert work."},
      {"pilot_copy", "Allow GLM pilot-driven expert-copy staging."},
      {"dynamic_cache", "Experimental GLM dynamic expert cache rather than the fixed validated placement."},
      {"pilot_stage", "GLM pilot staging depth K (0 disables)."},
      {"pilot_prefetch", "GLM pilot prefetch depth (0 disables; effective depth is at least pilot_stage)."},
      {"assist_device", "GLM assist device id (-1 uses trunk device)."},
      {"assist2_device", "GLM assist2 device id (-1 auto)."},
      {"prefill_gpu1", "Use second GPU during GLM prefill (on unless set to 0)."},
      {"gpu1_min_layer", "GLM second GPU only holds hot experts of layers >= L."},
      {"dsa_cpu_lane", "GLM DSA CPU lane (default off)."},
      {"decode_topk", "Qwen4Exp device top-k width for decode logits; 0 disables it."},
      {"sparse_decode_reserve", "GLM sparse decode reserve in tokens; 0 always uses sparse selection."},
      {"prefill_prefetch", "GLM prefill prefetch: -1 auto (on with second GPU), 0 off, 1 on."},
      {"prefill_split", "GLM prefill prefetch ring: the core GPU's share (0..1) of each layer's cold experts, the rest goes to the second GPU. \"auto\" balances the two GPUs' PCIe links (link speed x lanes); an explicit value far from that share logs a warning."},
      {"prefill_ahead", "GLM prefill read-ahead layers (0 disables)."},
      {"gpu1_hot_gib", "Hot-expert budget on the second GPU, in GiB (0 disables). GLM and NemoChonk: unset or auto fills the free VRAM."},
      {"core_hot_gib", "GLM and NemoChonk hot-expert budget on the CoreEngine GPU, in GiB (0 disables; unset or auto fills the VRAM dense weights and the graph do not need)."},
      {"window_assist_slots", "GLM and NemoChonk speculative decode windows (more than one token per pass): GPU-assist slots on the trunk GPU. A window has several times a token's cold experts, so it uses more slots than single-token decode."},
      {"window_assist2_slots", "GLM and NemoChonk speculative decode windows: GPU-assist slots on the second GPU (its link is slower; more than 2 stalls the tail)."},
      {"promote_budget", "GLM decode: copy up to this many frequently routed cold experts per token from pinned DDR into free VRAM cache slots (0 disables)."},
      {"graph_pin_gb", "GLM graph-RAM pin budget in GiB (0 uses engine default capped at 24)."},
      {"graph_resident_gb", "GLM full-graph resident expert budget in GiB (0 disables)."},
      {"cpu_lm_head", "Keep GLM output norm/weight on CPU (low-VRAM fallback; default off)."},
      {"cpu_lm_head", "Keep GLM output norm/weight on CPU (low-VRAM fallback; default off)."},
      {"offload_pinned_fraction", "Pinned fraction of the GLM/Ling host offload pool (0..1), not a GiB budget."},
      {"offload_probation_fraction", "GLM/Ling segmented-cache probation fraction (0..1); applies to the segmented policy."},
      {"offload_policy", "GLM/Ling host cache policy: \"lru\" or \"seg\". Keep the measured recipe unless benchmarking."},
      {"offload_mirror", "GLM/Ling expert mirror path; not a second model family or GPU selection."},
      {"offload_store", "GLM/Ling expert offload-store path."},
      {"offload_model", "GLM/Ling model source used by expert offload."},
      {"offload_ddr_gib", "Host expert offload budget in GiB, or \"auto\". Separate from VRAM and pinned fractions."},
      {"offload_usage_file", "Historical expert-routing counts used to choose the hot set."},
      {"route_tap", "GLM route tap output file (empty disables)."},
      {"full_graph_usage_file", "GLM full-graph usage file path (empty uses family default)."},
      {"offload_evict", "Offload eviction advice: dontneed (default) or free."},
      {"cuda_schedule", "CUDA schedule mode: auto, blocking, or spin."},
      {"gpu1_layers", "GLM GPU1 expert layer range 'a-b' (empty disables). Qwen: a decimal count N; in decode the last N layers run wholly on the second GPU (dense weights, state and all experts, one handoff in and out). Qwen per-expert split is graph_gpu1_hot_gib + graph_gpu1_min_layer instead."},
      {"alloc_floor_mib", "Graph allocator admission floor in MiB (0 keeps the family default: 1024 for Qwen, 2048 for GLM)."},
      {"storage_timeout_ms", "Qwen storage-wait timeout in milliseconds for the staged graph path (0..30000)."},
      {"ring_spin_us", "Qwen CPU offload ring spin budget in microseconds (0 disables spinning)."},
      {"ple_row_cache", "Cache PLE rows for repeated decode (on unless set to 0)."},
      {"batch_d2d_unpack", "Qwen decode fast path: batch VRAM-cache D2D copies and unpack with one scatter kernel."},
      {"shared_cpu_oracle", "Force Qwen shared experts to run on the CPU oracle for validation (default off)."},
      {"hc_async_readback", "Qwen HC async readback (default off)."},
      {"hc_disable_fused_post", "Disable Qwen fused HC post-combine (default off)."},
      {"router_compare", "Qwen router correctness oracle (default off)."},
      {"device_route", "Qwen device-side routing experiment (default off)."},
      {"cache_moe_async_upload", "DeepSeek cache-MoE async upload (default off)."},
      {"cache_moe_async_bounce_upload", "DeepSeek async DDR-to-VRAM upload bounce staging for unpinned sources (default off)."},
      {"cache_moe_cpu_cold", "DeepSeek cache-MoE DDR CPU path for prefill VRAM overflow (default off)."},
      {"cache_moe_cpu_cold_decode", "DeepSeek decode: use CPU for DDR experts when true; when false, stage resident DDR misses to VRAM for graph decode (default on)."},
      {"full_graph_decode", "DeepSeek full-graph decode (on unless set to 0)."},
      {"full_graph_use_ram_cache", "Force legacy RAM cache in graph mode (default off)."},
      {"engram_storage_mode", "DeepSeek V4.1 Engram table storage: -1 auto (default), 0 mmap NVMe, 1 buffered on-demand reads with bounded LRU cache."},
      {"engram_cache_mb", "DeepSeek V4.1 Engram LRU row cache size in MiB for storage mode 1 (0 = default 8192 rows)."},
      {"pilot_k", "DeepSeek decode pilot k (0 disables)."},
      {"pilot_cold_k", "DeepSeek decode pilot cold k (0 disables)."},
      {"pilot_gate", "DeepSeek pilot gate (on unless set to 0)."},
      {"pilot_ddr_threshold", "DeepSeek pilot DDR threshold (0..1)."},
      {"pilot_vram_threshold", "DeepSeek pilot VRAM threshold (0..1)."},
      {"pilot_gate_min_samples", "DeepSeek pilot gate minimum samples."},
      {"pilot_promote_mode", "DeepSeek pilot promote mode: 0 off, 1 main, 2 active."},
      {"adaptive_policy", "Qwen adaptive completion policy (default off)."},
      {"wuv_int8", "WUV int8 persistent storage (default off)."},
      {"disable_router_bf16", "Disable Qwen router BF16 optimization (default off)."},
      {"prefill_device_state", "Qwen prefill device-state inputs (on unless set to 0)."},
      {"host_node", "Qwen host-node mode (default off)."},
      {"graph_host_offset", "Qwen graph-RAM host pointer phase offset in bytes (default 32)."},
      {"graph_mlock", "Qwen graph-RAM mlock (default off)."},
      {"graph_register", "Qwen graph-RAM cudaHostRegister (default on for Qwen)."},
      {"mtp_window", "Qwen graph-native MTP multi-token window (on unless set to 0)."},
      {"partial_gate_up", "Qwen partial gate-up preload (default off)."},
      {"decode_kv_capacity", "Least decode KV capacity, Qwen full graph (default 2048; raised to fit the prompt and the reply)."},
      {"decode_topk", "Qwen4Exp: choose the top k decode logits on the GPU and read back only those, 0-1024 (default 0: off)."},
      {"outproj_gpu", "DeepSeek V4.1 grouped out-projection on GPU (on unless set to 0)."},
      {"native_f32_graph", "DeepSeek V4.1 native F32 graph precision mode (default off)."},
      {"decode_gpu_hc", "DeepSeek V4.1 decode hyper-connections on GPU (on unless set to 0)."},
      {"gpu_prefill", "DeepSeek V4.1 GPU prefill (default off)."},
      {"cache_moe_graph", "DeepSeek V4.1 cache-backed MoE graph (default off)."},
      {"cache_moe_decode", "DeepSeek V4.1 cache-backed MoE decode (default off)."},
      {"soft_pin_gib", "GiB of split expert arenas kept in separately freeable soft-pin buffers so prefill can reclaim them; 0 disables. Currently Qwen full-graph decode; intended to generalize to other families."},
      {"promo_cap", "Qwen4Exp adaptive expert promotion: promotions per committed token. Higher values react faster but copy more."},
      {"decode_reserve_trim_mib", "Qwen4Exp: MiB taken off the decode-time VRAM reserves (planner, hot-set admission, arena margin) so more experts stay resident. Default 0 keeps the conservative reserves (about 4.25 GiB with graph-native MTP); during a 16K decode about 2.3 GiB of the card was idle. Raise it only after checking free VRAM under your own workload; the draft build keeps its own hard cap."},
      {"promo_burst", "Qwen4Exp adaptive expert promotion: extra promotions per step during the burst window at the start of a request."},
      {"promo_min_misses", "Qwen4Exp adaptive expert promotion: misses before an expert becomes a promotion candidate."},
      {"promo_freq_weight", "Qwen4Exp adaptive expert promotion: eviction-score weight for an expert's hit count; higher keeps frequently used experts longer."},
      {"promo_decay_every", "Qwen4Exp adaptive expert promotion: halve all hit counts after this many hits; the default effectively disables decay within a session."},
      {"mtp_prompt_window", "Qwen4Exp and NemoChonk graph-native MTP: the draft head catches up on only the last N prompt tokens after prefill (earlier positions are masked out of its attention; the target still verifies every token, so output is unchanged). 0 = every prompt token, one S=1 step each (about 1.6 ms)."},
      {"mtp_cpu_experts", "GLM and NemoChonk graph-native MTP: run the draft layer's routed experts on the CPU from host memory instead of holding ~4 GiB of them in VRAM. Off by default."},
      {"mtp_prefill_overlap", "Qwen4Exp graph-native MTP: overlap draft setup with prompt prefill when free VRAM allows. Off by default."},
      {"mtp_draft_vocab", "Qwen4Exp graph-native MTP: path of a little-endian u32 token-id list (unique ids below the vocabulary). The draft head then scores only those tokens (about a third of a draft step at the full 248k vocabulary); the target still verifies every token, so output is unchanged and only draft acceptance can change. Empty (default): the whole vocabulary."},
      {"mtp_target_head_subset", "Qwen4Exp graph-native MTP: also score the TARGET LM head on the mtp_draft_vocab subset instead of the full 248k vocabulary, scattering the subset logits into a persistent floored row so the sampler, device top-k and greedy scan are unchanged. Saves about 0.83 ms per decode window (one 400 MB head matvec becomes 67 MB) at the cost of never sampling a token outside the subset (2.5% of rows in-distribution, 12% out of distribution, measured 2026-12-10). On by default since 2026-12-11 (+9% sampled MTP); takes effect only with mtp_draft_vocab and graph_decode_topk > 0. Set false for the exact full-vocabulary distribution."},
      {"dense_requant", "Qwen4Exp decode dense arena requantization: 'off' (default) keeps the file's Q8_0 dense weights; 'q6_k' or 'q5_k' requantize them during upload. The dense arena (about 2.25 GiB) is read once per decode window, so this cuts both window bandwidth and the VRAM it occupies, at the cost of output precision. Diagnostic/experimental: compare decode logits against the Q8_0 build before enabling it."},
      {"usage_record_file", "Diagnostic route-survey output path; empty disables recording. Excluded from default hashes."},
      {"diag_dump_dir", "Diagnostic CPU graph boundary snapshot directory; empty disables snapshots."},
      {"prefill_boundary_dump", "Prefill boundary dump directory; empty disables."},
      {"decode_logits_dump", "Decode logits dump file; empty writes <log file>.logits.bin at VERBOSE level, else off."},
      {"prefill_final_hidden_dump", "Prefill final hidden dump file path; empty disables."},
      {"hc_compare_dump", "HC compare dump directory; empty disables."},
      {"hc_compare", "HC compare oracle (default off)."},
      {"prefill_boundary_layer", "Prefill boundary dump layer (-1 = all)."},
      {"prefill_boundary_first_pos", "Prefill boundary dump first position."},
      {"prefill_boundary_last_pos", "Prefill boundary dump last position (-1 = no upper bound)."},
      {"preflight_strict", "Fail on graph health/performance findings rather than only warning. Does not weaken safety checks."},
  };
  const auto it = descriptions.find(name);
  if (it == descriptions.end()) throw std::logic_error("missing setting description: " + name);
  return it->second;
}

namespace detail {
inline void canonical(const Field<long> &f, const std::string &v, Resolved<long> &out) {
  long n = 0;
  if (boolean(f.parse) && !auto_flag(f.name, f.parse)) {
    if (v != "true" && v != "false") throw std::invalid_argument("expected true or false");
    n = v == "true";
  } else if (auto_flag(f.name, f.parse)) {
    if (v != "auto" && v != "true" && v != "false")
      throw std::invalid_argument("expected \"auto\", true or false");
    n = v == "auto" ? -1 : v == "true";
  } else {
    auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    if (ec != std::errc{} || end != v.data() + v.size() || !valid_integer(f.name, n))
      throw std::invalid_argument("integer outside supported range");
  }
  out = {n, Source::Toml, "graph_" + std::string(f.name), {}};
}
// Real-valued settings whose negative value means "derive it automatically"; TOML spells it "auto".
inline bool gib_auto(const char *name) {
  return std::strcmp(name, "offload_ddr_gib") == 0 || std::strcmp(name, "core_hot_gib") == 0 ||
         std::strcmp(name, "gpu1_hot_gib") == 0 || std::strcmp(name, "prefill_split") == 0;
}
inline void canonical(const Field<double> &f, const std::string &v, Resolved<double> &out) {
  double n = 0;
  if (gib_auto(f.name) && v == "auto") n = -1;
  else {
    char *end = nullptr;
    errno = 0;
    n = std::strtod(v.c_str(), &end);
    const bool fraction = std::strstr(f.name, "fraction") != nullptr;
    if (end == v.c_str() || *end || errno || !std::isfinite(n) ||
        n < 0 || n > (fraction ? 1.0 : 1048576.0))
      throw std::invalid_argument(fraction ? "expected a fraction in [0, 1]" :
                                            "expected nonnegative GiB or \"auto\"");
  }
  out = {n, Source::Toml, "graph_" + std::string(f.name), {}};
}
inline void canonical(const Field<std::string> &f, const std::string &v, Resolved<std::string> &out) {
  if (std::strcmp(f.name, "offload_policy") == 0 && v != "lru" && v != "seg")
    throw std::invalid_argument("expected \"lru\" or \"seg\"");
  out = {v, Source::Toml, "graph_" + std::string(f.name), {}};
}
}

// A family's departure from the common default. The reason is mandatory and an
// override equal to the default is rejected as redundant.
struct Override {
  Family family;
  const char *field;
  long value;
  const char *reason;
};

inline const std::vector<Override> &family_overrides() {
  static const std::vector<Override> t = {
      {Family::Glm, "device_expert_layers", 0,
       "GLM uses the shared expert cache unless a whole-layer GPU block is explicitly configured"},
      {Family::Ling, "device_expert_layers", 0,
       "Ling uses the shared expert cache unless a whole-layer GPU block is explicitly configured"},
      {Family::MiMo2, "prefill_chunk", 512,
       "chunks >= 256 tokens let op-offload beat the CPU cold-expert path (docs/models/mimo26-flash.md)"},
      {Family::MiMo2, "prefill_moe_sub", 1024,
       "the 3090 has little free memory beside the expert cache"},
      {Family::MiMo2, "prefill_min_batch", 8,
       "the default (64) made every chunk after the first run as one-token steps (docs/design/model-family-framework.md s1)"},
      {Family::Qwen, "prefill_op_offload", 1,
       "preserve Qwen's measured host-expert prefill copy default; use graph_prefill_op_offload to disable"},
      {Family::Qwen, "graph_register", 1,
       "Qwen graph-RAM expert arenas are pinned by default"},
      {Family::Glm, "gpu_assist_slots", 3,
       "GPU assist of 3 slots is the measured setting for the GLM graph (docs/GLM5.3-Flash-baseline.md)"},
      {Family::Ling, "prefill_min_batch", 2,
       "value used by Ling31FlashGraphModel before the resolver existed"},
      {Family::Ling, "prefill_op_offload", 1,
       "copy cold experts to the GPUs in batched prefill (74 vs 25 tok/s at 2K; use graph_prefill_op_offload=false to disable)"},
      {Family::Glm, "mtp_cpu_experts", 1,
       "the NextN layer's routed experts are 96% of the draft and cost ~2 ms per draft step on the CPU; in VRAM they displace ~650 hot experts (docs/models/glm53-flash.md)"},
      {Family::NemoChonk, "mtp_prompt_window", 256,
       "the draft layer reads the prompt two tokens per step, a few milliseconds each"},
      {Family::Glm, "alloc_floor_mib", 2048,
       "GLM keeps a 2 GiB graph allocator admission floor by default"},
  };
  return t;
}

namespace detail {

inline bool present(const char *v) { return v && v[0]; }

// Ling runs the shared GLM graph. It inherits the Glm alias namespace and
// family defaults. The link is one-directional: a Glm run never sees Ling's
// family overrides.
inline bool alias_applies(const Alias &a, Family fam) {
  if (a.all || a.only == fam) return true;
  return family_inherits(fam, a.only);
}

// Whether this family's resolver reads the field's TOML key or env aliases.
// This is wider than `applies` for shared-graph knobs: a Ling run that uses
// that graph resolves them through Family::Ling even though the adapter list
// credits the Glm row. A field with no aliases is gated by its claims.
template<class T> inline bool reads(const Field<T> &f, Family fam) {
  return applies(f, fam) ||
         (family_inherits(fam, Family::Glm) && applies(f, Family::Glm));
}

inline void read_long(const Field<long> &f, Family fam, const EnvView &env, Resolved<long> &out) {
  bool found = false, any_on = false;
  for (const Alias &a : f.aliases) {
    if (!alias_applies(a, fam))
      continue;
    const char *v = env(a.env);
    switch (f.parse) {
    case Parse::FlagOn:
      if (present(v)) {
        if (!found) out.origin = a.env;
        found = true;
        any_on = any_on || v[0] == '1';
      }
      break;
    case Parse::FlagUnlessOff:
      if (present(v)) {
        out.value = v[0] == '0' ? 0 : 1;
        out.src = Source::Env; out.origin = a.env;
        return;
      }
      break;
    case Parse::TriState:
      if (present(v)) {
        out.value = v[0] != '0';
        out.src = Source::Env; out.origin = a.env;
        return;
      }
      break;
    case Parse::EqualsOne:
      if (present(v)) {
        out.value = std::strcmp(v, "1") == 0 ? 1 : 0;
        out.src = Source::Env; out.origin = a.env;
        return;
      }
      break;
    case Parse::IntAtoi:
      if (present(v)) {
        out.value = std::atoi(v);
        out.src = Source::Env; out.origin = a.env;
        return;
      }
      break;
    case Parse::IntStrict:
      if (present(v)) {
        char *end = nullptr;
        errno = 0;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && errno == 0) {
          out.value = n;
          out.src = Source::Env; out.origin = a.env;
        }
        return; // a malformed value keeps the previous layer, as before
      }
      break;
    default:
      break;
    }
  }
  if (found) {
    out.value = any_on ? 1 : 0;
    out.src = Source::Env;
  }
}

} // namespace detail

// Resolves defaults -> family overrides -> TOML -> legacy env -> CLI. Errors (redundant or reasonless
// overrides, unknown fields) are appended to *err, one per line.
inline ResolvedSettings resolve_settings(Family fam, const EnvView &env, std::string *err = nullptr,
                                         const ConfigValues &config = {},
                                         const CliValues &cli = {}) {
  ResolvedSettings r;
  r.family = fam;
  auto note = [&](const std::string &m) { if (err) *err += m + "\n"; };
  for (const auto &f : long_fields()) f.ref(r).value = f.dflt;
  for (const auto &f : real_fields()) f.ref(r).value = f.dflt;
  for (const auto &f : text_fields()) f.ref(r).value = f.dflt;

  for (const Override &o : family_overrides()) {
    // A child family starts from its parent's recipe; the child's own override
    // wins because it is the exact match in this loop.
    if (o.family != fam && !family_inherits(fam, o.family))
      continue;
    const Field<long> *hit = nullptr;
    for (const auto &f : long_fields())
      if (std::strcmp(f.name, o.field) == 0) hit = &f;
    if (!hit) { note(std::string("override of unknown field ") + o.field); continue; }
    if (!o.reason || !o.reason[0]) { note(std::string("override of ") + o.field + " has no reason"); continue; }
    if (o.value == hit->dflt) { note(std::string("override of ") + o.field + " equals the default"); continue; }
    auto &slot = hit->ref(r);
    slot.value = o.value; slot.src = Source::Family; slot.reason = o.reason;
  }

  each_field([&](const auto &f) {
    const auto it = config.find(f.name);
    if (it == config.end() || !detail::reads(f, fam)) return;
    try { detail::canonical(f, it->second, f.ref(r)); }
    catch (const std::invalid_argument &e) {
      const std::string message = "graph_" + std::string(f.name) + ": " + e.what();
      if (!err) throw std::invalid_argument(message);
      note(message);
    }
  });
  if (fam == Family::MiMo2 && config.contains("prefill_chunk") &&
      r.tun.prefill_chunk.value > kMimoMaxPrefillChunk) {
    if (!err) throw std::invalid_argument("graph_prefill_chunk must be between 0 and 4096 for MiMo");
    note("graph_prefill_chunk must be between 0 and 4096 for MiMo");
  }
  for (const auto &entry : config) {
    const std::string &name = entry.first;
    bool known = false;
    each_field([&](const auto &f) { known |= name == f.name; });
    if (!known) {
      if (!err) throw std::invalid_argument("unknown setting graph_" + name);
      note("unknown setting graph_" + name);
    }
  }

  for (const auto &f : long_fields())
    detail::read_long(f, fam, env, f.ref(r));
  for (const auto &f : real_fields()) {
    for (const Alias &a : f.aliases) {
      if (!detail::alias_applies(a, fam)) continue;
      if (const char *v = env(a.env); detail::present(v)) {
        auto &s = f.ref(r);
        s.value = std::strcmp(v, "auto") == 0 ? -1.0 : std::atof(v);
        s.src = Source::Env; s.origin = a.env;
        break;
      }
    }
  }
  for (const auto &f : text_fields()) {
    for (const Alias &a : f.aliases) {
      if (!detail::alias_applies(a, fam)) continue;
      if (const char *v = env(a.env); detail::present(v)) {
        auto &s = f.ref(r);
        s.value = v; s.src = Source::Env; s.origin = a.env;
        break;
      }
    }
  }
  // CLI values share the canonical setting parser and apply last, above
  // compatibility environment aliases and TOML.
  each_field([&](const auto &f) {
    const auto it = cli.find(f.name);
    if (it == cli.end() || !detail::reads(f, fam)) return;
    try {
      auto &slot = f.ref(r);
      detail::canonical(f, it->second, slot);
      slot.src = Source::Cli;
      slot.origin = cli_option(f.name);
    } catch (const std::invalid_argument &e) {
      const std::string message = cli_option(f.name) + ": " + e.what();
      if (!err) throw std::invalid_argument(message);
      note(message);
    }
  });
  each_field([&](const auto &f) {
    for (const Alias &a : f.aliases) {
      if (!detail::alias_applies(a, fam) || !detail::present(env(a.env))) continue;
      std::string message = std::string(a.env) + " is a legacy override; use graph_" +
                            f.name + " in TOML or " + cli_option(f.name);
      if (cli.contains(f.name))
        message += " (CLI takes precedence)";
      else if (config.contains(f.name))
        message += " (legacy environment takes precedence over TOML)";
      r.warnings.push_back(std::move(message));
    }
  });
  return r;
}

inline bool validate_config(const ConfigValues &values, const std::vector<Family> &families,
                            std::string &error, const CliValues &cli = {}) {
  ConfigValues merged = values;
  for (const auto &[name, value] : cli) merged[name] = value;
  // The list is the model's active adapters (plus Other for shared knobs), not
  // its alias namespace: Ling's shared-graph runs list Glm, native runs do not.
  for (const auto &entry : merged) {
    const std::string &name = entry.first;
    bool known = false, supported = false;
    each_field([&](const auto &f) {
      if (name != f.name) return;
      known = true;
      for (Family fam : families) supported |= applies(f, fam);
    });
    if (!known) error += "unknown setting graph_" + name + "\n";
    else if (!supported) error += "graph_" + name + " is not supported by this model's graph adapter\n";
  }
  if (!error.empty()) return false;
  for (Family family : families)
    resolve_settings(family, [](const char *) -> const char * { return nullptr; }, &error, merged);
  return error.empty();
}

inline long prefill_chunk_value(const Resolved<long> &chunk, long engine_chunk, long family_fallback) {
  if (chunk.src == Source::Env ||
      ((chunk.src == Source::Toml || chunk.src == Source::Cli) && chunk.value > 0))
    return chunk.value;
  if (engine_chunk > 0) return engine_chunk;
  return chunk.value > 0 ? chunk.value : family_fallback;
}

template<class T> inline std::string setting_value(const Field<T> &f, const T &value) {
  if constexpr (std::is_same_v<T, std::string>) return "\"" + value + "\"";
  else {
    if (auto_flag(f.name, f.parse) && value < 0) return "\"auto\"";
    if (boolean(f.parse) || auto_flag(f.name, f.parse)) return value ? "true" : "false";
    if constexpr (std::is_same_v<T, double>) {
      if (detail::gib_auto(f.name) && value < 0) return "\"auto\"";
      char text[64];
      std::snprintf(text, sizeof text, "%g", value);
      return text;
    } else return std::to_string(value);
  }
}

inline std::string settings_reference() {
  std::string out = "Advanced graph settings (root TOML keys, before [[gpus]]).\n"
                    "Precedence: defaults < family < TOML < legacy environment < CLI.\n"
                    "These are not required setup switches. Use the model recipe first.\n"
                    "Families listed below resolve a value for each setting; Ling's shared\n"
                    "GLM graph inherits the glm defaults.\n"
                    "zeromoe_cpu does not consume graph settings; use omp_max_threads there.\n";
  each_field([&](const auto &f) {
    out += "\ngraph_" + std::string(f.name) + (f.diagnostic ? " [diagnostic]\n  " : " [tuning]\n  ");
    out += meaning(f.name);
    out += "\n  Family defaults:";
    for (Family fam : kFamilies) {
      if (!detail::reads(f, fam)) continue;
      auto defaults = resolve_settings(fam, [](const char *) -> const char * { return nullptr; });
      out += " " + std::string(family_name(fam)) + "=" + setting_value(f, f.ref(defaults).value);
    }
    out += "\n  Legacy env:";
    for (const auto &a : f.aliases) out += " " + std::string(a.env);
    if (f.aliases.empty()) out += " (none)";
    out += "\n  CLI: " + cli_option(f.name);
    out += '\n';
  });
  return out;
}

// Base defaults of every tunable, one "name=value" line each, sorted by name.
// The drift hash and the checked-in snapshot test both come from this text.
inline std::string defaults_table() {
  std::vector<std::string> lines;
  char buf[64];
  for (const auto &f : long_fields())
    if (!f.diagnostic) lines.push_back(std::string(f.name) + "=" + std::to_string(f.dflt));
  for (const auto &f : real_fields()) {
    std::snprintf(buf, sizeof buf, "%g", f.dflt);
    lines.push_back(std::string(f.name) + "=" + buf);
  }
  for (const auto &f : text_fields())
    if (!f.diagnostic) lines.push_back(std::string(f.name) + "=" + f.dflt);
  std::sort(lines.begin(), lines.end());
  std::string out;
  for (auto &l : lines) { out += l; out += '\n'; }
  return out;
}

inline uint64_t defaults_hash() {
  uint64_t h = 1469598103934665603ull; // FNV-1a
  for (unsigned char c : defaults_table()) { h ^= c; h *= 1099511628211ull; }
  return h;
}

// Combinations of resolved settings that silently cost performance (each one was a real
// bring-up trap, docs/design/model-family-framework.md s1). Warnings in development;
// graph_preflight_strict=true (or --graph-preflight-strict true) turns them into an abort.
inline std::vector<std::string> settings_findings(const ResolvedSettings &r) {
  std::vector<std::string> out;
  const GraphSettings &t = r.tun;
  if (t.phase_cache_mib.value < 0 || t.phase_cache_mib.value > 1024*1024 ||
      t.phase_cache_reserve_mib.value < 0 || t.phase_cache_reserve_mib.value > 1024*1024)
    out.push_back("phase-cache size and reserve must be between 0 and 1048576 MiB");
  if (t.prefill_op_offload.value != 0 && !t.offload_pin.value && t.gpu_assist_slots.value == 0)
    out.push_back("prefill op-offload may copy experts from an unpinned arena (offload_pin=0): "
                  "copies run at pageable-memory bandwidth");
  if (t.prefill_chunk.value > 0 && t.prefill_chunk.value < t.prefill_min_batch.value)
    out.push_back("prefill_chunk=" + std::to_string(t.prefill_chunk.value) + " is below prefill_min_batch=" +
                  std::to_string(t.prefill_min_batch.value) + ": every chunk would run as one-token steps");
  return out;
}

inline std::string format_settings(const ResolvedSettings &r) {
  std::string out;
  auto line = [&](const char *name, const std::string &val, const auto &x) {
    std::string src = source_name(x.src);
    if (!x.origin.empty()) src += ":" + x.origin;
    if (x.src == Source::Family && !x.reason.empty()) src += " (" + x.reason + ")";
    out += "  graph_" + std::string(name) + " = " + val + " [" + src + "]\n";
  };
  auto settings = r;
  each_field([&](const auto &f) {
    if (!detail::reads(f, r.family)) return;
    const auto &x = f.ref(settings);
    line(f.name, setting_value(f, x.value), x);
  });
  return out;
}

} // namespace zeromoe::graphsettings
