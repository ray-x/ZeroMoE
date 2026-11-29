#include "inkling2_spec.hpp"
#include "inkling2_state_layout.hpp"
#include "inkling2_inputs.hpp"
#include "inkling2_graph_cache.hpp"
#include "model_family.hpp"

#include <cstdio>
#include <limits>

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, reason.c_str()); ++failures; } } while (0)

static void init_config(const GGUFFile &f, ArchitectureConfig &c) {
  c.hidden = f.get_config_int("embedding_length");
  c.n_layers = f.get_config_int("block_count");
  c.head_dim = f.get_config_int("attention.key_length");
  c.v_head = f.get_config_int("attention.value_length");
  c.n_experts = f.get_config_int("expert_count");
  c.topk = f.get_config_int("expert_used_count");
  c.eps = f.get_config_float("attention.layer_norm_rms_epsilon");
}

int main(int argc, char **argv) {
  GGUFFile f;
  f.kv_string["general.architecture"] = "inkling2_loop";
  auto u = [&](const char *name, uint64_t value) { f.kv_uint[std::string("inkling2_loop.") + name] = value; };
  auto fl = [&](const char *name, float value) { f.kv_float[std::string("inkling2_loop.") + name] = value; };
  u("embedding_length", 8); u("block_count", 2);
  u("attention.key_length", 2); u("attention.value_length", 2);
  u("expert_count", 4); u("expert_used_count", 2); u("expert_feed_forward_length", 6);
  u("attention.head_count", 4); u("attention.head_count_kv", 2);
  f.kv_arr_int["inkling2_loop.attention.sliding_window_pattern"] = {1, 0};
  u("loop.start", 1); u("loop.end", 2); u("loop.count", 3); u("loop.gate_rank", 2);
  u("attn_res.block_size", 1); u("shortconv.l_cache", 4);
  u("attention.relative_length", 3); u("attention.relative_extent", 8);
  u("attention.sliding_window", 4); u("attention.log_scale_floor", 4);
  u("vocab_size", 12); u("vocab_size_unpadded", 10);
  fl("attention.layer_norm_rms_epsilon", 1e-6f); fl("attention.qk_clip", 4);
  fl("attention.relative_clip", 4); fl("attention.log_scale_alpha", .1f);
  fl("activation.situ_beta", 4); fl("activation.situ_linear_beta", 25);
  auto tensor = [&](const std::string &name, std::vector<uint64_t> shape) {
    GGUFTensor t; t.name = name; t.type = GGUFType::F32; t.shape = std::move(shape);
    f.tensors.emplace(name, std::move(t));
  };
  tensor("token_embd.weight", {8, 12}); tensor("output.weight", {8, 12});
  tensor("token_embd_norm.weight", {8}); tensor("output_norm.weight", {8});
  tensor("output_res_query.weight", {8});
  for (int l = 0; l < 2; ++l) {
    std::string p = "blk." + std::to_string(l) + ".";
    tensor(p + "attn_q.weight", {8, 8}); tensor(p + "attn_k.weight", {8, 4});
    tensor(p + "attn_v.weight", {8, 4}); tensor(p + "attn_output.weight", {8, 8});
    tensor(p + "attn_gate.weight", {8, 8}); tensor(p + "attn_q_clip.weight", {2, 4});
    tensor(p + "attn_sink_proj.weight", {8, 4}); tensor(p + "attn_rel.weight", {8, 12});
    tensor(p + "attn_rel_bias.weight", {3, l ? 8u : 4u});
    tensor(p + "attn_rel_clip.weight", {3, 4});
    tensor(p + "attn_k_conv.weight", {4, 4}); tensor(p + "attn_v_conv.weight", {4, 4});
    tensor(p + "attn_post_conv.weight", {4, 8}); tensor(p + "ffn_post_conv.weight", {4, 8});
    tensor(p + "ffn_norm.weight", {8}); tensor(p + "ffn_res_query.weight", {8});
    tensor(p + "ffn_gate_inp.weight", {8, 4}); tensor(p + "ffn_gate_up_exps.weight", {8, 12, 4});
    tensor(p + "ffn_down_exps.weight", {6, 8, 4});
    if (!l) tensor(p + "attn_norm.weight", {8});
    else {
      for (const char *s : {"attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"}) tensor(p + s, {8});
      tensor(p + "attn_k_conv_proj.weight", {8, 8}); tensor(p + "attn_v_conv_proj.weight", {8, 8});
      tensor(p + "attn_res_query.weight", {8, 3}); tensor(p + "loop_msg_query.weight", {8, 4});
      for (const char *ctrl : {"q", "k", "v", "ffn"}) {
        std::string q = p + "loop_" + ctrl + "_ctrl_";
        tensor(q + "down.weight", {16, 2}); tensor(q + "gain.weight", {2, 8});
        tensor(q + "forget.weight", {2, 8});
      }
    }
  }
  ArchitectureConfig c; init_config(f, c);
  std::string reason;
  const size_t reserve = inkling2::kGraphWorkspaceReserve;
  CHECK(inkling2::can_retain_prefill(reserve + 1024, 1024));
  CHECK(!inkling2::can_retain_prefill(reserve + 1023, 1024));
  CHECK(!inkling2::can_retain_prefill(std::numeric_limits<size_t>::max(),
                                      std::numeric_limits<size_t>::max()));
  CHECK(detect_model_family(f) == ModelFamily::Inkling2Loop);
  CHECK(configure_inkling2(f, c, reason));
  f.kv_string["general.architecture"] = "inkling2_unknown";
  CHECK(!configure_inkling2(f, c, reason));
  f.kv_string["general.architecture"] = "inkling2_loop";
  f.tensors["blk.0.ffn_norm.weight"].shape = {8, 1};
  CHECK(configure_inkling2(f, c, reason));
  f.tensors["blk.0.ffn_norm.weight"].shape = {8};
  f.kv_arr_int["inkling2_loop.expert_used_count"] = {2, 2};
  CHECK(configure_inkling2(f, c, reason));
  f.kv_arr_int["inkling2_loop.expert_used_count"] = {1, 2};
  CHECK(!configure_inkling2(f, c, reason));
  f.kv_arr_int.erase("inkling2_loop.expert_used_count");
  u("attention.key_length_swa", 3);
  CHECK(!configure_inkling2(f, c, reason));
  u("attention.key_length_swa", 2);
  CHECK(c.vocab == 10 && c.inkling_vocab_padded == 12 && c.inkling_shortconv_cache == 4);
  inkling2::StateLayout layout;
  CHECK(inkling2::state_layout(c, 8, layout));
  CHECK(layout.physical_by_slot == std::vector<int>({0, 1, 1, 1}));
  CHECK(layout.kv_bytes == 512 && layout.conv_channels == 24 && layout.conv_bytes == 1152);
  c.inkling_kv_head_counts[0] = std::numeric_limits<int64_t>::max();
  CHECK(!inkling2::state_layout(c, 8, layout));
  c.inkling_kv_head_counts[0] = std::numeric_limits<int32_t>::max() / 8 + 1;
  CHECK(!inkling2::state_layout(c, 8, layout));
  c.inkling_kv_head_counts[0] = 2;
  CHECK(inkling2_relative_position(12, 12, 4) == 0);
  CHECK(inkling2_relative_position(12, 9, 4) == 3);
  CHECK(inkling2_relative_position(12, 8, 4) == 4);
  CHECK(inkling2_relative_position(12, 13, 4) == 4);
  CHECK(inkling2_relative_position(12, -1, 4) == 4);
  // The sliding-window span is a contiguous key range in position order: the
  // last `cells` keys starting at `key_offset`, with out-of-window keys masked.
  std::vector<int32_t> swa_indices(2), swa_distances(16);
  std::vector<float> swa_mask(16);
  CHECK(inkling2::attention_inputs_swa(5, 2, 16, 4, 1, swa_indices,
                                       swa_distances, swa_mask, 8, 0));
  CHECK(swa_indices == std::vector<int32_t>({5, 6}));
  // query 5: key 0 distance 5 -> extent 4 and masked, key 4 distance 1 visible.
  CHECK(swa_distances[0] == 4 && swa_distances[4] == 1 && swa_distances[5] == 0 &&
        swa_distances[6] == 4);
  CHECK(std::isinf(swa_mask[0]) && swa_mask[4] == 0 && swa_mask[5] == 0 &&
        std::isinf(swa_mask[6]));
  // A window that starts later keeps the same key order: cells hold keys
  // 8..11, so query 11 sees keys 8..11 only.
  std::vector<int32_t> win_indices(1), win_distances(4);
  std::vector<float> win_mask(4);
  CHECK(inkling2::attention_inputs_swa(11, 1, 16, 4, 1, win_indices,
                                       win_distances, win_mask, 4, 8));
  CHECK(win_indices[0] == 11);
  CHECK(win_distances[0] == 3 && win_distances[1] == 2 && win_distances[2] == 1 &&
        win_distances[3] == 0);
  CHECK(win_mask[0] == 0 && win_mask[3] == 0);
  // The window must cover every written key and stay inside the cache.
  CHECK(!inkling2::attention_inputs_swa(11, 1, 16, 4, 1, win_indices,
                                        win_distances, win_mask, 4, 14));
  std::vector<int32_t> narrow_indices(1), narrow_distances(2);
  std::vector<float> narrow_mask(2);
  CHECK(!inkling2::attention_inputs_swa(11, 1, 16, 4, 1, narrow_indices,
                                        narrow_distances, narrow_mask, 2, 0));
  std::vector<int32_t> indices(4), distances(16);
  std::vector<float> mask(16);
  CHECK(inkling2::attention_inputs(2, 2, 8, 2, 4, 2, indices, distances, mask));
  CHECK(indices == std::vector<int32_t>({2, 10, 3, 11}));
  CHECK(distances[0] == 2 && distances[2] == 0 && distances[3] == 4);
  CHECK(std::isinf(mask[0]) && mask[1] == 0 && mask[2] == 0 && std::isinf(mask[3]));
  CHECK(std::isinf(mask[8 + 1]) && mask[8 + 2] == 0 && mask[8 + 3] == 0);
  CHECK(!inkling2::attention_inputs(7, 2, 8, 2, 4, 2, indices, distances, mask));
  std::vector<int32_t> active_distances(8);
  std::vector<float> active_mask(8);
  CHECK(inkling2::attention_inputs(2, 2, 8, 2, 4, 2, indices,
                                   active_distances, active_mask, 4));
  CHECK(indices == std::vector<int32_t>({2, 10, 3, 11}));
  CHECK(active_distances[4] == 3 && active_distances[7] == 0);
  CHECK(!inkling2::attention_inputs(3, 2, 8, 2, 4, 2, indices,
                                    active_distances, active_mask, 4));
  u("attn_res.block_size", 2); CHECK(!configure_inkling2(f, c, reason)); u("attn_res.block_size", 1);
  u("loop.count", 513); CHECK(!configure_inkling2(f, c, reason)); u("loop.count", 3);
  f.tensors["blk.1.loop_q_ctrl_gain.weight"].shape = {8, 2};
  CHECK(!configure_inkling2(f, c, reason));
  f.tensors["blk.1.loop_q_ctrl_gain.weight"].shape = {2, 8};
  f.tensors["blk.1.loop_q_ctrl_gain.weight"].type = static_cast<GGUFType>(12345);
  CHECK(!configure_inkling2(f, c, reason));
  f.tensors["blk.1.loop_q_ctrl_gain.weight"].type = GGUFType::F32;
  f.kv_arr_int["inkling2_loop.attention.sliding_window_pattern"] = {1};
  CHECK(!configure_inkling2(f, c, reason));
  f.kv_arr_int["inkling2_loop.attention.sliding_window_pattern"] = {1, 0};
  fl("attention.qk_clip", std::numeric_limits<float>::quiet_NaN());
  CHECK(!configure_inkling2(f, c, reason));
  // The non-looping architecture uses scalar metadata and a physical slot per layer.
  GGUFFile linear;
  linear.kv_string["general.architecture"] = "inkling2";
  for (const auto &[key, value] : f.kv_uint)
    linear.kv_uint["inkling2." + key.substr(sizeof("inkling2_loop.") - 1)] = value;
  for (const auto &[key, value] : f.kv_float)
    linear.kv_float["inkling2." + key.substr(sizeof("inkling2_loop.") - 1)] = value;
  linear.kv_float["inkling2.attention.qk_clip"] = 4.0f;
  linear.kv_arr_int["inkling2.attention.sliding_window_pattern"] = {1, 0};
  for (const auto &[name, weight] : f.tensors)
    if (name.find(".loop_") == std::string::npos) linear.tensors.emplace(name, weight);
  ArchitectureConfig non_looped;
  init_config(linear, non_looped);
  CHECK(detect_model_family(linear) == ModelFamily::Inkling2Loop);
  CHECK(inkling2_uses_mapped_experts(linear) && !inkling2_uses_mapped_experts(f));
  CHECK(configure_inkling2(linear, non_looped, reason));
  CHECK(inkling2::state_layout(non_looped, 8, layout));
  CHECK(layout.physical_by_slot == std::vector<int>({0, 1}));
  CHECK(layout.kv_bytes == 256 && layout.conv_bytes == 576);
  if (argc > 1) {
    GGUFFile actual;
    CHECK(actual.load_header(argv[1]));
    ArchitectureConfig a; init_config(actual, a);
    CHECK(configure_inkling2(actual, a, reason));
    CHECK(inkling2::state_layout(a, 2048, layout));
    CHECK(layout.physical_by_slot.size() == size_t(a.n_layers + (a.inkling_loop_count - 1) *
                                                               (a.inkling_loop_end - a.inkling_loop_start)));
    std::printf("actual GGUF: layers=%d experts=%d topk=%d loop=[%d,%d) passes=%d vocab=%d/%d\n",
                a.n_layers, a.n_experts, a.topk, a.inkling_loop_start,
                a.inkling_loop_end, a.inkling_loop_count, a.vocab, a.inkling_vocab_padded);
  }
  if (!failures) std::puts("PASS: Inkling topology and metadata");
  return failures ? 1 : 0;
}
