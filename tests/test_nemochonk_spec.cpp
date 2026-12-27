#include "nemochonk_spec.hpp"
#include "model_family.hpp"

#include <cstdio>

static int failures = 0;
#define CHECK(x)                                                                     \
  do {                                                                               \
    if (!(x)) {                                                                      \
      std::fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, reason.c_str()); \
      ++failures;                                                                    \
    }                                                                                \
  } while (0)

int main() {
  // Four layers: recurrent + dense, recurrent without a feed-forward, attention + MoE, recurrent +
  // MoE.
  constexpr uint64_t d = 8, h = 2, lat = 4, w = 12, e = 6, dense = 20;
  GGUFFile f;
  const std::string a = "nemochonk.";
  f.kv_string["general.architecture"] = "nemochonk";
  f.kv_string[a + "router_bias_space"] = "logit";
  for (const auto &[key, value] :
       std::vector<std::pair<const char *, uint64_t>>{{"attention.value_length", 4},
                                                      {"ssm.group_count", h},
                                                      {"ssm.time_step_rank", h},
                                                      {"ssm.conv_kernel", 4},
                                                      {"ssm.state_size", 128},
                                                      {"ssm.inner_size", 64 * h},
                                                      {"moe_latent_size", lat},
                                                      {"attention.indexer.head_count", 4},
                                                      {"attention.indexer.key_length", 128},
                                                      {"attention.indexer.top_k", 16},
                                                      {"hyper_connection.count", 3},
                                                      {"expert_gating_func", 2},
                                                      {"expert_shared_count", 1}})
    f.kv_uint[a + key] = value;
  f.kv_float[a + "attention.layer_norm_epsilon"] = 1e-6f;
  f.kv_float[a + "ssm.decay_min"] = -20.0f;
  f.kv_arr_int[a + "attention.head_count_kv"] = {0, 0, 1, 0};
  f.kv_arr_int[a + "feed_forward_length"] = {int64_t(dense), 0, 0, 0};
  f.kv_arr_int[a + "expert_feed_forward_length"] = {0, 0, int64_t(w), int64_t(w)};
  auto tensor = [&](const std::string &name, std::vector<uint64_t> shape) {
    GGUFTensor t;
    t.name = name;
    t.type = GGUFType::F32;
    t.shape = std::move(shape);
    f.tensors[name] = t;
  };
  tensor("token_embd.weight", {d, 12});
  tensor("output.weight", {d, 12});
  tensor("output_norm.weight", {d});
  tensor("hc_head_read.weight", {3});
  auto hyper = [&](const std::string &p, const char *kind) {
    tensor(p + "hc_" + kind + "_read.weight", {3});
    tensor(p + "hc_" + kind + "_write.weight", {3});
    tensor(p + "hc_" + kind + "_mix.weight", {3, 3});
  };
  for (int l = 0; l < 4; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensor(p + "attn_norm.weight", {d});
    hyper(p, "attn");
    if (l == 2) {
      tensor(p + "attn_q.weight", {d, 8});
      tensor(p + "attn_k.weight", {d, 4});
      tensor(p + "attn_v.weight", {d, 4});
      tensor(p + "attn_output.weight", {8, d});
      tensor(p + "indexer.q_norm.weight", {d});
      tensor(p + "indexer.q_norm.bias", {d});
      tensor(p + "indexer.k_norm.weight", {128});
      tensor(p + "indexer.k_norm.bias", {128});
      tensor(p + "indexer.attn_q_b.weight", {d, 512});
      tensor(p + "indexer.attn_k.weight", {d, 128});
      tensor(p + "indexer.proj.weight", {d, 4});
    } else {
      tensor(p + "attn_q.weight", {d, 128 * h});
      tensor(p + "attn_k.weight", {d, 384 * h});
      tensor(p + "attn_v.weight", {d, 192 * h});
      tensor(p + "attn_output.weight", {64 * h, d});
      tensor(p + "attn_gate.weight", {d, 64 * h});
      tensor(p + "ssm_conv1d.weight", {4, 704 * h});
      tensor(p + "ssm_alpha.weight", {d, h});
      tensor(p + "ssm_beta.weight", {d, 3 * h});
      tensor(p + "ssm_a.weight", {h});
      tensor(p + "ssm_dt.bias", {h});
      tensor(p + "ssm_norm.weight", {64 * h});
    }
    if (l == 1) continue;
    tensor(p + "ffn_norm.weight", {d});
    hyper(p, "ffn");
    if (l == 0) {
      tensor(p + "ffn_up.weight", {d, dense});
      tensor(p + "ffn_down.weight", {dense, d});
      continue;
    }
    tensor(p + "hc_moe_read.weight", {3});
    tensor(p + "ffn_pre_exp_norm.weight", {d});
    tensor(p + "ffn_gate_inp.weight", {d, e});
    tensor(p + "exp_probs_b.bias", {e});
    tensor(p + "ffn_latent_down.weight", {d, lat});
    tensor(p + "ffn_latent_up.weight", {lat, d});
    tensor(p + "ffn_routed_norm.weight", {lat});
    tensor(p + "ffn_up_exps.weight", {lat, w, e});
    tensor(p + "ffn_down_exps.weight", {w, lat, e});
    tensor(p + "ffn_up_shexp.weight", {d, w});
    tensor(p + "ffn_down_shexp.weight", {w, d});
  }
  ArchitectureConfig c;
  c.hidden = d;
  c.n_layers = 4;
  c.n_heads = 2;
  c.head_dim = 4;
  c.n_experts = e;
  c.topk = 2;
  c.eps = 1e-5f;

  std::string reason;
  NemoChonkSpec s;
  CHECK(detect_model_family(f) == ModelFamily::NemoChonk);
  CHECK(configure_nemochonk(f, c, s, reason));
  CHECK(c.first_dense == 2 && c.moe_inter == int(w) && c.dense_inter == int(dense) &&
        c.vocab == 12 && c.n_head_kv == 1);
  CHECK(s.conv_channels() == int(704 * h) && s.moe_layers() == 2 && s.moe(3) && !s.moe(1) &&
        !s.moe(4));
  CHECK(s.recurrent[0] && s.recurrent[1] && !s.recurrent[2] && s.recurrent[3]);
  CHECK(s.ffn[0] == NemoChonkFfn::Dense && s.ffn[1] == NemoChonkFfn::None);
  {
    GGUFFile padded = f;  // some quantized files store trailing dimensions of 1
    for (auto &[name, t] : padded.tensors) t.shape.resize(4, 1);
    ArchitectureConfig config = c;
    NemoChonkSpec spec;
    CHECK(configure_nemochonk(padded, config, spec, reason) && config.vocab == 12);
  }
  auto rejects = [&](auto &&mutate) {
    GGUFFile bad = f;
    ArchitectureConfig config = c;
    NemoChonkSpec spec;
    mutate(bad, config);
    return !configure_nemochonk(bad, config, spec, reason) && !reason.empty();
  };
  CHECK(rejects(
      [](GGUFFile &g, ArchitectureConfig &) { g.kv_string["general.architecture"] = "mistral4"; }));
  CHECK(rejects(
      [&](GGUFFile &g, ArchitectureConfig &) { g.kv_string[a + "router_bias_space"] = "score"; }));
  CHECK(rejects(
      [&](GGUFFile &g, ArchitectureConfig &) { g.kv_uint[a + "hyper_connection.count"] = 4; }));
  CHECK(
      rejects([&](GGUFFile &g, ArchitectureConfig &) { g.kv_uint[a + "expert_gating_func"] = 1; }));
  CHECK(rejects([&](GGUFFile &g, ArchitectureConfig &) {
    g.kv_arr_int[a + "attention.head_count_kv"][2] = 2;
  }));
  CHECK(rejects([&](GGUFFile &g, ArchitectureConfig &) {
    g.kv_arr_int[a + "attention.head_count_kv"].pop_back();
  }));
  CHECK(rejects(
      [](GGUFFile &g, ArchitectureConfig &) { g.tensors.erase("blk.2.indexer.k_norm.bias"); }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) {
    g.tensors["blk.3.ffn_up_exps.weight"].shape = {12, 4, 6};
  }));
  CHECK(rejects([&](GGUFFile &g, ArchitectureConfig &) {
    g.kv_uint[a + "attention.indexer.head_count"] = 6;
  }));
  // A gate matrix would make the experts gated, which this graph does not compute.
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) {
    g.tensors["blk.3.ffn_gate_exps.weight"] = g.tensors["blk.3.ffn_up_exps.weight"];
  }));
  CHECK(rejects([](GGUFFile &, ArchitectureConfig &x) { x.topk = 7; }));
  CHECK(nemochonk_active_kv(1, 4096) == 256 && nemochonk_active_kv(257, 4096) == 512 &&
        nemochonk_active_kv(4000, 3840) == 3840);
  if (!failures) std::puts("PASS: NemoChonk topology validation");
  return failures ? 1 : 0;
}
