#include "minicpm5_spec.hpp"
#include "model_family.hpp"

#include <cstdio>

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #x, reason.c_str()); ++failures; } } while (0)

int main() {
  GGUFFile f;
  f.kv_string["general.architecture"] = "minicpm5_moe";
  f.kv_uint["minicpm5_moe.rope.dimension_count"] = 4;
  f.kv_uint["minicpm5_moe.expert_shared_count"] = 1;
  f.kv_float["minicpm5_moe.rope.freq_base"] = 5e6f;
  f.kv_float["minicpm5_moe.expert_weights_scale"] = 3.66f;
  auto tensor = [&](const std::string &name, std::vector<uint64_t> shape) {
    GGUFTensor t; t.name = name; t.type = GGUFType::F32; t.shape = std::move(shape);
    f.tensors[name] = t;
  };
  tensor("token_embd.weight", {8, 12}); tensor("output.weight", {8, 12}); tensor("output_norm.weight", {8});
  for (int l = 0; l < 2; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    tensor(p + "attn_norm.weight", {8}); tensor(p + "ffn_norm.weight", {8});
    tensor(p + "attn_q.weight", {8, 16}); tensor(p + "attn_gate.weight", {8, 16});
    tensor(p + "attn_k.weight", {8, 8}); tensor(p + "attn_v.weight", {8, 8});
    tensor(p + "attn_output.weight", {16, 8});
  }
  tensor("blk.0.ffn_gate.weight", {8, 20}); tensor("blk.0.ffn_up.weight", {8, 20}); tensor("blk.0.ffn_down.weight", {20, 8});
  tensor("blk.1.ffn_gate_inp.weight", {8, 6}); tensor("blk.1.exp_probs_b.bias", {6});
  tensor("blk.1.ffn_gate_exps.weight", {8, 10, 6}); tensor("blk.1.ffn_up_exps.weight", {8, 10, 6});
  tensor("blk.1.ffn_down_exps.weight", {10, 8, 6});
  tensor("blk.1.ffn_gate_shexp.weight", {8, 10}); tensor("blk.1.ffn_up_shexp.weight", {8, 10});
  tensor("blk.1.ffn_down_shexp.weight", {10, 8});
  ArchitectureConfig c;
  c.hidden = 8; c.n_layers = 2; c.n_heads = 4; c.n_head_kv = 2; c.head_dim = c.v_head = 4;
  c.n_experts = 6; c.topk = 2; c.moe_inter = 10; c.dense_inter = 20; c.first_dense = 1; c.eps = 1e-6f;

  std::string reason;
  CHECK(detect_model_family(f) == ModelFamily::MiniCPM5);
  CHECK(configure_minicpm5(f, c, reason));
  CHECK(c.vocab == 12);
  auto rejects = [&](auto &&mutate) {
    GGUFFile bad = f;
    ArchitectureConfig config = c;
    mutate(bad, config);
    return !configure_minicpm5(bad, config, reason) && !reason.empty();
  };
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.kv_string["general.architecture"] = "minicpm"; }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.tensors.erase("blk.1.attn_gate.weight"); }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.tensors["blk.1.ffn_down_exps.weight"].shape = {8, 10, 6}; }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.tensors.erase("output.weight"); }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.tensors["blk.1.attn_q.bias"] = g.tensors["output_norm.weight"]; }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.kv_uint["minicpm5_moe.expert_gating_func"] = 1; }));
  CHECK(rejects([](GGUFFile &g, ArchitectureConfig &) { g.kv_string["minicpm5_moe.rope.scaling.type"] = "yarn"; }));
  CHECK(rejects([](GGUFFile &, ArchitectureConfig &a) { a.v_head = 2; }));
  CHECK(rejects([](GGUFFile &, ArchitectureConfig &a) { a.topk = 7; }));
  CHECK(minicpm5_active_kv(1, 4096) == 256 && minicpm5_active_kv(256, 4096) == 256);
  CHECK(minicpm5_active_kv(257, 4096) == 512 && minicpm5_active_kv(4000, 3840) == 3840);
  if (!failures) std::puts("PASS: MiniCPM5 topology validation");
  return failures ? 1 : 0;
}
