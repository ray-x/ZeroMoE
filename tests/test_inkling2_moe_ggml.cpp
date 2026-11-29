#include "moe_routed_ggml.hpp"
#include "inkling2_graph_ops.hpp"
#include "inkling2_moe.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

int main() {
  ggml_context *ctx = ggml_init({4 << 20, nullptr, true});
  ggml_backend_t backend = ggml_backend_cpu_init();
  if (!ctx || !backend) throw std::runtime_error("ggml initialization failed");
  ggml_backend_cpu_set_n_threads(backend, 1);
  ggml_tensor *probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 1);
  ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
  ggml_tensor *gate = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
  ggml_tensor *up = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
  ggml_tensor *clip_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  ggml_tensor *clip_scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  ggml_tensor *block = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  ggml_tensor *cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  ggml_tensor *query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  ggml_tensor *ctrl_down = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 1);
  ggml_tensor *ctrl_gain = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2);
  ggml_tensor *ctrl_forget = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2);
  ggml_tensor *packed = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 4, 2);
  ggml_tensor *down_experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 2, 2);
  ggml_tensor *expert_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 1, 1);
  ggml_tensor *local_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
  ggml_tensor *source_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 1);
  ggml_tensor *gate_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
  ggml_tensor *down_scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
  ggml_tensor *router = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  ggml_tensor *selection_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
  ggml_tensor *conv_cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  ggml_tensor *conv_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
  ggml_tensor *conv_history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2, 1);
  ggml_tensor *conv_dynamic = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
  ggml_tensor *decode_cur = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 1);
  ggml_tensor *decode_history = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 2, 1);
  ggml_tensor *rel_table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
  ggml_tensor *rel_query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2, 2, 2);
  ggml_tensor *sinks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 2);
  ggml_tensor *distances = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, 2);
  ggml_tensor *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
  ggml_tensor *final_norm = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
  ggml_tensor *head = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2, 3);
  auto *graph = ggml_new_graph(ctx);
  moe_routed::RouterSpec spec;
  spec.n_experts = 3; spec.topk = 2; spec.n_tokens = 1;
  spec.weights_norm = true; spec.weights_norm_epsilon = 1e-20f;
  spec.weights_scale = 8.0f;
  auto *weights = moe_routed::route_weights(ctx, spec, probs, ids);
  auto *activation = moe_routed::situ(ctx, gate, up, 4.0f, 25.0f);
  auto *clipped = inkling2::clip(ctx, clip_input, clip_scale, 2.0f);
  auto *mixed = inkling2::mix(ctx, {block}, cur, query, 2, 1);
  auto *controlled = inkling2::control(ctx, cur, block, ctrl_down, ctrl_gain, ctrl_forget);
  moe_routed::ExpertWeights experts;
  experts.gate_up = packed;
  experts.down = down_experts;
  auto expert = moe_routed::expert_ffn_situ(ctx, experts, expert_input, local_ids,
                                             source_ids, gate_scale, down_scale, 4, 25);
  auto routed = inkling2::moe(ctx, graph, ggml_reshape_2d(ctx, expert_input, 2, 1),
                               router, selection_bias, experts, gate_scale, down_scale,
                               2, 2, 1, 8, 4, 25);
  auto conv = inkling2::convolve(ctx, conv_cur, conv_weight, conv_dynamic, conv_history, 0, 2, 1);
  ggml_tensor *conv_last = ggml_cont(ctx, conv.last);
  auto decode = inkling2::convolve(ctx, decode_cur, conv_weight, nullptr, decode_history, 0, 1, 1);
  ggml_tensor *decode_last = ggml_cont(ctx, decode.last);
  ggml_tensor *bias = inkling2::relative_bias(ctx, rel_table, rel_query, sinks, distances, 2, 2, 1);
  ggml_tensor *tau = inkling2::position_scale(ctx, pos, 3, 8192, .1f);
  ggml_tensor *embedded = inkling2::token_input(ctx, block, final_norm, 1e-6f);
  ggml_tensor *logits = inkling2::output_logits(ctx, cur, {block}, query, final_norm, head,
                                                 2, 1, 2, 1e-6f, 3);
  std::vector<int> loop_slots;
  std::vector<int> loop_phys;
  std::vector<bool> loop_messages;
  ggml_tensor *prelude_out = nullptr;
  auto stack = inkling2::build_loop_stack(
      ctx, cur, 4, 1, 3, 3, 2, 1,
      [&](int slot, int physical, ggml_tensor *input, std::vector<ggml_tensor *> &blocks,
          ggml_tensor *messages) {
        loop_slots.push_back(slot); loop_phys.push_back(physical); loop_messages.push_back(messages != nullptr);
        if (physical == 1 && messages && input != prelude_out)
          throw std::runtime_error("loop pass did not restart from prelude");
        blocks.push_back(input);
        if (messages) input = ggml_add(ctx, input, ggml_reshape_2d(ctx, messages, 2, 1));
        ggml_tensor *out = ggml_scale(ctx, input, 1.1f);
        if (physical == 0) prelude_out = out;
        return out;
      }, [&](int) { return query; });
  ggml_build_forward_expand(graph, weights);
  ggml_build_forward_expand(graph, activation);
  ggml_build_forward_expand(graph, clipped);
  ggml_build_forward_expand(graph, mixed);
  ggml_build_forward_expand(graph, controlled);
  ggml_build_forward_expand(graph, expert.down);
  ggml_build_forward_expand(graph, routed.output);
  ggml_build_forward_expand(graph, conv.output);
  ggml_build_forward_expand(graph, conv_last);
  ggml_build_forward_expand(graph, bias);
  ggml_build_forward_expand(graph, stack.output);
  ggml_build_forward_expand(graph, tau);
  ggml_build_forward_expand(graph, embedded);
  ggml_build_forward_expand(graph, logits);
  ggml_cgraph *decode_graph = ggml_new_graph(ctx);
  ggml_build_forward_expand(decode_graph, decode.output);
  ggml_build_forward_expand(decode_graph, decode_last);
  ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (!buffer) throw std::runtime_error("ggml allocation failed");
  const float p[] = {1e-21f, 2e-21f, 3e-21f};
  const int selected[] = {2, 0};
  const float g[] = {-5.0f, -0.5f, 0.5f, 5.0f};
  const float x[] = {50.0f, -5.0f, 5.0f, -50.0f};
  const float ci[] = {3, 4, 0.5f, 0};
  const float cs[] = {1, 1, 2, 1};
  const float b[] = {1, 0}, c[] = {0, 1}, q[] = {2, -1};
  const float down[] = {0, 0.25f, 0.75f, 0};
  const float gain[] = {0.5f, -0.5f}, forget[] = {-0.25f, 0.25f};
  const float packed_values[] = {1, 0, 0, 1, 1, 0, 0, 1,
                                 1, 0, 0, 1, 1, 0, 0, 1};
  const float down_values[] = {1, 0, 0, 1, 1, 0, 0, 1};
  const float expert_in[] = {1, 2}, gate_scales[] = {2, 3}, down_scales[] = {4, 5};
  const float router_values[] = {1, 0, 0, 1}, router_bias[] = {1, -1};
  const int local[] = {1, 0}, source[] = {0, 1};
  const float cx[] = {7, 10, 8, 11}, cw[] = {1, 2, 3, 4, 1, 2, 3, 4};
  const float ch[] = {1, 2, 3, 4, 5, 6}, cd[] = {.1f, .2f, .3f, .4f, .1f, .2f, .3f, .4f};
  const float table[] = {1, 2, 3, 4, 5, 6};
  const float relative[] = {1, 0, 0, 1, 2, 1, 1, 2};
  const float sink_values[] = {0.5f, 1, 1.5f, 2};
  const int dist[] = {0, 1, 3, 2, 0, 1};
  const int pos_values[] = {0, 8191, 16383};
  const float final_norm_values[] = {1, 2}, head_values[] = {1, 0, 0, 1, 1, 1};
  ggml_backend_tensor_set(probs, p, 0, sizeof(p));
  ggml_backend_tensor_set(ids, selected, 0, sizeof(selected));
  ggml_backend_tensor_set(gate, g, 0, sizeof(g));
  ggml_backend_tensor_set(up, x, 0, sizeof(x));
  ggml_backend_tensor_set(clip_input, ci, 0, sizeof(ci));
  ggml_backend_tensor_set(clip_scale, cs, 0, sizeof(cs));
  ggml_backend_tensor_set(block, b, 0, sizeof(b));
  ggml_backend_tensor_set(cur, c, 0, sizeof(c));
  ggml_backend_tensor_set(query, q, 0, sizeof(q));
  ggml_backend_tensor_set(ctrl_down, down, 0, sizeof(down));
  ggml_backend_tensor_set(ctrl_gain, gain, 0, sizeof(gain));
  ggml_backend_tensor_set(ctrl_forget, forget, 0, sizeof(forget));
  ggml_backend_tensor_set(packed, packed_values, 0, sizeof(packed_values));
  ggml_backend_tensor_set(down_experts, down_values, 0, sizeof(down_values));
  ggml_backend_tensor_set(expert_input, expert_in, 0, sizeof(expert_in));
  ggml_backend_tensor_set(local_ids, local, 0, sizeof(local));
  ggml_backend_tensor_set(source_ids, source, 0, sizeof(source));
  ggml_backend_tensor_set(gate_scale, gate_scales, 0, sizeof(gate_scales));
  ggml_backend_tensor_set(down_scale, down_scales, 0, sizeof(down_scales));
  ggml_backend_tensor_set(router, router_values, 0, sizeof(router_values));
  ggml_backend_tensor_set(selection_bias, router_bias, 0, sizeof(router_bias));
  ggml_backend_tensor_set(conv_cur, cx, 0, sizeof(cx));
  ggml_backend_tensor_set(conv_weight, cw, 0, sizeof(cw));
  ggml_backend_tensor_set(conv_history, ch, 0, sizeof(ch));
  ggml_backend_tensor_set(conv_dynamic, cd, 0, sizeof(cd));
  ggml_backend_tensor_set(rel_table, table, 0, sizeof(table));
  ggml_backend_tensor_set(rel_query, relative, 0, sizeof(relative));
  ggml_backend_tensor_set(sinks, sink_values, 0, sizeof(sink_values));
  ggml_backend_tensor_set(distances, dist, 0, sizeof(dist));
  ggml_backend_tensor_set(pos, pos_values, 0, sizeof(pos_values));
  ggml_backend_tensor_set(final_norm, final_norm_values, 0, sizeof(final_norm_values));
  ggml_backend_tensor_set(head, head_values, 0, sizeof(head_values));
  if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("ggml graph compute failed");
  float w[2], act[4], clip_out[4], mix_out[2], control_out[2], expert_out[4];
  int32_t routed_ids[2];
  float routed_weights[2], routed_out[2];
  float conv_out[4], state_out[6];
  float rel_out[12];
  float stack_out[2];
  float tau_out[3], emb_out[2], logit_out[2];
  ggml_backend_tensor_get(weights, w, 0, sizeof(w));
  ggml_backend_tensor_get(activation, act, 0, sizeof(act));
  ggml_backend_tensor_get(clipped, clip_out, 0, sizeof(clip_out));
  ggml_backend_tensor_get(mixed, mix_out, 0, sizeof(mix_out));
  ggml_backend_tensor_get(controlled, control_out, 0, sizeof(control_out));
  ggml_backend_tensor_get(expert.down, expert_out, 0, sizeof(expert_out));
  ggml_backend_tensor_get(routed.ids, routed_ids, 0, sizeof(routed_ids));
  ggml_backend_tensor_get(routed.weights, routed_weights, 0, sizeof(routed_weights));
  ggml_backend_tensor_get(routed.output, routed_out, 0, sizeof(routed_out));
  ggml_backend_tensor_get(conv.output, conv_out, 0, sizeof(conv_out));
  ggml_backend_tensor_get(conv_last, state_out, 0, sizeof(state_out));
  ggml_backend_tensor_get(bias, rel_out, 0, sizeof(rel_out));
  ggml_backend_tensor_get(stack.output, stack_out, 0, sizeof(stack_out));
  ggml_backend_tensor_get(tau, tau_out, 0, sizeof(tau_out));
  ggml_backend_tensor_get(embedded, emb_out, 0, sizeof(emb_out));
  ggml_backend_tensor_get(logits, logit_out, 0, sizeof(logit_out));
  if (std::abs(w[0] - 8.0f * 3.0f / 14.0f) > 1e-6f ||
      std::abs(w[1] - 8.0f / 14.0f) > 1e-6f)
    throw std::runtime_error("Inkling router normalization mismatch");
  for (int i = 0; i < 4; ++i) {
    float expected = 4.0f * std::tanh(g[i] / 4.0f) *
                     (1.0f / (1.0f + std::exp(-g[i]))) *
                     (25.0f * std::tanh(x[i] / 25.0f));
    if (std::abs(act[i] - expected) > 1e-5f)
      throw std::runtime_error("Inkling SiTU activation mismatch");
  }
  const float clip_expected[] = {6.0f / 5.000001f, 8.0f / 5.000001f, 1.0f, 0.0f};
  for (int i = 0; i < 4; ++i)
    if (std::abs(clip_out[i] - clip_expected[i]) > 1e-5f)
      throw std::runtime_error("Inkling L2 clipping mismatch");
  const float norm = 1.0f / std::sqrt(0.5f + 1e-6f);
  const float score0 = 2.0f * norm / std::sqrt(2.0f);
  const float score1 = -norm / std::sqrt(2.0f);
  const float probability = 1.0f / (1.0f + std::exp(score1 - score0));
  if (std::abs(mix_out[0] - norm * probability) > 1e-5f ||
      std::abs(mix_out[1] - norm * (1.0f - probability)) > 1e-5f)
    throw std::runtime_error("Inkling depth mixing mismatch");
  if (std::abs(tau_out[0] - 1) > 1e-6f || std::abs(tau_out[1] - 1) > 1e-6f ||
      std::abs(tau_out[2] - (1 + .1f * std::log(2.0f))) > 1e-6f ||
      std::abs(emb_out[0] - norm) > 1e-5f || emb_out[1] != 0)
    throw std::runtime_error("Inkling embedding or position scaling mismatch");
  const float mix0 = norm * probability, mix1 = norm * (1.0f - probability);
  const float final_rms = 1.0f / std::sqrt((mix0 * mix0 + mix1 * mix1) / 2 + 1e-6f);
  if (std::abs(logit_out[0] - 3 * std::tanh(mix0 * final_rms / 3)) > 1e-5f ||
      std::abs(logit_out[1] - 3 * std::tanh(2 * mix1 * final_rms / 3)) > 1e-5f)
    throw std::runtime_error("Inkling output norm, softcap, or vocabulary mismatch");
  if (std::abs(control_out[0] - std::tanh(0.5f * norm)) > 1e-5f ||
      std::abs(control_out[1] - (1.0f - std::tanh(0.25f * norm))) > 1e-5f)
    throw std::runtime_error("Inkling loop control mismatch");
  for (int k = 0; k < 2; ++k)
    for (int j = 0; j < 2; ++j) {
      float z = expert_in[j] * gate_scales[k];
      float expected = down_scales[k] * 4.0f * std::tanh(z / 4.0f) *
                       (1.0f / (1.0f + std::exp(-z))) *
                       (25.0f * std::tanh(z / 25.0f));
      if (std::abs(expert_out[k * 2 + j] - expected) > 1e-4f)
        throw std::runtime_error("Inkling expert projection or scale mismatch");
    }
  const float prob0 = 1.0f / (1.0f + std::exp(-1.0f));
  const float prob1 = 1.0f / (1.0f + std::exp(-2.0f));
  if (routed_ids[0] != 0 || routed_ids[1] != 1 ||
      std::abs(routed_weights[0] - 8 * prob0 / (prob0 + prob1)) > 1e-5f ||
      std::abs(routed_weights[1] - 8 * prob1 / (prob0 + prob1)) > 1e-5f)
    throw std::runtime_error("Inkling selection bias or router weights mismatch");
  for (int j = 0; j < 2; ++j)
    if (std::abs(routed_out[j] -
                 (expert_out[j] * routed_weights[0] + expert_out[2 + j] * routed_weights[1])) > 1e-4f)
      throw std::runtime_error("Inkling routed expert combination mismatch");
  const float series[2][5] = {{1, 2, 3, 7, 8}, {4, 5, 6, 10, 11}};
  for (int t = 0; t < 2; ++t)
    for (int channel = 0; channel < 2; ++channel) {
      float value = cx[t * 2 + channel];
      for (int lag = 0; lag < 4; ++lag) {
        value += series[channel][t + lag] * cw[lag];
        value += series[channel][t + 3 - lag] * cd[lag];
      }
      if (std::abs(conv_out[t * 2 + channel] - value / 3.0f) > 1e-5f)
        throw std::runtime_error("Inkling dynamic convolution mismatch");
    }
  const float expected_state[] = {3, 7, 8, 6, 10, 11};
  for (int i = 0; i < 6; ++i)
    if (state_out[i] != expected_state[i])
      throw std::runtime_error("Inkling convolution state handoff mismatch");
  const float next_token[] = {9, 12};
  ggml_backend_tensor_set(decode_history, state_out, 0, sizeof(state_out));
  ggml_backend_tensor_set(decode_cur, next_token, 0, sizeof(next_token));
  if (ggml_backend_graph_compute(backend, decode_graph) != GGML_STATUS_SUCCESS)
    throw std::runtime_error("Inkling decode convolution failed");
  float decode_out[2], decode_state[6];
  ggml_backend_tensor_get(decode.output, decode_out, 0, sizeof(decode_out));
  ggml_backend_tensor_get(decode_last, decode_state, 0, sizeof(decode_state));
  const float decode_expected[] = {(9 + 3 + 14 + 24 + 36) / std::sqrt(5.0f),
                                   (12 + 6 + 20 + 33 + 48) / std::sqrt(5.0f)};
  const float state_expected[] = {7, 8, 9, 10, 11, 12};
  for (int i = 0; i < 2; ++i)
    if (std::abs(decode_out[i] - decode_expected[i]) > 1e-5f)
      throw std::runtime_error("Inkling prefill-to-decode convolution mismatch");
  for (int i = 0; i < 6; ++i)
    if (decode_state[i] != state_expected[i])
      throw std::runtime_error("Inkling decode state mismatch");
  for (int h = 0; h < 2; ++h)
    for (int t = 0; t < 2; ++t)
      for (int k = 0; k < 3; ++k) {
        int pos = dist[t * 3 + k];
        const float *r = relative + (t * 2 + h) * 2;
        float expected = -sink_values[t * 2 + h];
        if (pos < 3) expected += table[pos * 2] * r[0] + table[pos * 2 + 1] * r[1];
        if (std::abs(rel_out[h * 6 + t * 3 + k] - expected) > 1e-5f)
          throw std::runtime_error("Inkling relative attention bias mismatch");
      }
  if (loop_slots != std::vector<int>{0, 1, 2, 4, 5, 6, 7, 3} ||
      loop_phys != std::vector<int>{0, 1, 2, 1, 2, 1, 2, 3} ||
      loop_messages != std::vector<bool>{false, false, false, true, true, true, true, false} ||
      stack.blocks.size() != 4 || !std::isfinite(stack_out[0]) || !std::isfinite(stack_out[1]))
    throw std::runtime_error("Inkling loop stack schedule mismatch");
  ggml_backend_buffer_free(buffer);
  ggml_backend_free(backend);
  ggml_free(ctx);
  std::puts("PASS: Inkling router, experts, depth mix, control and convolution");
}
