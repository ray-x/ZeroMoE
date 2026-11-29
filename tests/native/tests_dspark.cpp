// DSpark (DFlash) draft GGUF: metadata parse + topology validation on the real file.
// Run: ZEROMOE_TEST_ONLY_DSPARK_CONFIG=1 ZEROMOE_TEST_DSPARK_GGUF=<path> zeromoe_tests
#include "native_tests.hpp"
#include "dspark_config.hpp"
#include "drafter.hpp"
#include "taps.hpp"

#include <cstdlib>
#include <iostream>

bool test_dspark_config() {
  std::cout << "[Test] DSpark (DFlash) draft GGUF config and tensor topology...\n";
  const char *env = std::getenv("ZEROMOE_TEST_DSPARK_GGUF");
  const std::string path = env ? env
      : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") +
        "/vllm-workspace/DeepSeek-V41-Flash/dspark-DeepSeek-V4.1-Flash-1017-BF16.gguf";
  GGUFFile f;
  if (access(path.c_str(), R_OK) != 0) {
    std::cout << "  -> SKIPPED (no draft GGUF at " << path << ")\n";
    return true;
  }
  if (!f.load_header(path)) {
    std::cout << "  -> FAILED: could not read GGUF header\n";
    return false;
  }
  zeromoe::dspark::Config c;
  std::string err;
  if (!zeromoe::dspark::parse_config(f, c, err)) {
    std::cout << "  -> FAILED parse_config: " << err << "\n";
    return false;
  }
  if (!zeromoe::dspark::validate_tensors(f, c, err)) {
    std::cout << "  -> FAILED validate_tensors: " << err << "\n";
    return false;
  }
  std::cout << "  -> layers=" << c.n_layer << " n_embd=" << c.n_embd << " experts=" << c.n_expert
            << "/top" << c.n_expert_used << " block_size=" << c.block_size << " swa=" << c.swa
            << " hc=" << c.hc_count << " target_layers=";
  for (int l : c.target_layers) std::cout << l << ",";
  std::cout << " markov_rank=" << c.markov_rank << " vocab=" << c.n_vocab << "\n";
  // Both known drafts: 3 stages, width 5120, 128 experts, block 5, taps 37-39, Markov rank 256.
  bool ok = c.n_layer == 3 && c.n_embd == 5120 && c.block_size == 5 && c.n_expert == 128 &&
            c.target_layers.size() == 3 && c.markov_rank == 256 && c.n_vocab == 129280 &&
            c.has_confidence_head && c.sample_from_anchor;
  std::cout << "  -> yarn=" << c.rope_yarn << " factor=" << c.rope_yarn_factor
            << " orig_ctx=" << c.rope_orig_ctx << " dsv41_semantics=" << c.dsv41_semantics << "\n";
  std::cout << "  -> " << (ok ? "PASSED" : "FAILED (unexpected draft values)") << "\n";
  return ok;
}

namespace {
// A drafter that proposes anchor + 1, anchor + 2, ... and counts what it was fed: exercises the interface through the base class.
class FakeDrafter final : public zeromoe::spec::Drafter {
 public:
  int block_size() const override { return 3; }
  int window() const override { return 8; }
  int n_embd() const override { return 4; }
  int n_taps() const override { return static_cast<int>(layers_.size()); }
  const std::vector<int> &tap_layers() const override { return layers_; }
  bool inject(const float *taps, int pos, double *ms = nullptr) override {
    if (ms) *ms = 0.0;
    last_pos = pos;
    sum += taps[0];
    ++injected;
    return true;
  }
  void reset() override { injected = 0; }
  bool draft(int anchor_token, int, zeromoe::spec::DraftBlock &out) override {
    out.tokens = {anchor_token + 1, anchor_token + 2, anchor_token + 3};
    out.confidence = {0.9f, 0.5f, 0.1f};
    return true;
  }
  int injected = 0, last_pos = -1;
  float sum = 0.f;

 private:
  std::vector<int> layers_{3, 7};
};
}  // namespace

// The speculative-drafter interface and the one tap mechanism (models/spec/drafter.hpp, taps.hpp).
bool test_spec_taps() {
  std::cout << "[Test] speculative drafter interface and tap types...\n";
  zeromoe::spec::TapRequest request;
  bool ok = !request.active();
  request.layers = {3, 7};
  request.window = 8;
  ok = ok && request.active();
  zeromoe::spec::Taps taps;
  ok = ok && taps.decode.empty() && taps.decode_pos == -1 && taps.prefill_rows == 0 && taps.prefill_pos0 == -1;

  FakeDrafter fake;
  zeromoe::spec::Drafter &drafter = fake;
  ok = ok && drafter.n_taps() == static_cast<int>(request.layers.size()) && drafter.tap_layers() == request.layers;
  const float feat[8] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
  double ms = -1.0;
  ok = ok && drafter.inject(feat, 41, &ms) && ms == 0.0 && fake.last_pos == 41 && fake.injected == 1;
  zeromoe::spec::DraftBlock block;
  ok = ok && drafter.draft(100, 42, block) && block.tokens.size() == static_cast<size_t>(drafter.block_size()) &&
       block.tokens[0] == 101 && block.confidence.size() == block.tokens.size();
  drafter.keep_warm(1000);  // the default is a no-op
  drafter.reset();
  ok = ok && fake.injected == 0;
  std::cout << "  -> " << (ok ? "PASSED" : "FAILED") << "\n";
  return ok;
}

