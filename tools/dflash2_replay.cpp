// dflash2_replay -- smoke/replay tool for the DFlash2 block drafter
// (models/qwen/dflash2_draft.cpp). It exercises the block graph end to end: per
// block it injects one position's taps, asks for a block of proposals and feeds
// the first proposal back as the next anchor.
//
// The taps are synthetic (zeros) unless --taps supplies a raw file of
// n_taps * n_embd floats per position; with zero taps the *tokens* are not
// meaningful, the point is that the graphs run, produce finite logits and keep
// the ring/mask indices consistent.
//
//   dflash2_replay --draft D.gguf --target SHARD.gguf --vocab draft_vocab.bin \
//                   --tokens 1,2,3 [--blocks N] [--device N] [--out steps.tsv]
#include "dflash2_draft.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  std::string draft, target, vocab, out, token_csv = "1,2,3";
  int device = 0, blocks = 8;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "--draft") draft = argv[i + 1];
    else if (k == "--target") target = argv[i + 1];
    else if (k == "--vocab") vocab = argv[i + 1];
    else if (k == "--tokens") token_csv = argv[i + 1];
    else if (k == "--blocks") blocks = std::atoi(argv[i + 1]);
    else if (k == "--device") device = std::atoi(argv[i + 1]);
    else if (k == "--out") out = argv[i + 1];
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  if (draft.empty() || target.empty()) {
    std::fprintf(stderr, "usage: dflash2_replay --draft D --target SHARD [--vocab V] "
                         "[--tokens 1,2,3] [--blocks N] [--device N] [--out F]\n");
    return 2;
  }
  if (!vocab.empty()) setenv("ZEROMOE_DFLASH2_VOCAB", vocab.c_str(), 1);

  std::vector<int> tokens;
  for (size_t i = 0; i < token_csv.size();) {
    size_t j = token_csv.find(',', i);
    if (j == std::string::npos) j = token_csv.size();
    tokens.push_back(std::atoi(token_csv.substr(i, j - i).c_str()));
    i = j + 1;
  }
  if (tokens.empty()) { std::fprintf(stderr, "empty --tokens\n"); return 2; }

  std::string err;
  auto d = zeromoe::dflash2::Draft::load(draft, target, device, err);
  if (!d) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
  std::printf("loaded: block=%d window=%d embd=%d taps=%d mask=%d\n", d->block_size(),
              d->window(), d->n_embd(), d->n_taps(), d->mask_token());

  std::vector<float> taps((size_t)d->n_taps() * d->n_embd(), 0.0f);
  FILE *fo = out.empty() ? nullptr : std::fopen(out.c_str(), "w");
  int anchor = tokens.back();
  int pos = (int)tokens.size() - 1;
  int bad = 0;
  for (int b = 0; b < blocks; ++b) {
    double inj_ms = 0.0;
    if (!d->inject(taps.data(), pos, &inj_ms)) {
      std::fprintf(stderr, "inject failed at pos %d\n", pos);
      return 1;
    }
    zeromoe::dflash2::DraftResult res;
    if (!d->draft(anchor, pos, res)) {
      std::fprintf(stderr, "draft failed at pos %d\n", pos);
      return 1;
    }
    for (float c : res.confidence)
      if (!std::isfinite(c)) ++bad;
    std::printf("block %2d pos=%d anchor=%d ->", b, pos, anchor);
    for (size_t i = 0; i < res.tokens.size(); ++i)
      std::printf(" %d(%.2f)", res.tokens[i], res.confidence[i]);
    std::printf("  [inject %.2f ms, draft %.2f ms]\n", inj_ms, res.ms);
    if (fo) {
      std::fprintf(fo, "%d %d", pos, anchor);
      for (int t : res.tokens) std::fprintf(fo, " %d", t);
      for (float c : res.confidence) std::fprintf(fo, " %.4f", c);
      std::fprintf(fo, " %.2f\n", res.ms);
    }
    anchor = res.tokens.empty() ? anchor : res.tokens[0];
    ++pos;
  }
  if (fo) std::fclose(fo);
  std::printf("%s\n", bad ? "NON-FINITE confidences seen" : "all confidences finite");
  return bad ? 1 : 0;
}
