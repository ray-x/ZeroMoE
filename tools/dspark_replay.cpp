// dspark_replay -- run the engine DSpark draft (models/deepseek/dspark_draft.cpp) over a target feature dump
// (dspark_dump_path, "DSPK" v1) exactly like tools/dspark_study/study.py: for every step i with `window` earlier
// records, the ring holds records i-window..i-1, the anchor is record i's token, and the block's proposals are
// compared with the next block_size recorded tokens. Prints acceptance and per-pass timing; --out writes one
// line per step (pos anchor tokens[5] confidences[5] truth[5] draft_ms) for comparison with study.py --steps-out.
//
//   dspark_replay --draft D.gguf --target SHARD.gguf --dump dspark_dump.bin [--device N] [--out steps.tsv]
#include "dspark_draft.hpp"

#include <algorithm>
#include <functional>
#include <chrono>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  std::string draft, target, dump, out, hist_out;
  int device = 0, gap_ms = 0;
  bool warm = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "--draft") draft = argv[i + 1];
    else if (k == "--target") target = argv[i + 1];
    else if (k == "--dump") dump = argv[i + 1];
    else if (k == "--device") device = std::atoi(argv[i + 1]);
    else if (k == "--out") out = argv[i + 1];
    else if (k == "--gap-ms") gap_ms = std::atoi(argv[i + 1]);  // idle time before each draft (decode-loop cadence)
    else if (k == "--warm") warm = std::atoi(argv[i + 1]) != 0;  // keep the GPU warm during the gap
    else if (k == "--hist-out") hist_out = argv[i + 1];  // "stage expert count" lines (turns the expert counting on)
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  if (draft.empty() || target.empty() || dump.empty()) {
    std::fprintf(stderr, "usage: dspark_replay --draft D --target SHARD --dump DUMP [--device N] [--out F]\n");
    return 2;
  }
  FILE *f = std::fopen(dump.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "cannot open %s\n", dump.c_str()); return 1; }
  char magic[4];
  int32_t hdr[3];
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "DSPK", 4) != 0 || std::fread(hdr, 4, 3, f) != 3) {
    std::fprintf(stderr, "bad dump header\n");
    return 1;
  }
  const int nt = hdr[1], D = hdr[2];
  std::vector<int> pos, tok;
  std::vector<float> feat;
  for (;;) {
    int32_t rec[2];
    if (std::fread(rec, 4, 2, f) != 2) break;
    const size_t at = feat.size();
    feat.resize(at + (size_t)nt * D);
    if (std::fread(feat.data() + at, 4, (size_t)nt * D, f) != (size_t)nt * D) { feat.resize(at); break; }
    pos.push_back(rec[0]);
    tok.push_back(rec[1]);
  }
  std::fclose(f);
  std::string err;
  const auto t_load = std::chrono::steady_clock::now();
  zeromoe::dspark::DraftOptions options;
  options.expert_stats = !hist_out.empty();  // --hist-out needs the per-stage routed-expert counts
  auto d = zeromoe::dspark::Draft::load(draft, target, device, err, options);
  if (!d) { std::fprintf(stderr, "draft load failed: %s\n", err.c_str()); return 1; }
  std::printf("loaded draft on CUDA%d in %.1f s; %zu records, block %d, window %d\n", device,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count(), pos.size(),
              d->block_size(), d->window());
  if (d->n_taps() != nt || d->n_embd() != D) { std::fprintf(stderr, "dump taps/width do not match the draft\n"); return 1; }
  const int B = d->block_size(), W = d->window();
  FILE *o = out.empty() ? nullptr : std::fopen(out.c_str(), "w");
  std::vector<long> hist((size_t)B + 1, 0), per_ok((size_t)B, 0);
  std::vector<double> draft_ms, inject_ms;
  int steps = 0;
  // Contiguous runs only (the dump of one request).
  size_t s = 0;
  while (s < pos.size()) {
    size_t e = s + 1;
    while (e < pos.size() && pos[e] == pos[e - 1] + 1) ++e;
    d->reset();
    for (size_t i = s; i < e; ++i) {
      if (i >= s + (size_t)W && i + (size_t)B + 1 < e) {
        zeromoe::dspark::DraftResult r;
        if (gap_ms > 0) {
          if (warm) d->keep_warm(gap_ms * 1000);
          std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        }
        if (!d->draft(tok[i], pos[i], r)) { std::fprintf(stderr, "draft failed at %zu\n", i); return 1; }
        int m = 0;
        while (m < B && r.tokens[(size_t)m] == tok[i + 1 + (size_t)m]) ++m;
        ++hist[(size_t)m];
        for (int k = 0; k < B; ++k) per_ok[(size_t)k] += r.tokens[(size_t)k] == tok[i + 1 + (size_t)k];
        if (steps > 0) draft_ms.push_back(r.ms);
        ++steps;
        if (o) {
          std::fprintf(o, "%d\t%d", pos[i], tok[i]);
          for (int k = 0; k < B; ++k) std::fprintf(o, "\t%d", r.tokens[(size_t)k]);
          for (int k = 0; k < B; ++k) std::fprintf(o, "\t%.6f", r.confidence[(size_t)k]);
          for (int k = 0; k < B; ++k) std::fprintf(o, "\t%d", tok[i + 1 + (size_t)k]);
          std::fprintf(o, "\t%.4f\n", r.ms);
        }
      }
      double ims = 0.0;
      if (!d->inject(feat.data() + i * (size_t)nt * D, pos[i], &ims)) { std::fprintf(stderr, "inject failed\n"); return 1; }
      if (i > s) inject_ms.push_back(ims);
    }
    s = e;
  }
  if (o) std::fclose(o);
  auto stats = [](std::vector<double> v, const char *name) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    std::printf("%s: mean %.3f ms  p50 %.3f  p95 %.3f  (n=%zu)\n", name, sum / v.size(), v[v.size() / 2],
                v[std::min(v.size() - 1, (size_t)(v.size() * 0.95))], v.size());
  };
  double acc = 0;
  for (int k = 0; k <= B; ++k) acc += (double)k * hist[(size_t)k];
  std::printf("steps %d  accepted-prefix histogram:", steps);
  for (long h : hist) std::printf(" %ld", h);
  std::printf("\nmean accepted %.3f -> %.3f tokens per verify (all %d drafts verified)\nper-position match:", acc / std::max(steps, 1),
              1 + acc / std::max(steps, 1), B);
  for (int k = 0; k < B; ++k) std::printf(" %.3f", (double)per_ok[(size_t)k] / std::max(steps, 1));
  std::printf("\n");
  stats(draft_ms, "draft pass (block, host embed + graph + readback)");
  stats(inject_ms, "inject (one position)");
  auto ehist = d->expert_histogram();
  if (!hist_out.empty()) {
    FILE *hf = std::fopen(hist_out.c_str(), "w");
    for (size_t st = 0; hf && st < ehist.size(); ++st)
      for (size_t e = 0; e < ehist[st].size(); ++e) std::fprintf(hf, "%zu %zu %ld\n", st, e, ehist[st][e]);
    if (hf) std::fclose(hf);
  }
  for (size_t st = 0; st < ehist.size(); ++st) {
    auto h = ehist[st];
    std::sort(h.begin(), h.end(), std::greater<long>());
    long tot = 0, used = 0;
    for (long x : h) { tot += x; used += x > 0; }
    auto cover = [&](double f) { long acc = 0; int k = 0; for (long x : h) { acc += x; ++k; if (acc >= f * tot) break; } return k; };
    std::printf("draft stage %zu: %ld of %zu experts used; experts covering 90/95/99%% of routes: %d / %d / %d\n", st, used,
                h.size(), cover(0.90), cover(0.95), cover(0.99));
  }
  return 0;
}
