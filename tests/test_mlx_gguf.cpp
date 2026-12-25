// Decodes hand-made Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_NL blocks through the GGUF reader and compares
// them with values computed from the format's definition.
// With two arguments (draft.gguf, model.safetensors directory) it instead
// reports how far each GGUF draft matrix is from the original weights.
#include "mlx_gguf.hpp"
#include "mlx_weights.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

using namespace zeromoe::mlx;

namespace {
mx::array dense(const MlxQuantizedWeight &w) {
  // In float32: bf16 cannot hold the products exactly.
  mx::array d = mx::dequantize(w.weight, mx::astype(w.scales, mx::float32),
                               mx::astype(w.biases, mx::float32), w.group_size,
                               w.bits);
  d.eval();
  return d;
}

template <class T> void put(std::string &out, T v) {
  out.append(reinterpret_cast<const char *>(&v), sizeof v);
}
void put_name(std::string &out, const std::string &s) {
  put<uint64_t>(out, s.size());
  out += s;
}

int compare(const char *gguf, const char *dir) {
  MlxGguf g;
  g.open(gguf);
  MlxTensorStore store;
  std::string error;
  if (!store.open(dir, error)) {
    std::puts(error.c_str());
    return 1;
  }
  const std::pair<const char *, const char *> names[] = {
      {"fc.weight", "fc.weight"},
      {"markov_w2.weight", "markov_head.markov_w2.weight"},
      {"blk.0.attn_q.weight", "layers.0.self_attn.q_proj.weight"},
      {"blk.0.ffn_down.weight", "layers.0.mlp.down_proj.weight"},
      {"blk.4.ffn_down.weight", "layers.4.mlp.down_proj.weight"},
      {"blk.4.attn_v.weight", "layers.4.self_attn.v_proj.weight"}};
  bool ok = true;
  for (const auto &[a, b] : names) {
    const mx::array x = dense(g.matrix(a));
    const mx::array y = mx::astype(store.load(b), mx::float32);
    const float rms = mx::sqrt(mx::divide(mx::sum(mx::square(mx::subtract(x, y))),
                                          mx::sum(mx::square(y))))
                          .item<float>();
    std::printf("%-24s relative RMS error %.4f\n", a, double(rms));
    ok &= rms < 0.12f;
  }
  std::puts(ok ? "PASS: draft matrices" : "FAIL: draft matrices");
  return !ok;
}
} // namespace

int main(int argc, char **argv) {
  if (argc == 3)
    return compare(argv[1], argv[2]);

  std::string q4(144, '\0'), q6(210, '\0');
  std::vector<float> want4(256), want6(256);
  // d = 0.5, dmin = 0.25 as half floats.
  const uint16_t d = 0x3800, dmin = 0x3400;
  std::memcpy(&q4[0], &d, 2);
  std::memcpy(&q4[2], &dmin, 2);
  auto *s4 = reinterpret_cast<uint8_t *>(&q4[4]);
  for (int g = 0; g < 8; ++g) {
    const int scale = 7 * g + 5, least = 63 - 8 * g; // both use all six bits
    if (g < 4) {
      s4[g] |= uint8_t(scale);
      s4[g + 4] |= uint8_t(least);
    } else {
      s4[g + 4] |= uint8_t((scale & 15) | (least & 15) << 4);
      s4[g - 4] |= uint8_t((scale >> 4) << 6);
      s4[g] |= uint8_t((least >> 4) << 6);
    }
    for (int i = 0; i < 32; ++i) {
      const int code = (i * 5 + g) & 15, at = g * 32 + i;
      s4[12 + at / 64 * 32 + i] |= uint8_t(g % 2 ? code << 4 : code);
      want4[size_t(at)] = 0.5f * float(scale * code) - 0.25f * float(least);
    }
  }
  std::memcpy(&q6[208], &d, 2);
  for (int i = 0; i < 256; ++i) {
    const int code = (i * 11) & 63, scale = i / 16 - 7;
    q6[size_t(192 + i / 16)] = char(scale);
    const int part = i / 128, lane = i % 128 / 32, k = i % 32;
    q6[size_t(part * 64 + lane % 2 * 32 + k)] |=
        char(lane < 2 ? code & 15 : (code & 15) << 4);
    q6[size_t(128 + part * 32 + k)] |= char((code >> 4) << (2 * lane));
    want6[size_t(i)] = 0.5f * float(scale * (code - 32));
  }

  // Q5_K: Q4_K's scales, then the fifth bits, then the low four.
  std::string q5(176, '\0'), q8(8 * 34, '\0'), nl(3 * 8 * 18, '\0');
  std::vector<float> want5(256), want8(256), want_nl(3 * 256);
  q5.replace(0, 16, q4, 0, 16);
  for (int g = 0; g < 8; ++g)
    for (int i = 0; i < 32; ++i) {
      const int code = (i * 7 + 3 * g) & 31, at = g * 32 + i;
      q5[size_t(16 + i)] |= char((code >> 4) << g);
      q5[size_t(48 + g / 2 * 32 + i)] |= char(g % 2 ? (code & 15) << 4 : code & 15);
      want5[size_t(at)] = 0.5f * float((7 * g + 5) * code) - 0.25f * float(63 - 8 * g);
    }
  for (int b = 0; b < 8; ++b) {
    std::memcpy(&q8[size_t(b * 34)], b % 2 ? &d : &dmin, 2);
    for (int i = 0; i < 32; ++i) {
      const int code = (i * 37 + b * 11) % 255 - 127;
      q8[size_t(b * 34 + 2 + i)] = char(code);
      want8[size_t(b * 32 + i)] = (b % 2 ? 0.5f : 0.25f) * float(code);
    }
  }
  const float levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                            1,    13,   25,  38,  53,  69,  89,  113};
  for (int b = 0; b < 24; ++b) {
    std::memcpy(&nl[size_t(b * 18)], b % 2 ? &d : &dmin, 2);
    for (int i = 0; i < 32; ++i) {
      const int code = (i * 5 + b) & 15;
      nl[size_t(b * 18 + 2 + i % 16)] |= char(i < 16 ? code : code << 4);
      want_nl[size_t(b * 32 + i)] = (b % 2 ? 0.5f : 0.25f) * levels[code];
    }
  }

  std::string file = "GGUF";
  put<uint32_t>(file, 3);
  put<uint64_t>(file, 5);
  put<uint64_t>(file, 1);
  put_name(file, "general.architecture");
  put<uint32_t>(file, 8);
  put_name(file, "dflash");
  const struct {
    const char *name;
    uint32_t type;
    uint64_t rows;
    const std::string *data;
  } tensors[] = {{"a", 12, 1, &q4}, {"b", 14, 1, &q6}, {"c", 13, 1, &q5},
                 {"d", 8, 1, &q8},  {"e", 20, 3, &nl}};
  uint64_t offset = 0;
  for (const auto &x : tensors) {
    put_name(file, x.name);
    put<uint32_t>(file, 2);
    put<uint64_t>(file, 256);
    put<uint64_t>(file, x.rows);
    put<uint32_t>(file, x.type);
    put<uint64_t>(file, offset);
    offset += (x.data->size() + 31) / 32 * 32;
  }
  for (const auto &x : tensors) {
    file.resize((file.size() + 31) / 32 * 32);
    file += *x.data;
  }
  const auto path = std::filesystem::temp_directory_path() / "zeromoe_gguf_test.gguf";
  std::ofstream(path, std::ios::binary) << file;
  bool ok = true;
  {
    MlxGguf g;
    g.open(path.string());
    ok &= g.text("general.architecture") == "dflash";
    const mx::array a = dense(g.matrix("a")), b = dense(g.matrix("b"));
    float worst4 = 0, worst6 = 0;
    for (size_t i = 0; i < 256; ++i) {
      worst4 = std::max(worst4, std::fabs(a.data<float>()[i] - want4[i]));
      worst6 = std::max(worst6, std::fabs(b.data<float>()[i] - want6[i]));
    }
    // Q4_K is exact here (its scales fit bf16). Q6_K is stored again with 8
    // bits, so within a step of 1/255 of the widest group's range.
    std::printf("largest error: Q4_K %g, Q6_K %g\n", double(worst4), double(worst6));
    ok &= worst4 == 0.0f && worst6 <= 1.5f;

    const mx::array c = dense(g.matrix("c")), e = dense(g.matrix("d"));
    float worst5 = 0, worst8 = 0, worst_nl = 0;
    for (size_t i = 0; i < 256; ++i) {
      worst5 = std::max(worst5, std::fabs(c.data<float>()[i] - want5[i]));
      worst8 = std::max(worst8, std::fabs(e.data<float>()[i] - want8[i]));
    }
    std::vector<float> rows(4 * 256);
    const std::vector<int64_t> which{2, 0, 1, 2};
    g.read_rows("e", which, rows.data());
    for (size_t i = 0; i < rows.size(); ++i)
      worst_nl = std::max(worst_nl, std::fabs(rows[i] - want_nl[size_t(which[i / 256]) * 256 +
                                                                i % 256]));
    std::string part(40, '\0');
    g.read_part("e", 100, part.size(), part.data());
    std::printf("largest error: Q5_K %g, Q8_0 %g, IQ4_NL %g\n", double(worst5),
                double(worst8), double(worst_nl));
    ok &= worst5 == 0.0f && worst8 == 0.0f && worst_nl == 0.0f && part == nl.substr(100, 40);
  }
  std::filesystem::remove(path);
  std::puts(ok ? "PASS: MLX GGUF reader" : "FAIL: MLX GGUF reader");
  return !ok;
}
