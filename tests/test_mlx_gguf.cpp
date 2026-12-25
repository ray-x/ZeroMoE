// Decodes hand-made Q4_K and Q6_K blocks through the GGUF reader and compares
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

  std::string file = "GGUF";
  put<uint32_t>(file, 3);
  put<uint64_t>(file, 2);
  put<uint64_t>(file, 1);
  put_name(file, "general.architecture");
  put<uint32_t>(file, 8);
  put_name(file, "dflash");
  const uint32_t types[] = {12, 14};
  const char *names[] = {"a", "b"};
  const uint64_t offsets[] = {0, 160};
  for (int i = 0; i < 2; ++i) {
    put_name(file, names[i]);
    put<uint32_t>(file, 2);
    put<uint64_t>(file, 256);
    put<uint64_t>(file, 1);
    put<uint32_t>(file, types[i]);
    put<uint64_t>(file, offsets[i]);
  }
  file.resize((file.size() + 31) / 32 * 32);
  file += q4;
  file.resize((file.size() + 31) / 32 * 32);
  file += q6;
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
  }
  std::filesystem::remove(path);
  std::puts(ok ? "PASS: MLX GGUF reader" : "FAIL: MLX GGUF reader");
  return !ok;
}
