#pragma once
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace dsv41_trace {
inline std::string &directory_storage() {
  static std::string value;
  return value;
}
inline int &selected_layer_storage() {
  static int value = -1;
  return value;
}
inline int &selected_pos_storage() {
  static int value = -1;
  return value;
}
inline void configure(const std::string &dir, int layer, int pos) {
  if (layer < -1 || pos < -1)
    throw std::invalid_argument("DeepSeek trace layer/position must be nonnegative");
  if (!dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec)
      throw std::runtime_error("cannot create DeepSeek trace directory '" + dir +
                               "': " + ec.message());
  }
  directory_storage() = dir;
  selected_layer_storage() = layer;
  selected_pos_storage() = pos;
}
inline const char *directory() {
  const auto &value = directory_storage();
  return value.empty() ? nullptr : value.c_str();
}
inline int selected_layer() { return selected_layer_storage(); }
inline int selected_pos() { return selected_pos_storage(); }
inline bool enabled(int layer, int pos) {
  return directory() && (selected_layer() < 0 || selected_layer() == layer) &&
         (selected_pos() < 0 || selected_pos() == pos);
}
inline void save(const char *name, int layer, int pos, const float *data,
                 size_t count) {
  const char *dir = directory();
  if (!dir || !data || count == 0 || !enabled(layer, pos)) return;
  char suffix[96];
  std::snprintf(suffix, sizeof(suffix), "/l%02d-p%d-%s.f32", layer, pos,
                name);
  std::ofstream out(std::string(dir) + suffix,
                    std::ios::binary | std::ios::trunc);
  if (out) out.write(reinterpret_cast<const char *>(data),
                     static_cast<std::streamsize>(count * sizeof(float)));
}

// Ordered routed-expert trace for offline cache-policy replay (deepseek_route_trace_file). One binary record per cache node call:
//   magic "ZRT1" once, then per call: u8 phase (0 prefill, 1 decode), u8 layer, i32 position, u16 tokens, u8 topk, tokens*topk x i16 expert ids.
// Prefill appears layer by layer (all tokens of a layer at once); decode token by token, layer by layer: the order the cache sees.
inline std::ofstream &route_trace_stream() { static std::ofstream f; return f; }
inline std::mutex &route_trace_mutex() { static std::mutex m; return m; }
inline void open_route_trace(const std::string &path) {
  if (path.empty()) return;
  std::lock_guard<std::mutex> lock(route_trace_mutex());
  auto &f = route_trace_stream();
  f.open(path, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("cannot open route trace file '" + path + "'");
  f.write("ZRT1", 4);
}
inline bool route_trace_on() { return route_trace_stream().is_open(); }
inline void route_trace_write(bool decode, int layer, int pos, int tokens, int topk, const int *ids) {
  std::lock_guard<std::mutex> lock(route_trace_mutex());
  auto &f = route_trace_stream();
  if (!f.is_open()) return;
  const uint8_t phase = decode ? 1 : 0, l = (uint8_t)layer, k = (uint8_t)topk;
  const int32_t p = pos;
  const uint16_t t = (uint16_t)tokens;
  f.write((const char *)&phase, 1); f.write((const char *)&l, 1); f.write((const char *)&p, 4);
  f.write((const char *)&t, 2); f.write((const char *)&k, 1);
  for (int i = 0; i < tokens * topk; ++i) { const int16_t id = (int16_t)ids[i]; f.write((const char *)&id, 2); }
}
// Real misses seen by the cache node: phase byte 2 = experts that also missed the DDR tier (SSD reads), 3 = experts that missed VRAM (H2D).
// Same record layout with tokens = 1 and topk = the number of ids.
inline void route_trace_note(uint8_t phase, int layer, int pos, const int *ids, int n) {
  if (n <= 0 || n > 255) return;
  std::lock_guard<std::mutex> lock(route_trace_mutex());
  auto &f = route_trace_stream();
  if (!f.is_open()) return;
  const uint8_t l = (uint8_t)layer, k = (uint8_t)n;
  const int32_t p = pos;
  const uint16_t t = 1;
  f.write((const char *)&phase, 1); f.write((const char *)&l, 1); f.write((const char *)&p, 4);
  f.write((const char *)&t, 2); f.write((const char *)&k, 1);
  for (int i = 0; i < n; ++i) { const int16_t id = (int16_t)ids[i]; f.write((const char *)&id, 2); }
}

} // namespace dsv41_trace
