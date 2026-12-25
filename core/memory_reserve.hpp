#pragma once

// A memory reserve, the one sizing input a user gives for RAM or VRAM (docs/design/config-simplification.md): how much to leave free.
// Written as a number of GiB (`12`, `"12GiB"`) or a share of the total (`"10%"`). Pure parsing plus the process-wide value that
// `host_ram_reserve` publishes for the family code, which sizes its pools from it.

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdlib>
#include <optional>
#include <string>

namespace zeromoe {

struct MemoryReserve {
  double value = 0.0;
  bool percent = false;
};

// "12", "12GiB", "12 gb", "10%", "10 %". GB is read as GiB. Percent must be below 90. nullopt on anything else.
inline std::optional<MemoryReserve> parse_memory_reserve(const std::string &text) {
  size_t b = 0, e = text.size();
  while (b < e && std::isspace((unsigned char)text[b])) ++b;
  while (e > b && std::isspace((unsigned char)text[e - 1])) --e;
  std::string t = text.substr(b, e - b);
  if (t.empty()) return std::nullopt;
  MemoryReserve r;
  if (t.back() == '%') {
    r.percent = true;
    t.pop_back();
  } else {
    std::string lower;
    for (char ch : t) lower.push_back((char)std::tolower((unsigned char)ch));
    for (const char *suffix : {"gib", "gb", "g"}) {
      const std::string s = suffix;
      if (lower.size() > s.size() && lower.compare(lower.size() - s.size(), s.size(), s) == 0) {
        t.resize(t.size() - s.size());
        break;
      }
    }
  }
  while (!t.empty() && std::isspace((unsigned char)t.back())) t.pop_back();
  if (t.empty()) return std::nullopt;
  char *end = nullptr;
  const double v = std::strtod(t.c_str(), &end);
  if (end == t.c_str() || *end != '\0' || !std::isfinite(v) || v < 0.0) return std::nullopt;
  if (r.percent && v >= 90.0) return std::nullopt;
  r.value = v;
  return r;
}

inline double reserve_gib(const MemoryReserve &r, double total_gib) {
  return r.percent ? total_gib * r.value / 100.0 : r.value;
}

// A reserve in decimal GB (the unit of moe_cache_reserve_gb) for a GPU with `device_vram_gb` decimal GB. A share is of that GPU's VRAM.
// Never zero: moe_cache_reserve_gb = 0 means "not set".
inline double reserve_gb_for_device(const MemoryReserve &r, double device_vram_gb) {
  const double gb = r.percent ? device_vram_gb * r.value / 100.0 : r.value * 1.073741824;
  return gb > 0.001 ? gb : 0.001;
}

inline std::string describe_reserve(const MemoryReserve &r, double total_gib) {
  char buf[96];
  if (r.percent)
    std::snprintf(buf, sizeof buf, "%.1f GiB (%.4g%% of %.1f GiB)", reserve_gib(r, total_gib), r.value, total_gib);
  else
    std::snprintf(buf, sizeof buf, "%.1f GiB", r.value);
  return buf;
}

// Total system RAM in GiB from /proc/meminfo; 0 when it cannot be read.
inline double system_mem_total_gib() {
  double total = 0.0;
  if (FILE *f = std::fopen("/proc/meminfo", "r")) {
    char line[256];
    while (std::fgets(line, sizeof line, f)) {
      unsigned long long kb = 0;
      if (std::sscanf(line, "MemTotal: %llu kB", &kb) == 1) {
        total = (double)kb / (1024.0 * 1024.0);
        break;
      }
    }
    std::fclose(f);
  }
  return total;
}

// `host_ram_reserve` in GiB once the config is validated; negative = not set (the family keeps its default margin).
inline double &host_ram_reserve_gib_override() {
  static double value = -1.0;
  return value;
}

} // namespace zeromoe
