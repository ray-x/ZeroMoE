#pragma once
// Host memory facts in /proc/meminfo format, so its parsers work unchanged on Windows.
#include <fstream>
#include <sstream>
#include <string>

// Contents of /proc/meminfo; empty when the platform has no equivalent (callers treat that as "unknown").
inline std::string host_meminfo_text() {
#if defined(_WIN32)
  zm_win32_memory m;
  if (!zm_win32_query_memory(&m)) return {};
  return "MemTotal: " + std::to_string(m.total_bytes / 1024) + " kB\nMemAvailable: " +
         std::to_string(m.available_bytes / 1024) + " kB\n";
#else
  std::ifstream f("/proc/meminfo");
  std::ostringstream text;
  if (f) text << f.rdbuf();
  return text.str();
#endif
}
