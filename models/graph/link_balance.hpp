// link_balance.hpp -- splitting host-to-device copies between two GPUs in proportion to their PCIe links.
//
// graph_prefill_split is the core GPU's share of each layer's cold experts in the prefill prefetch ring; both GPUs copy
// at once, so the copies finish together when each GPU's share is proportional to its link bandwidth. A link's
// bandwidth is proportional to transfer rate x lanes, and the link a GPU can actually use is limited by the slowest
// device on its path to the root complex (the GPU's own maximum and every bridge above it), e.g. a Gen5 x8 card in a
// Gen3 slot runs at Gen3 x8. The static maxima in sysfs avoid a copy benchmark and the idle-power link downshift that
// `current_link_speed` shows.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace zeromoe::graph {

struct PcieLink {
  double gts = 0.0;  // transfer rate per lane, GT/s
  int width = 0;     // lanes
  double weight() const { return gts * width; }  // relative bandwidth (same line encoding within one generation family)
};

// Share of the work the first device should take so both links finish together. 0.5 when either weight is unknown.
inline double balanced_share(double weight_first, double weight_second) {
  if (!(weight_first > 0.0) || !(weight_second > 0.0)) return 0.5;
  return weight_first / (weight_first + weight_second);
}

// True when an explicit split differs from the link-balanced share by more than `tolerance`.
inline bool split_is_off_balance(double configured, double balanced, double tolerance = 0.15) {
  return std::fabs(configured - balanced) > tolerance;
}

// The more restrictive of two links (speed and width are limited independently).
inline PcieLink narrower(const PcieLink &a, const PcieLink &b) {
  if (a.width <= 0 || a.gts <= 0.0) return b;
  if (b.width <= 0 || b.gts <= 0.0) return a;
  return {std::min(a.gts, b.gts), std::min(a.width, b.width)};
}

namespace detail {
inline bool read_text(const std::filesystem::path &p, std::string &out) {
  std::ifstream f(p);
  return static_cast<bool>(f) && static_cast<bool>(std::getline(f, out));
}
// "16.0 GT/s PCIe" -> 16.0; "8" -> 8
inline double leading_number(const std::string &s) { return std::atof(s.c_str()); }
inline bool read_link(const std::filesystem::path &dir, PcieLink &out) {
  std::string speed, width;
  if (!read_text(dir / "max_link_speed", speed) || !read_text(dir / "max_link_width", width)) return false;
  out.gts = leading_number(speed);
  out.width = static_cast<int>(leading_number(width));
  return out.gts > 0.0 && out.width > 0;
}
}  // namespace detail

// The usable link of the PCI device `bus_id` ("0000:65:00.0", any case): its own maximum limited by every upstream bridge
// that reports one. false when sysfs has no link information (virtual machine, non-Linux).
inline bool pci_link_for_bus_id(std::string bus_id, PcieLink &out, const std::string &sysfs_root = "/sys/bus/pci/devices") {
  std::transform(bus_id.begin(), bus_id.end(), bus_id.begin(), [](unsigned char c) { return std::tolower(c); });
  std::error_code ec;
  std::filesystem::path dir = std::filesystem::canonical(std::filesystem::path(sysfs_root) / bus_id, ec);
  if (ec) return false;
  PcieLink link;
  if (!detail::read_link(dir, link)) return false;
  for (std::filesystem::path up = dir.parent_path(); up.has_parent_path(); up = up.parent_path()) {
    PcieLink bridge;
    if (!detail::read_link(up, bridge)) break;  // reached the root complex (no link attributes)
    link = narrower(link, bridge);
  }
  out = link;
  return true;
}

}  // namespace zeromoe::graph
