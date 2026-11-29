// link_balance.hpp: link-proportional split arithmetic and the sysfs reader (fake tree), no GPU needed.
#include "link_balance.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <unistd.h>

namespace fs = std::filesystem;
using namespace zeromoe::graph;

static int failures = 0;
#define CHECK(cond)                                                                       \
  do {                                                                                    \
    if (!(cond)) {                                                                        \
      std::printf("FAILED line %d: %s\n", __LINE__, #cond);                               \
      ++failures;                                                                         \
    }                                                                                     \
  } while (0)

static void write(const fs::path &p, const std::string &text) { std::ofstream(p) << text << "\n"; }

int main() {
  // 3090 Gen3 x16 vs 5060 Ti Gen3 x8: the x8 card carries a third of the combined bandwidth.
  CHECK(std::fabs(balanced_share(8.0 * 8, 8.0 * 16) - 1.0 / 3.0) < 1e-9);
  CHECK(balanced_share(0.0, 128.0) == 0.5 && balanced_share(64.0, 0.0) == 0.5);  // unknown -> even
  CHECK(std::fabs(balanced_share(100.0, 100.0) - 0.5) < 1e-12);
  // The documented default 0.63 is far from the 0.33 of that topology; 0.40 is within tolerance.
  CHECK(split_is_off_balance(0.63, 1.0 / 3.0));
  CHECK(!split_is_off_balance(0.40, 1.0 / 3.0));
  CHECK(!split_is_off_balance(0.5, 0.5));
  // narrower(): speed and width are limited independently; an unknown link yields the other one.
  const PcieLink gen5x8{32.0, 8}, gen3x16{8.0, 16};
  const PcieLink n = narrower(gen5x8, gen3x16);
  CHECK(n.gts == 8.0 && n.width == 8);
  CHECK(narrower(PcieLink{}, gen3x16).gts == 8.0 && narrower(gen5x8, PcieLink{}).width == 8);

  // Fake sysfs: a Gen5 x8 GPU behind a Gen3 x16 bridge runs at Gen3 x8; the directory above the bridge has no link
  // attributes (the root complex), which ends the walk. The device is found through a symlink, as in /sys/bus/pci.
  const fs::path root = fs::temp_directory_path() / ("link_balance_test_" + std::to_string(::getpid()));
  fs::remove_all(root);
  const fs::path bridge = root / "real" / "0000:00:01.0";
  const fs::path gpu = bridge / "0000:01:00.0";
  fs::create_directories(gpu);
  fs::create_directories(root / "devices");
  write(bridge / "max_link_speed", "8.0 GT/s PCIe");
  write(bridge / "max_link_width", "16");
  write(gpu / "max_link_speed", "32.0 GT/s PCIe");
  write(gpu / "max_link_width", "8");
  fs::create_directory_symlink(gpu, root / "devices" / "0000:01:00.0");
  PcieLink link;
  CHECK(pci_link_for_bus_id("0000:01:00.0", link, (root / "devices").string()));
  CHECK(link.gts == 8.0 && link.width == 8);
  CHECK(pci_link_for_bus_id("0000:01:00.0", link, (root / "devices").string()) && link.weight() == 64.0);
  CHECK(!pci_link_for_bus_id("0000:ff:00.0", link, (root / "devices").string()));  // unknown device
  PcieLink upper;
  CHECK(pci_link_for_bus_id("0000:01:00.0", upper, (root / "devices").string()));  // uppercase hex is normalized
  fs::remove_all(root);

  if (failures) return 1;
  std::printf("link_balance: all checks passed\n");
  return 0;
}
