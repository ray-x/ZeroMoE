// GraphLauncher: the caller keeps working while the submission is blocked waiting for it.
#include "graph_launcher.hpp"

#include <atomic>
#include <cstdio>

int main() {
  zeromoe::graph::GraphLauncher launcher;
  int failures = 0;
  const auto check = [&](bool ok, const char *what) {
    if (!ok) {
      ++failures;
      std::printf("FAIL %s\n", what);
    }
  };
  for (int round = 0; round < 20000; ++round) {
    std::atomic<int> asked{0}, answered{0};
    launcher.start([&] {
      for (int layer = 1; layer <= 3; ++layer) {
        asked.store(layer);
        while (answered.load() != layer) {
        }
      }
      return round % 7 != 0;
    });
    for (int layer = 1; layer <= 3; ++layer) {
      while (asked.load() != layer) {
      }
      answered.store(layer);
    }
    check(launcher.wait() == (round % 7 != 0), "result of the submission");
  }
  { zeromoe::graph::GraphLauncher unused; }  // must end without ever having been started
  if (!failures) std::printf("graph launcher: all checks passed\n");
  return failures ? 1 : 0;
}
