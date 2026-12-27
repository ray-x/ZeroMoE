// CopyPool: every piece of every job runs exactly once, whatever the sizes of the jobs before it.
#include "copy_pool.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>

int main() {
  std::atomic<int> current{0};
  std::atomic<bool> finished{false};
  std::thread watchdog([&] {  // a lost piece blocks run() for good
    for (int last = -1; !finished;) {
      for (int i = 0; i < 100 && !finished; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      const int now = current;
      if (!finished && now == last) {
        std::fprintf(stderr, "copy pool: FAIL, job %d never ended\n", now);
        std::_Exit(1);
      }
      last = now;
    }
  });
  int wrong = 0;
  {
    zeromoe::graph::CopyPool pool(3);
    for (int job = 0; job < 200000; ++job) {
      current = job;
      std::atomic<int> hits[9] = {};
      const int pieces =
          3 * (int)(((unsigned)job * 2654435761u >> 7) % 4);  // three planes of 0 to 3 experts
      pool.run(pieces, [&hits](int i) { hits[i].fetch_add(1); });
      for (int i = 0; i < 9; ++i) wrong += hits[i] != (i < pieces ? 1 : 0);
    }
  }
  finished = true;
  watchdog.join();
  std::printf("copy pool: %s\n", wrong == 0 ? "PASS" : "FAIL, a piece did not run exactly once");
  return wrong == 0 ? 0 : 1;
}
