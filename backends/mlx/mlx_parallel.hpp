#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace zeromoe::mlx {

// Runs f(i) for i in [0, n) on up to `threads` threads; rethrows the first error.
template <class F> void parallel_for(size_t n, size_t threads, const F &f) {
  std::atomic<size_t> next{0};
  std::exception_ptr failed;
  std::mutex lock;
  const auto work = [&] {
    try {
      for (size_t i; (i = next++) < n;)
        f(i);
    } catch (...) {
      const std::lock_guard<std::mutex> hold(lock);
      if (!failed)
        failed = std::current_exception();
      next = n;
    }
  };
  std::vector<std::thread> pool;
  for (size_t t = 1; t < std::min(n, threads); ++t)
    pool.emplace_back(work);
  work();
  for (std::thread &t : pool)
    t.join();
  if (failed)
    std::rethrow_exception(failed);
}

} // namespace zeromoe::mlx
