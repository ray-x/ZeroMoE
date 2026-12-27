#pragma once
// A few helper threads that split the pieces of one copy job with the calling thread. Jobs come
// from one thread, one at a time.
//
// Every job has its own counters. With counters shared by all jobs, a helper that was late to leave
// a small job could take a piece of the next, larger one, find it outside its own job and drop it:
// the caller then waited for that piece for good, or used a slot that was never copied.
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace zeromoe::graph {

class CopyPool {
 public:
  explicit CopyPool(int helpers) {
    for (int i = 0; i < helpers; ++i) threads_.emplace_back([this] { helper(); });
  }
  ~CopyPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    work_.notify_all();
    for (auto &t : threads_) t.join();
  }
  CopyPool(const CopyPool &) = delete;
  CopyPool &operator=(const CopyPool &) = delete;

  // Runs fn(0) ... fn(n - 1), each exactly once, and returns when all of them are done.
  void run(int n, std::function<void(int)> fn) {
    const auto job = std::make_shared<Job>();
    job->n = n;
    job->fn = std::move(fn);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      job_ = job;
    }
    work_.notify_all();
    work_on(*job);
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [&] { return job->finished.load() >= n; });
  }

 private:
  struct Job {
    int n = 0;
    std::function<void(int)> fn;
    std::atomic<int> next{0}, finished{0};
  };
  void work_on(Job &job) {
    for (int i; (i = job.next.fetch_add(1)) < job.n;) {
      job.fn(i);
      if (job.finished.fetch_add(1) + 1 < job.n) continue;
      std::lock_guard<std::mutex> lock(
          mutex_);  // the caller either sees the count or is already waiting
      done_.notify_all();
    }
  }
  void helper() {
    std::shared_ptr<Job> job;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_.wait(lock, [&] { return stop_ || job_ != job; });
        if (stop_) return;
        job = job_;
      }
      work_on(*job);
    }
  }

  std::mutex mutex_;
  std::condition_variable work_, done_;
  std::shared_ptr<Job> job_;
  bool stop_ = false;
  std::vector<std::thread> threads_;
};

}  // namespace zeromoe::graph
