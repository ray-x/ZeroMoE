#pragma once
// Loads model tensors (or parts of them) into backend buffers with parallel O_DIRECT reads.
//
// Reading them through the file mapping instead leaves every byte in the page cache, mapped, until
// the process unmaps the file: next to a DDR expert pool that takes most of the RAM, the kernel
// then has to reclaim those pages while the pool grows.

#include "offload_store.hpp"

#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace zeromoe::graph {

class DirectWeightLoader {
 public:
  explicit DirectWeightLoader(const std::vector<std::string> &shards) {
    for (const auto &path : shards) {
      const int buffered = ::open(path.c_str(), O_RDONLY);
      if (buffered < 0) throw std::runtime_error("cannot open " + path);
      files_.push_back({buffered, ::open(path.c_str(), O_RDONLY | O_DIRECT)});
    }
  }
  ~DirectWeightLoader() {
    for (const File &f : files_) {
      ::close(f.buffered);
      if (f.direct >= 0) ::close(f.direct);
    }
  }
  DirectWeightLoader(const DirectWeightLoader &) = delete;
  DirectWeightLoader &operator=(const DirectWeightLoader &) = delete;

  // `bytes` at `file_offset` of shard `shard` go to `tensor` at `tensor_offset`.
  void add(ggml_tensor *tensor, size_t tensor_offset, int shard, uint64_t file_offset,
           size_t bytes) {
    if (shard < 0 || size_t(shard) >= files_.size())
      throw std::runtime_error(std::string("no shard holds ") + tensor->name);
    for (size_t at = 0; at < bytes; at += kChunk)
      jobs_.push_back(
          {tensor, tensor_offset + at, shard, file_offset + at, std::min(kChunk, bytes - at)});
  }

  // Runs all jobs; throws when one fails. Reads run in parallel, uploads one at a time.
  void run() {
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex upload;
    std::vector<std::thread> workers;
    for (size_t w = 0; w < std::min(kWorkers, jobs_.size()); ++w)
      workers.emplace_back([&] {
        std::vector<char> data;
        for (size_t i; !failed && (i = next++) < jobs_.size();) {
          const Job &j = jobs_[i];
          const File &f = files_[size_t(j.shard)];
          data.resize(std::max(data.size(), j.bytes));
          if (!zeromoe::offload::detail::pread_bounce(f.direct, data.data(), j.bytes,
                                                      off_t(j.file_offset)) &&
              !zeromoe::offload::detail::pread_all(f.buffered, data.data(), j.bytes,
                                                   off_t(j.file_offset))) {
            failed = true;
            break;
          }
          std::lock_guard<std::mutex> lock(upload);
          ggml_backend_tensor_set(j.tensor, data.data(), j.tensor_offset, j.bytes);
        }
      });
    for (auto &w : workers) w.join();
    jobs_.clear();
    if (failed) throw std::runtime_error("reading weights from the model file failed");
  }

 private:
  static constexpr size_t kChunk = size_t{8} << 20;
  static constexpr size_t kWorkers = 8;
  struct File {
    int buffered, direct;
  };
  struct Job {
    ggml_tensor *tensor;
    size_t tensor_offset;
    int shard;
    uint64_t file_offset;
    size_t bytes;
  };
  std::vector<File> files_;
  std::vector<Job> jobs_;
};

}  // namespace zeromoe::graph
