#pragma once

#include "inkling2_draft_checkpoint.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <fstream>
#include <memory>

namespace inkling2 {

class SmallDraftWeights {
 public:
  SmallDraftWeights(const std::string &path, ggml_backend_t backend) {
    if (!backend) throw std::runtime_error("Inkling draft requires a backend");
    const auto checkpoint = SmallDraftCheckpoint::load(path);
    context_.reset(ggml_init({checkpoint.tensors.size() * ggml_tensor_overhead(),
                             nullptr, true}));
    if (!context_) throw std::runtime_error("cannot allocate Inkling draft tensor metadata");
    for (const auto &[name, info] : checkpoint.tensors) {
      std::vector<int64_t> dims(info.shape.rbegin(), info.shape.rend());
      auto *tensor = ggml_new_tensor(context_.get(), GGML_TYPE_BF16, dims.size(), dims.data());
      ggml_set_name(tensor, name.c_str());
      tensors_.emplace(name, tensor);
    }
    buffer_.reset(ggml_backend_alloc_ctx_tensors(context_.get(), backend));
    if (!buffer_) throw std::runtime_error("cannot allocate BF16 Inkling draft weights");
    ggml_backend_buffer_set_usage(buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::ifstream source(path, std::ios::binary);
    std::vector<char> chunk(8 << 20);
    for (const auto &[name, info] : checkpoint.tensors) {
      source.seekg(info.offset);
      for (size_t offset = 0; offset < info.length;) {
        const size_t bytes = std::min<uint64_t>(chunk.size(), info.length - offset);
        if (!source.read(chunk.data(), bytes))
          throw std::runtime_error("cannot read Inkling draft tensor: " + name);
        ggml_backend_tensor_set(tensors_.at(name), chunk.data(), offset, bytes);
        offset += bytes;
      }
    }
  }

  ggml_tensor *at(const std::string &name) const { return tensors_.at(name); }
  size_t device_bytes() const { return ggml_backend_buffer_get_size(buffer_.get()); }

 private:
  std::unique_ptr<ggml_context, decltype(&ggml_free)> context_{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{
      nullptr, ggml_backend_buffer_free};
  std::unordered_map<std::string, ggml_tensor *> tensors_;
};

} // namespace inkling2
