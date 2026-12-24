#pragma once
// One copy of each dense weight (setting free_dense_host_copies, default on).
//
// The engine loads every dense weight into host memory at startup. Once a weight also lives on a GPU -- in the engine's
// dense pool (DeepSeek-V4.1) or in a graph's own device arena (GLM-5.x, Ling) -- the host copy is dead weight unless a
// CPU path still reads it. Keeping it costs host RAM that the expert pool could use (17.5 GiB on Ling 3.1 Flash).
// dense_host_copy_needed() lists the tensors host paths read; release_dense_host_copies() frees the rest of the copies
// that are on a device and logs both totals, so a run shows what it keeps in host memory and why.

#include "aligned_free.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>

#include "engine.hpp"
#include "logger.hpp"

namespace zeromoe::dense_host {

// Tensors a host path may read after the GPU holds a copy. Anything under 1 MiB is kept as well (not worth the audit).
//   norms, routers (gate_inp), Engram/PLE tables, the indexer, hyper-connection weights: host-side math in several
//     families; small next to the projections.
//   token_embd: the embedding lookup runs on the host (embedding_device defaults to the CPU).
//   output*: the LM head; some families compute the prompt's last logits on the host (DeepSeek: freeing it made the
//     first token the BOS id), the DFlash2 draft and the GLM MTP draft read it.
//   attn_q_a / attn_q_b: DeepSeek's host QKV node and the GLM-DSA host path (glm_dsa.hpp) read them.
// With mla_host_paths (the GLM family) also:
//   attn_kv_a: the GLM-DSA host path reads it and silently skips its work when the copy is missing.
//   attn_k_b / attn_v_b: the layer-by-layer MLA path builds its WUK/WUV caches from them.
inline bool dense_host_copy_needed(const std::string &name, size_t bytes, bool mla_host_paths) {
  if (bytes < (1u << 20)) return true;
  static const char *const kKeep[] = {"norm",     "gate_inp", "engram",     "ple_",    "attn_q_a",
                                      "attn_q_b", "token_embd", "indexer", "hc_"};
  for (const char *k : kKeep)
    if (name.find(k) != std::string::npos) return true;
  if (mla_host_paths)
    for (const char *k : {"attn_kv_a", "attn_k_b", "attn_v_b"})
      if (name.find(k) != std::string::npos) return true;
  return name.rfind("output", 0) == 0;
}

// Frees the host copy of every resident dense weight for which on_device(name, tensor) is true and that no host path
// needs. Returns the bytes freed and logs freed and kept totals under `tag`.
template <class OnDevice>
size_t release_dense_host_copies(StreamingEngine &engine, OnDevice &&on_device, bool mla_host_paths, const char *tag) {
  size_t freed = 0, kept = 0, host_only = 0;
  int freed_n = 0, kept_n = 0;
  for (auto &[name, tensor] : engine.resident_layers) {
    if (!tensor.host_ptr) continue;
    const size_t bytes = (size_t)tensor.meta.size_bytes;
    if (!on_device(name, tensor)) {
      host_only += bytes;
      continue;
    }
    if (dense_host_copy_needed(name, bytes, mla_host_paths)) {
      kept += bytes;
      ++kept_n;
      continue;
    }
    zm_aligned_free(tensor.host_ptr);
    tensor.host_ptr = nullptr;
    engine.release_host_memory(bytes);
    freed += bytes;
    ++freed_n;
  }
  LOG_INFO("%s one dense copy: freed %d host copies (%.2f GiB) now on the GPU; kept %d on the GPU and the host for host "
           "readers (%.2f GiB); %.2f GiB host-only (set free_dense_host_copies = false to keep every host copy)\n",
           tag, freed_n, freed / 1073741824.0, kept_n, kept / 1073741824.0, host_only / 1073741824.0);
  return freed;
}

// Families whose full graph owns its dense arena and releases the host copies once the arena holds them
// (glm5next_full_graph_bootstrap): GLM-5.3 Flash and Ling 3.1 Flash. GLM-5.3 (GLM_DSA) also runs this graph code but
// has host DSA and layer-by-layer paths that read dense weights; it is not released until that is audited.
inline bool graph_family_releases(const StreamingEngine &engine) {
  const ModelFamily f = engine.family_ops.family;
  return f == ModelFamily::GLM5NEXT || f == ModelFamily::BailingMoE3;
}

// Logs how much dense data stays in host memory and why.
inline void report_dense_host_copies(const StreamingEngine &engine, const char *why) {
  size_t bytes = 0, on_gpu = 0;
  int n = 0;
  for (const auto &[name, tensor] : engine.resident_layers) {
    if (!tensor.host_ptr) continue;
    bytes += (size_t)tensor.meta.size_bytes;
    if (tensor.device_ptr) on_gpu += (size_t)tensor.meta.size_bytes;
    ++n;
  }
  LOG_INFO("[DENSE-HOST] %d dense host copies hold %.2f GiB of host memory (%.2f GiB of them also on the GPU); %s\n", n,
           bytes / 1073741824.0, on_gpu / 1073741824.0, why);
}

}  // namespace zeromoe::dense_host
