#pragma once
// Graph side of dsv41_kv_codec.hpp: a device-op node that returns encode -> decode of F32 rows [ne0, ...].
#include "cuda_device_op.hpp"
#include "dsv41_kv_codec.hpp"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>

namespace zeromoe::dsv41 {

inline bool kv_roundtrip_enqueue(const ggml_tensor *node, void *stream, void *user) {
  const ggml_tensor *src = node->src[0];
  const int d = (int)src->ne[0];
  return dsv41_kv_roundtrip_launch(static_cast<float *>(node->data), static_cast<const float *>(src->data), d,
                                   ggml_nelements(src) / d, *static_cast<const int *>(user), stream);
}

// Returns x unchanged for Native, nullptr when the format cannot hold rows of this width.
inline ggml_tensor *kv_apply(ggml_context *ctx, ggml_backend_sched_t sched, ggml_backend_t cuda, ggml_tensor *x,
                             int format) {
  if (!x || format == (int)KvFormat::Native) return x;
  if (x->type != GGML_TYPE_F32 || !kv_format_supports((KvFormat)format, (int)x->ne[0])) {
    std::fprintf(stderr, "[DSV41-KV] format %d cannot hold %lld-wide rows of %s\n", format, (long long)x->ne[0],
                 ggml_type_name(x->type));
    return nullptr;
  }
  static const int ids[kKvFormats] = {0, 1, 2, 3, 4, 5, 6, 7};
  static zeromoe::graph::CudaDeviceOpContext ops[kKvFormats];
  auto &op = ops[format];
  op.enqueue = kv_roundtrip_enqueue;
  op.user = const_cast<int *>(&ids[format]);
  ggml_tensor *src = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
  ggml_tensor *dst = ggml_scale(ctx, src, 1.0f);  // an op output for the kernel to overwrite
  ggml_tensor *m = ggml_cpy(ctx, src, dst);
  m->extra = &op;
  for (ggml_tensor *t : {src, dst, m}) if (t != x) ggml_backend_sched_set_tensor_backend(sched, t, cuda);
  return m;
}

}  // namespace zeromoe::dsv41
