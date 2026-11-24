// dsv41_payload_copy.h -- prefill route payload delivery (ggml_deepseek_v41_graph.cpp): copies the payload from mapped
// pinned host memory into a GPU tensor with a kernel, so it does not queue behind the next layer's expert prefetch on
// that GPU's copy engine.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
bool dsv41_copy_mapped_launch(const float *mapped_src, float *dst, size_t n, void *stream);
#ifdef __cplusplus
}
#endif
