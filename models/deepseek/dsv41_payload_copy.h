// dsv41_payload_copy.h -- prefill route payload delivery (ggml_deepseek_v41_graph.cpp): copies the payload from mapped
// pinned host memory into a GPU tensor with a kernel, so it does not queue behind the next layer's expert prefetch on
// that GPU's copy engine.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif
bool dsv41_copy_mapped_launch(const float *mapped_src, float *dst, size_t n, void *stream);
// Reverse direction: copy device VRAM into mapped pinned host memory with a kernel, so partial-sum sends do not queue
// behind expert-prefetch H2D copies on the device's DMA copy engine.
bool dsv41_copy_device_to_mapped_launch(const float *src, float *mapped_dst, size_t n, void *stream);
// Decode lane merge: waits (on the GPU) until the CPU lane sets flag[0], then dst = gpu + lane and clears flag[0].
// lane and flag are mapped pinned host memory. After 30 s without the flag it sets flag[1] and adds nothing.
bool dsv41_lane_merge_launch(const float *gpu, float *dst, const float *mapped_lane, unsigned *mapped_flag, size_t n,
                             void *stream);
#ifdef __cplusplus
}
#endif
