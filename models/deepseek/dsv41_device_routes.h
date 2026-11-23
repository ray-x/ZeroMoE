// dsv41_device_routes.h -- shared layout between the device route-map kernel and its host miss server.
#pragma once

#include <cstdint>

#define DSV41_MISS_RING_MAX 64
#define DSV41_ROUTE_MAX_POOLS 8
#define DSV41_USE_LOG_SIZE (1 << 20)  // power of two

// Reverse tag arrays of the pools one layer site can route to (device pointers), passed by value.
struct Dsv41RouteTags {
  int32_t *tag[DSV41_ROUTE_MAX_POOLS];
};

// One request slot in mapped host memory. The device writes layer, n and every routed expert of the layer with a
// miss flag (the host holds the hits while it uploads the misses), then seq; the host serves the request and sets
// done = seq. `unresolved` counts requests the host could not satisfy (a bug; checked by the host).
struct Dsv41MissRing {
  volatile int32_t seq;
  volatile int32_t done;
  int32_t layer;
  int32_t n;
  int32_t unresolved;
  int32_t pad[3];
  int32_t experts[DSV41_MISS_RING_MAX];
  int32_t miss[DSV41_MISS_RING_MAX];
};

// Every routed (layer, expert) key, appended by the kernel so the host can refresh the topology's LRU recency
// for device hits (find_expert bumps last_used_clock / hit_count). `head` is published after the keys.
struct Dsv41UseLog {
  volatile int64_t head;
  int64_t pad[7];
  int32_t keys[DSV41_USE_LOG_SIZE];
};

#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
bool dsv41_route_map_launch(const int32_t *ids, const float *weights, int n_routes, int topk, int layer,
                            int n_experts, const int32_t *fwd, Dsv41RouteTags tags, int n_pools,
                            Dsv41MissRing *ring_device, int32_t *seq_counter, Dsv41UseLog *use_log_device,
                            unsigned long long *use_counter, float *out, int width, void *stream);
bool dsv41_copy_mapped_launch(const float *mapped_src, float *dst, size_t n, void *stream);
#ifdef __cplusplus
}
#endif
