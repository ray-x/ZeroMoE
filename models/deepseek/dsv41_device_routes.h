// dsv41_device_routes.h -- shared layout between the device route-map kernel and its host miss server.
#pragma once

#include <cstdint>

#define DSV41_MISS_RING_MAX 64
#define DSV41_ROUTE_MAX_POOLS 8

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

#ifdef __cplusplus
extern "C" {
#endif
bool dsv41_route_map_launch(const int32_t *ids, const float *weights, int n_routes, int topk, int layer,
                            int n_experts, const int32_t *fwd, Dsv41RouteTags tags, int n_pools,
                            Dsv41MissRing *ring_device, int32_t *seq_counter, float *out, int width, void *stream);
#ifdef __cplusplus
}
#endif
