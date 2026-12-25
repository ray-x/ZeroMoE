// Live telemetry channel: file lifecycle, slot packing and counters, read back through a second mapping as a monitor would.
#include "live_telemetry.hpp"

#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>

using namespace zeromoe::live;

#define CHECK(x) do { if (!(x)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main() {
  const std::string path = "/tmp/zeromoe-live-test-" + std::to_string(::getpid());
  std::string error;
  Channel c;
  CHECK(!c.open(Shape{}, path, error));  // no experts: stays off
  CHECK(::access(path.c_str(), F_OK) != 0);

  Shape s;
  s.n_layers = 3; s.n_experts = 5; s.topk = 2; s.topo_cap = 7;
  s.model = "m"; s.family = "f"; s.layer_bytes = {0, 11, 22}; s.gpus = {{1, "0000:BD:00.0"}};
  CHECK(c.open(s, path, error));
  struct stat st {};
  CHECK(::stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);

  const int fd = ::open(path.c_str(), O_RDONLY);
  CHECK(fd >= 0);
  const void *m = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
  ::close(fd);
  CHECK(m != MAP_FAILED);
  const auto *base = static_cast<const uint8_t *>(m);
  const auto *h = reinterpret_cast<const Header *>(base);
  CHECK(h->magic == kMagic && h->version == kVersion && h->total_bytes == uint64_t(st.st_size));
  CHECK(std::strcmp(h->gpu_bus[0], "0000:BD:00.0") == 0 && h->gpu_id[0] == 1);
  CHECK(reinterpret_cast<const uint64_t *>(base + h->off_layer_bytes)[2] == 22);

  c.begin_request(4, 100);
  CHECK(h->phase == uint32_t(Phase::Prefill) && h->prompt_tokens == 100);
  c.begin_decode(12.5);
  CHECK(h->phase == uint32_t(Phase::Decode) && h->prompt_done == 100 && h->prefill_us == 12500);
  for (uint32_t i = 0; i < kStepRing + 1; ++i) c.step(i);
  CHECK(h->steps == kStepRing + 1 && h->generated == kStepRing + 1);
  CHECK(h->step_us[0] == kStepRing * 1000 && h->step_us[1] == 1000);  // wrapped

  c.route(2, 4); c.route(2, 4); c.route(3, 0); c.route(0, 5); c.route(-1, 0);  // the last three are out of range
  CHECK(reinterpret_cast<const uint32_t *>(base + h->off_route)[2 * 5 + 4] == 2);
  CHECK(reinterpret_cast<const uint32_t *>(base + h->off_route_prefill)[0] == 0);

  const auto *graph = reinterpret_cast<const uint64_t *>(base + h->off_graph);
  c.graph_slot(1, 2, 0, 3, SlotState::Uploading, kPromoted);
  c.graph_slot(1, 1, 5, 3, SlotState::Ready);  // slot out of range
  CHECK(graph[2 * 5] == pack_slot(1, 2, 3, SlotState::Uploading, kPromoted) && h->graph_count == 15);
  CHECK((graph[2 * 5] & 0xfff) == 2 && (graph[2 * 5] >> 12 & 0xffff) == 3 && (graph[2 * 5] >> 28 & 15) == 1 &&
        (graph[2 * 5] >> 32 & 15) == 3 && (graph[2 * 5] >> 36 & 0xff) == kPromoted);
  c.graph_clear();
  CHECK(graph[2 * 5] == 0 && h->graph_count == 0);
  CHECK(pack_slot(-1, -1, -1, SlotState::Free, 0, 5'000'000) ==
        (0xfffull | 0xffffull << 12 | 15ull << 28 | 1ull << 32 | 0xfffffull << 44));

  // Tail node: two prompt chunks, a decode step, a 3-token pass of which 2 are kept, then the next step.
  const uint64_t before = h->steps;
  TailProgress tail;
  tail.arrive(c, true, 0, 8, 12, 100); tail.prefilled(c, 8, 110);
  CHECK(h->phase == uint32_t(Phase::Prefill) && h->prompt_tokens == 12 && h->prompt_done == 8);
  tail.arrive(c, true, 8, 4, 12, 120); tail.prefilled(c, 12, 130);
  tail.arrive(c, false, 12, 1, 0, 140);
  CHECK(h->phase == uint32_t(Phase::Decode) && h->prefill_us == 30000 && h->steps == before);
  tail.arrive(c, false, 13, 3, 0, 150);
  CHECK(h->steps == before + 1 && h->step_us[before % kStepRing] == 10000);
  tail.arrive(c, false, 15, 1, 0, 170);
  CHECK(h->steps == before + 3 && h->step_us[(before + 2) % kStepRing] == 10000 && h->generated == 3);

  c.close();
  CHECK(h->phase == uint32_t(Phase::Stopping));  // a reader that still maps the file sees the shutdown
  CHECK(::access(path.c_str(), F_OK) != 0);
  std::printf("live telemetry: ok\n");
  return 0;
}
