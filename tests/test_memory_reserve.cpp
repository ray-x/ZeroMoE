#include "memory_reserve.hpp"
#include <cmath>
#include <cstdio>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

int main() {
  using zeromoe::parse_memory_reserve;
  auto a = parse_memory_reserve("12");
  CHECK(a && !a->percent && a->value == 12.0);
  auto b = parse_memory_reserve(" 12GiB ");
  CHECK(b && !b->percent && b->value == 12.0);
  auto c = parse_memory_reserve("2.5 gb");
  CHECK(c && !c->percent && c->value == 2.5);
  auto d = parse_memory_reserve("10%");
  CHECK(d && d->percent && d->value == 10.0);
  auto e = parse_memory_reserve("10 %");
  CHECK(e && e->percent && e->value == 10.0);
  auto f = parse_memory_reserve("0");
  CHECK(f && f->value == 0.0);
  for (const char *bad : {"", "  ", "%", "GiB", "abc", "-1", "-5%", "12 TiB", "10%%", "90%", "120%", "nan", "inf", "1 2"})
    CHECK(!parse_memory_reserve(bad));
  CHECK(zeromoe::reserve_gib(*d, 125.0) == 12.5);
  CHECK(zeromoe::reserve_gib(*b, 125.0) == 12.0);
  CHECK(zeromoe::describe_reserve(*d, 125.0).find("12.5 GiB") != std::string::npos);
  CHECK(std::abs(zeromoe::reserve_gb_for_device(*d, 24.0) - 2.4) < 1e-9);     // 10% of a 24 GB card
  CHECK(std::abs(zeromoe::reserve_gb_for_device(*b, 24.0) - 12.0 * 1.073741824) < 1e-9);  // 12 GiB in decimal GB
  CHECK(zeromoe::reserve_gb_for_device(*f, 24.0) > 0.0);                     // "0" must not read as "unset"
  CHECK(zeromoe::host_ram_reserve_gib_override() < 0.0);  // unset by default
  CHECK(zeromoe::system_mem_total_gib() >= 0.0);
  std::printf(failures ? "memory_reserve: %d failure(s)\n" : "memory_reserve: ok\n", failures);
  return failures ? 1 : 0;
}
