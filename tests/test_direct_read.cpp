// pread_bounce (memory/offload_store.hpp): unaligned ranges read through O_DIRECT must equal the
// file's bytes.
#include "offload_store.hpp"

#include <cstdio>
#include <random>

int main() {
  char path[] = "./direct_read_XXXXXX";  // the build directory: tmpfs may refuse O_DIRECT
  const int fd = ::mkstemp(path);
  if (fd < 0) return 1;
  std::mt19937 rng(7);
  std::vector<unsigned char> file(3 * 1024 * 1024 + 123);
  for (auto &b : file) b = static_cast<unsigned char>(rng());
  bool ok = ::write(fd, file.data(), file.size()) == static_cast<ssize_t>(file.size()) &&
            ::fsync(fd) == 0;
  const int direct = ::open(path, O_RDONLY | O_DIRECT);
  int checked = 0;
  if (ok && direct >= 0) {
    std::vector<unsigned char> out(file.size() + 4096);
    const auto check = [&](size_t off, size_t len) {
      std::fill(out.begin(), out.end(), 0);
      ok = ok &&
           zeromoe::offload::detail::pread_bounce(direct, out.data() + 1, len,
                                                  static_cast<off_t>(off)) &&
           std::equal(file.begin() + static_cast<long>(off),
                      file.begin() + static_cast<long>(off + len), out.begin() + 1) &&
           out[0] == 0 && out[len + 1] == 0;
      ++checked;
    };
    check(0, 4096);
    check(1, 1);
    check(4095, 2);
    check(4096, 8192);
    check(0, file.size());
    check(file.size() - 5, 5);
    for (int i = 0; i < 200; ++i) {
      const size_t off = rng() % (file.size() - 1);
      check(off, 1 + rng() % (file.size() - off));
    }
    // past the end, and without a descriptor
    ok = ok &&
         !zeromoe::offload::detail::pread_bounce(direct, out.data(), 10,
                                                 static_cast<off_t>(file.size() - 5)) &&
         !zeromoe::offload::detail::pread_bounce(-1, out.data(), 10, 0);
    ::close(direct);
  }
  ::close(fd);
  ::unlink(path);
  std::printf("direct_read: %d ranges, %s\n", checked, ok ? "ok" : "FAILED");
  return ok ? 0 : 1;
}
