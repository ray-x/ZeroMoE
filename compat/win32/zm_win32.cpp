// Implementation of zm_win32.h. See that header for the contract.
#include "zm_win32.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <direct.h>
#include <intrin.h>

#include <cerrno>
#include <cstdio>
#include <io.h>
#include <malloc.h>
#include <map>
#include <mutex>
#include <string>

namespace {

int errno_from_win32(DWORD e) {
  switch (e) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND: return ENOENT;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION: return EACCES;
    case ERROR_LOCK_VIOLATION: return EWOULDBLOCK;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS: return EEXIST;
    case ERROR_INVALID_HANDLE: return EBADF;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
    case ERROR_COMMITMENT_LIMIT: return ENOMEM;
    case ERROR_DISK_FULL: return ENOSPC;
    case ERROR_INVALID_PARAMETER: return EINVAL;
    default: return EIO;
  }
}

int fail(DWORD e = GetLastError()) {
  errno = errno_from_win32(e);
  return -1;
}

std::wstring wide(const char *path) {
  // Paths reach us as UTF-8 (TOML, manifest-enabled argv) or in the active code page.
  UINT cp = CP_UTF8;
  int n = MultiByteToWideChar(cp, MB_ERR_INVALID_CHARS, path, -1, nullptr, 0);
  if (n == 0) {
    cp = CP_ACP;
    n = MultiByteToWideChar(cp, 0, path, -1, nullptr, 0);
  }
  std::wstring w(n > 0 ? static_cast<size_t>(n) : 1, L'\0');
  if (n > 0) MultiByteToWideChar(cp, 0, path, -1, w.data(), n);
  w.resize(wcslen(w.c_str()));
  return w;
}

HANDLE handle_of(int fd) { return fd < 0 ? INVALID_HANDLE_VALUE : reinterpret_cast<HANDLE>(_get_osfhandle(fd)); }

constexpr DWORD kMaxChunk = 1u << 30;  // ReadFile/WriteFile take a DWORD; keep it a multiple of any sector size

OVERLAPPED at(off_t off) {
  OVERLAPPED o{};
  o.Offset = static_cast<DWORD>(static_cast<std::uint64_t>(off));
  o.OffsetHigh = static_cast<DWORD>(static_cast<std::uint64_t>(off) >> 32);
  return o;
}

double seconds(const FILETIME &f) {
  return static_cast<double>((static_cast<std::uint64_t>(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-7;
}

// munmap() needs to know how a region was created.
struct Region { bool file; bool reserve_only; std::size_t len; };
std::mutex g_regions_mu;
std::map<char *, Region> g_regions;

// Is addr inside a MAP_NORESERVE region?
bool reserve_only(void *addr) {
  std::lock_guard<std::mutex> g(g_regions_mu);
  auto it = g_regions.upper_bound(static_cast<char *>(addr));
  if (it == g_regions.begin()) return false;
  --it;
  return it->second.reserve_only && static_cast<char *>(addr) < it->first + it->second.len;
}

DWORD granularity() {
  static const DWORD g = [] { SYSTEM_INFO s; GetSystemInfo(&s); return s.dwAllocationGranularity; }();
  return g;
}

}  // namespace

int open(const char *path, int flags, int) {
  DWORD access = GENERIC_READ;
  if (flags & O_WRONLY) access = GENERIC_WRITE;
  if (flags & O_RDWR) access = GENERIC_READ | GENERIC_WRITE;
  DWORD disposition = OPEN_EXISTING;
  if (flags & O_CREAT) disposition = (flags & O_EXCL) ? CREATE_NEW : (flags & O_TRUNC) ? CREATE_ALWAYS : OPEN_ALWAYS;
  else if (flags & O_TRUNC) disposition = TRUNCATE_EXISTING;
  const DWORD attrs = FILE_ATTRIBUTE_NORMAL | ((flags & O_DIRECT) ? FILE_FLAG_NO_BUFFERING : 0u);
  HANDLE h = CreateFileW(wide(path).c_str(), access, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         disposition, attrs, nullptr);
  if (h == INVALID_HANDLE_VALUE) return fail();
  const int crt = _O_BINARY | _O_NOINHERIT | ((flags & O_APPEND) ? _O_APPEND : 0) |
                  ((flags & O_RDWR) ? _O_RDWR : (flags & O_WRONLY) ? _O_WRONLY : _O_RDONLY);
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), crt);
  if (fd < 0) { CloseHandle(h); errno = EMFILE; }
  return fd;
}

int close(int fd) { return _close(fd); }

ssize_t read(int fd, void *buf, std::size_t n) {
  return _read(fd, buf, static_cast<unsigned>(n > kMaxChunk ? kMaxChunk : n));
}

ssize_t write(int fd, const void *buf, std::size_t n) {
  return _write(fd, buf, static_cast<unsigned>(n > kMaxChunk ? kMaxChunk : n));
}

ssize_t pread(int fd, void *buf, std::size_t n, off_t off) {
  HANDLE h = handle_of(fd);
  if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
  std::size_t done = 0;
  while (done < n) {
    OVERLAPPED o = at(off + static_cast<off_t>(done));
    DWORD got = 0;
    const DWORD want = static_cast<DWORD>(n - done > kMaxChunk ? kMaxChunk : n - done);
    if (!ReadFile(h, static_cast<char *>(buf) + done, want, &got, &o)) {
      const DWORD e = GetLastError();
      if (e == ERROR_HANDLE_EOF) break;
      return done ? static_cast<ssize_t>(done) : fail(e);
    }
    done += got;
    if (got < want) break;
  }
  return static_cast<ssize_t>(done);
}

ssize_t pwrite(int fd, const void *buf, std::size_t n, off_t off) {
  HANDLE h = handle_of(fd);
  if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
  std::size_t done = 0;
  while (done < n) {
    OVERLAPPED o = at(off + static_cast<off_t>(done));
    DWORD put = 0;
    const DWORD want = static_cast<DWORD>(n - done > kMaxChunk ? kMaxChunk : n - done);
    if (!WriteFile(h, static_cast<const char *>(buf) + done, want, &put, &o)) return done ? static_cast<ssize_t>(done) : fail();
    done += put;
    if (put < want) break;
  }
  return static_cast<ssize_t>(done);
}

ssize_t preadv(int fd, const struct iovec *iov, int n, off_t off) {
  ssize_t total = 0;
  for (int i = 0; i < n; ++i) {
    const ssize_t r = pread(fd, iov[i].iov_base, iov[i].iov_len, off + total);
    if (r < 0) return total ? total : -1;
    total += r;
    if (static_cast<std::size_t>(r) < iov[i].iov_len) break;
  }
  return total;
}

int fsync(int fd) { return _commit(fd); }

int ftruncate(int fd, off_t len) {
  const errno_t e = _chsize_s(fd, len);
  if (e == 0) return 0;
  errno = e;
  return -1;
}

int unlink(const char *path) { return DeleteFileW(wide(path).c_str()) ? 0 : fail(); }

int usleep(unsigned usec) {
  // Sleep() has millisecond resolution at best; short waits yield instead of overshooting by 10x.
  if (usec < 1000) SwitchToThread();
  else Sleep((usec + 999) / 1000);
  return 0;
}

long sysconf(int name) {
  SYSTEM_INFO s;
  switch (name) {
    case _SC_PAGESIZE: GetSystemInfo(&s); return static_cast<long>(s.dwPageSize);
    case _SC_CLK_TCK: return 100;
    case _SC_NPROCESSORS_ONLN: return static_cast<long>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
    case _SC_PHYS_PAGES:
    case _SC_AVPHYS_PAGES: {
      zm_win32_memory m;
      if (!zm_win32_query_memory(&m)) return -1;
      GetSystemInfo(&s);
      return static_cast<long>((name == _SC_PHYS_PAGES ? m.total_bytes : m.available_bytes) / s.dwPageSize);
    }
    default: errno = EINVAL; return -1;
  }
}

int posix_memalign(void **out, std::size_t alignment, std::size_t size) {
  if (alignment < sizeof(void *) || (alignment & (alignment - 1))) return EINVAL;
  void *p = _aligned_malloc(size ? size : 1, alignment);
  if (!p) return ENOMEM;
  *out = p;
  return 0;
}

int setenv(const char *name, const char *value, int overwrite) {
  if (!overwrite && std::getenv(name)) return 0;
  return _putenv_s(name, value) == 0 ? 0 : -1;
}

int unsetenv(const char *name) { return _putenv_s(name, "") == 0 ? 0 : -1; }

char *mkdtemp(char *path_template) {
  if (_mktemp_s(path_template, std::strlen(path_template) + 1) != 0) return nullptr;
  return _mkdir(path_template) == 0 ? path_template : nullptr;
}

int stat(const char *path, struct stat *st) {
  struct _stat64 s;
  if (_wstat64(wide(path).c_str(), &s) != 0) return -1;
  *st = {s.st_size, s.st_mode, s.st_mtime};
  return 0;
}

int fstat(int fd, struct stat *st) {
  struct _stat64 s;
  if (_fstat64(fd, &s) != 0) return -1;
  *st = {s.st_size, s.st_mode, s.st_mtime};
  return 0;
}

void *mmap(void *addr, std::size_t len, int prot, int flags, int fd, off_t off) {
  if (addr || len == 0) { errno = EINVAL; return MAP_FAILED; }
  void *p = nullptr;
  const bool file = !(flags & MAP_ANONYMOUS);
  if (file) {
    if ((prot & PROT_WRITE) || off % granularity() != 0) { errno = EINVAL; return MAP_FAILED; }
    HANDLE h = handle_of(fd);
    if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return MAP_FAILED; }
    HANDLE m = CreateFileMappingW(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { fail(); return MAP_FAILED; }
    const auto o = static_cast<std::uint64_t>(off);
    p = MapViewOfFile(m, FILE_MAP_READ, static_cast<DWORD>(o >> 32), static_cast<DWORD>(o), len);
    const DWORD e = GetLastError();
    CloseHandle(m);  // the view keeps the section alive
    if (!p) { fail(e); return MAP_FAILED; }
  } else {
    p = VirtualAlloc(nullptr, len, MEM_RESERVE | ((flags & MAP_NORESERVE) ? 0u : MEM_COMMIT), PAGE_READWRITE);
    if (!p) { fail(); return MAP_FAILED; }
  }
  std::lock_guard<std::mutex> g(g_regions_mu);
  g_regions[static_cast<char *>(p)] = {file, !file && (flags & MAP_NORESERVE), len};
  return p;
}

bool zm_win32_commit(void *addr, std::size_t len) { return VirtualAlloc(addr, len, MEM_COMMIT, PAGE_READWRITE) != nullptr; }

int munmap(void *addr, std::size_t) {
  bool file = false;
  {
    std::lock_guard<std::mutex> g(g_regions_mu);
    const auto it = g_regions.find(static_cast<char *>(addr));
    if (it == g_regions.end()) { errno = EINVAL; return -1; }
    file = it->second.file;
    g_regions.erase(it);
  }
  return (file ? UnmapViewOfFile(addr) : VirtualFree(addr, 0, MEM_RELEASE)) ? 0 : fail();
}

int madvise(void *addr, std::size_t len, int advice) {
  if (advice == MADV_WILLNEED) {
    WIN32_MEMORY_RANGE_ENTRY r{addr, len};
    return PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) ? 0 : fail();
  }
  if (advice == MADV_DONTNEED) {
    // Anonymous memory must read as zeros afterwards; file views only drop out of the working set.
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(addr, &mbi, sizeof(mbi))) return fail();
    if (mbi.Type != MEM_PRIVATE) { VirtualUnlock(addr, len); return 0; }
    if (!VirtualFree(addr, len, MEM_DECOMMIT)) return fail();
    return reserve_only(addr) || VirtualAlloc(addr, len, MEM_COMMIT, PAGE_READWRITE) ? 0 : fail();
  }
  return 0;
}

int mincore(void *addr, std::size_t len, unsigned char *vec) {
  const std::size_t page = 4096;
  for (std::size_t i = 0; i * page < len; ++i) {
    PSAPI_WORKING_SET_EX_INFORMATION w{};
    w.VirtualAddress = static_cast<char *>(addr) + i * page;
    if (!QueryWorkingSetEx(GetCurrentProcess(), &w, sizeof(w))) return fail();
    vec[i] = w.VirtualAttributes.Valid ? 1 : 0;
  }
  return 0;
}

int mlock(const void *addr, std::size_t len) { return VirtualLock(const_cast<void *>(addr), len) ? 0 : fail(); }
int munlock(const void *addr, std::size_t len) { return VirtualUnlock(const_cast<void *>(addr), len) ? 0 : fail(); }

int flock(int fd, int op) {
  HANDLE h = handle_of(fd);
  if (h == INVALID_HANDLE_VALUE) { errno = EBADF; return -1; }
  OVERLAPPED o{};
  if (op & LOCK_UN) return UnlockFileEx(h, 0, MAXDWORD, MAXDWORD, &o) ? 0 : fail();
  const DWORD flags = ((op & LOCK_EX) ? LOCKFILE_EXCLUSIVE_LOCK : 0u) | ((op & LOCK_NB) ? LOCKFILE_FAIL_IMMEDIATELY : 0u);
  return LockFileEx(h, flags, 0, MAXDWORD, MAXDWORD, &o) ? 0 : fail();
}

int clock_gettime(int clock, struct timespec *ts) {
  double s = 0;
  FILETIME created, exited, kernel, user;
  switch (clock) {
    case CLOCK_REALTIME: return timespec_get(ts, TIME_UTC) == TIME_UTC ? 0 : -1;
    case CLOCK_MONOTONIC: {
      LARGE_INTEGER f, c;
      QueryPerformanceFrequency(&f);
      QueryPerformanceCounter(&c);
      ts->tv_sec = c.QuadPart / f.QuadPart;
      ts->tv_nsec = static_cast<long>((c.QuadPart % f.QuadPart) * 1000000000ll / f.QuadPart);
      return 0;
    }
    case CLOCK_PROCESS_CPUTIME_ID:
      if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return fail();
      break;
    case CLOCK_THREAD_CPUTIME_ID:
      if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) return fail();
      break;
    default: errno = EINVAL; return -1;
  }
  s = seconds(kernel) + seconds(user);
  ts->tv_sec = static_cast<std::time_t>(s);
  ts->tv_nsec = static_cast<long>((s - static_cast<double>(ts->tv_sec)) * 1e9);
  return 0;
}

int getrusage(int who, struct rusage *usage) {
  *usage = {};
  if (who != RUSAGE_SELF) return 0;  // per-thread context-switch counts are not available
  zm_win32_memory m;
  if (!zm_win32_query_memory(&m)) return -1;
  usage->ru_maxrss = static_cast<long>(m.peak_rss_bytes / 1024);
  return 0;
}

int sched_getaffinity(pid_t pid, std::size_t, cpu_set_t *set) {
  DWORD_PTR process = 0, system = 0;
  if (pid != 0) { errno = ESRCH; return -1; }
  if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system)) return fail();
  if (process == 0) { errno = EINVAL; return -1; }  // process spans several processor groups
  set->bits = process;
  return 0;
}

int sched_setaffinity(pid_t pid, std::size_t, const cpu_set_t *set) {
  if (pid != 0) { errno = ESRCH; return -1; }
  return SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(set->bits)) ? 0 : fail();
}

int sched_getcpu() { return static_cast<int>(GetCurrentProcessorNumber()); }
int sched_yield() { SwitchToThread(); return 0; }

bool zm_win32_cpu_supports(const char *feature) {
  int r[4];
  __cpuidex(r, 1, 0);
  // The OS must save the AVX-512 register state (XCR0 bits 1, 2, 5, 6, 7), otherwise the instructions fault.
  if (!(r[2] & (1 << 27)) || (_xgetbv(0) & 0xe6) != 0xe6) return false;
  __cpuidex(r, 0, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 7, 0);
  static const struct { const char *name; int reg, bit; } table[] = {
      {"avx512f", 1, 16}, {"avx512dq", 1, 17}, {"avx512cd", 1, 28}, {"avx512bw", 1, 30},
      {"avx512vl", 1, 31}, {"avx512vbmi", 2, 1}, {"avx512vnni", 2, 11}};
  for (const auto &t : table)
    if (std::strcmp(t.name, feature) == 0) return (static_cast<unsigned>(r[t.reg]) >> t.bit) & 1u;
  return false;
}

bool zm_win32_query_memory(zm_win32_memory *out) {
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof(s);
  if (!GlobalMemoryStatusEx(&s)) return false;
  PROCESS_MEMORY_COUNTERS p{};
  p.cb = sizeof(p);
  if (!GetProcessMemoryInfo(GetCurrentProcess(), &p, sizeof(p))) return false;
  // Allocations are charged against the commit limit when they are made, not when they are touched, so the usable amount
  // is the smaller of free physical memory and remaining commit.
  const std::uint64_t avail = s.ullAvailPhys < s.ullAvailPageFile ? s.ullAvailPhys : s.ullAvailPageFile;
  *out = {s.ullTotalPhys, avail, p.WorkingSetSize, p.PeakWorkingSetSize};
  return true;
}
