// POSIX subset for the Windows build (clang-cl, MSVC ABI). Force-included into every ZeroMoE C++ source there; nothing on
// Linux or macOS sees this directory.
//
// The UCRT declares its own open/stat/off_t unless __STDC__ is set. Its off_t and st_size are 32-bit, which would truncate
// every offset beyond 2 GiB in a model shard, and its open() defaults to text mode. So the UCRT headers that carry those
// names are included first with __STDC__ defined, and 64-bit, always-binary versions are declared below.
//
// windows.h is deliberately not included here (min/max/ERROR macros); only zm_win32.cpp uses it.
#pragma once

#ifndef __STDC__
#define __STDC__ 1
#define ZM_WIN32_STDC
#endif
#include <corecrt.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef ZM_WIN32_STDC
#undef __STDC__
#undef ZM_WIN32_STDC
#endif

#ifndef alloca
#define alloca _alloca
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

using ssize_t = std::int64_t;
using off_t = std::int64_t;
using pid_t = int;
using mode_t = int;

// ---- fcntl.h / unistd.h --------------------------------------------------------------------------------------------
#define O_RDONLY 0x0000
#define O_WRONLY 0x0001
#define O_RDWR 0x0002
#define O_APPEND 0x0008
#define O_CREAT 0x0100
#define O_TRUNC 0x0200
#define O_EXCL 0x0400
#define O_CLOEXEC 0x0080        // every descriptor is opened non-inheritable
#define O_DIRECT 0x10000000     // FILE_FLAG_NO_BUFFERING: same alignment rules as Linux
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2

int open(const char *path, int flags, int mode = 0);
int close(int fd);
ssize_t read(int fd, void *buf, std::size_t n);
ssize_t write(int fd, const void *buf, std::size_t n);
ssize_t pread(int fd, void *buf, std::size_t n, off_t off);
ssize_t pwrite(int fd, const void *buf, std::size_t n, off_t off);
int fsync(int fd);
int ftruncate(int fd, off_t len);
int unlink(const char *path);
int usleep(unsigned usec);
inline pid_t getpid() { return _getpid(); }
inline std::FILE *popen(const char *cmd, const char *mode) { return _popen(cmd, mode); }
inline int pclose(std::FILE *f) { return _pclose(f); }

#define _SC_PAGESIZE 1
#define _SC_CLK_TCK 2
#define _SC_PHYS_PAGES 3
#define _SC_AVPHYS_PAGES 4
#define _SC_NPROCESSORS_ONLN 5
long sysconf(int name);

#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
inline int posix_fadvise(int, off_t, off_t, int) { return 0; }  // no per-range page-cache hint on Windows

// ---- stdlib.h ------------------------------------------------------------------------------------------------------
// Memory from posix_memalign must be released with zm_aligned_free (core/aligned_free.hpp), never with free().
inline int fseeko(std::FILE *f, off_t off, int whence) { return _fseeki64(f, off, whence); }
inline off_t ftello(std::FILE *f) { return _ftelli64(f); }
int posix_memalign(void **out, std::size_t alignment, std::size_t size);
int setenv(const char *name, const char *value, int overwrite);
int unsetenv(const char *name);

char *mkdtemp(char *path_template);

// ---- sys/stat.h ----------------------------------------------------------------------------------------------------
struct stat {
  off_t st_size;
  int st_mode;
  std::time_t st_mtime;
};
int stat(const char *path, struct stat *st);
int fstat(int fd, struct stat *st);

// ---- sys/uio.h -----------------------------------------------------------------------------------------------------
struct iovec {
  void *iov_base;
  std::size_t iov_len;
};
ssize_t preadv(int fd, const struct iovec *iov, int n, off_t off);

// ---- sys/mman.h ----------------------------------------------------------------------------------------------------
#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_SHARED 1
#define MAP_PRIVATE 2
#define MAP_ANONYMOUS 0x20
#define MAP_NORESERVE 0x4000
#define MAP_FAILED (reinterpret_cast<void *>(-1))
#define MADV_NORMAL 0
#define MADV_RANDOM 1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED 3
#define MADV_DONTNEED 4
#define MADV_NOHUGEPAGE 15
// Read-only file views and private anonymous memory (MAP_NORESERVE: address space only, see zm_win32_commit); other combinations fail with EINVAL.
void *mmap(void *addr, std::size_t len, int prot, int flags, int fd, off_t off);
// Commits pages of a MAP_NORESERVE region, which mmap() only reserves (and MADV_DONTNEED releases again).
bool zm_win32_commit(void *addr, std::size_t len);
int munmap(void *addr, std::size_t len);
int madvise(void *addr, std::size_t len, int advice);
int mincore(void *addr, std::size_t len, unsigned char *vec);
int mlock(const void *addr, std::size_t len);
int munlock(const void *addr, std::size_t len);

// ---- sys/file.h ----------------------------------------------------------------------------------------------------
#define LOCK_SH 1
#define LOCK_EX 2
#define LOCK_NB 4
#define LOCK_UN 8
int flock(int fd, int op);

// ---- time.h / sys/resource.h ---------------------------------------------------------------------------------------
#define CLOCK_REALTIME 0
#define CLOCK_MONOTONIC 1
#define CLOCK_PROCESS_CPUTIME_ID 2
#define CLOCK_THREAD_CPUTIME_ID 3
int clock_gettime(int clock, struct timespec *ts);
inline struct tm *localtime_r(const std::time_t *t, struct tm *out) { return localtime_s(out, t) == 0 ? out : nullptr; }

struct timeval;
struct rusage {
  long ru_maxrss;  // KiB, as on Linux
  long ru_minflt, ru_majflt;
  long ru_nvcsw, ru_nivcsw;
};
#define RUSAGE_SELF 0
#define RUSAGE_THREAD 1
int getrusage(int who, struct rusage *usage);

// ---- sched.h -------------------------------------------------------------------------------------------------------
// One processor group (64 logical CPUs), which is what a process is scheduled on by default.
#define CPU_SETSIZE 64
struct cpu_set_t {
  std::uint64_t bits;
};
#define CPU_ZERO(s) ((s)->bits = 0)
#define CPU_SET(c, s) ((s)->bits |= std::uint64_t{1} << (c))
#define CPU_CLR(c, s) ((s)->bits &= ~(std::uint64_t{1} << (c)))
#define CPU_ISSET(c, s) (((s)->bits >> (c)) & 1u)
#define CPU_COUNT(s) (__builtin_popcountll((s)->bits))
#define CPU_EQUAL(a, b) ((a)->bits == (b)->bits)
int sched_getaffinity(pid_t pid, std::size_t size, cpu_set_t *set);        // pid 0 only
int sched_setaffinity(pid_t pid, std::size_t size, const cpu_set_t *set);  // pid 0 = calling thread
int sched_getcpu();
int sched_yield();

// ---- CPU features --------------------------------------------------------------------------------------------------
// The builtins need compiler-rt, which link.exe is not given. Understands the names ZeroMoE asks for; others read as absent.
bool zm_win32_cpu_supports(const char *feature);
#define __builtin_cpu_init() ((void)0)
#define __builtin_cpu_supports(feature) zm_win32_cpu_supports(feature)

// ---- host facts read from /proc on Linux (core/host_meminfo.hpp) ---------------------------------------------------
struct zm_win32_memory {
  std::uint64_t total_bytes, available_bytes, rss_bytes, peak_rss_bytes;
};
bool zm_win32_query_memory(zm_win32_memory *out);
