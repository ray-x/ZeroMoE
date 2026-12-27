// memory_guard.hpp -- background host-memory watchdog.
//
// WHY THIS EXISTS (all observed on real hardware 2026-09-04/05):
//   * host_ram_gb=96 on GLM while the page cache still held another model:
//     `posix_memalign(11.30MB)` took 1893 ms, 53 times. CPU pegged at 100%,
//     GPUs idle, prefill never finished. Nothing in the engine said "you are
//     out of memory" -- it just got slower until it died.
//   * host_ram_gb=120 historically caused 989K major faults/request.
//   * zram is the only swap here and quantized weights compress at 1.000x,
//     so this machine degrades off a CLIFF rather than a slope -- by the time
//     throughput visibly drops, it is already thrashing.
//
// Two jobs, deliberately separated:
//   1. WARN early (warn_limit_mb) so a run that is heading for trouble
//      says so in the log while it is still healthy.
//   2. STOP growing (graph_mem_guard_floor_mb, 10 GiB unless set) before the allocator starts taking
//      seconds per call. Refusing an allocation is a bounded, recoverable
//      cost -- the RAM tier simply re-reads that expert later. Thrashing is
//      not: it takes the whole run down and produces no result at all.
//
// MemAvailable (not MemFree) is the right signal: MemFree excludes reclaimable
// page cache and reads near-zero on a healthy machine, so gating on it would
// fire constantly. MemAvailable is the kernel's own estimate of what can be
// handed out without swapping.

#pragma once
#include "host_meminfo.hpp"
#include "graph_config.hpp"
#include "graph_settings_global.hpp"

#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include "logger.hpp"
// Deliberately does NOT include perf_timer.hpp: that header includes this one
// (for the shutdown report), and the cycle only survives on #pragma once.

// VRAM headroom check for DYNAMIC (grow-at-runtime) device buffers.
//
// NOTE ON llama.cpp's 0.9: that fraction is applied at MODEL LOAD to decide
// how many layers to offload. Applying the same fraction-of-TOTAL per dynamic
// allocation does not work in this engine and was measured making things 2.6x
// SLOWER (14.97 -> 5.79 tok/s): ZeroMoE deliberately fills VRAM -- the
// expert cache alone (moe_cache_gb) sits at ~23.7 of 24 GB by design -- so a
// 90%-of-total test reads "already over budget" and refuses EVERY dynamic
// allocation forever (11,632 refusals in one run), permanently disabling the
// BF16 / attention / GDN fast paths.
//
// What actually matters for these buffers is FREE headroom: keep a reserve so
// CUDA contexts, cuBLAS workspaces and driver staging -- none of which go
// through our budgets -- always have room. Hence a floor on remaining free
// memory rather than a ceiling on used memory.
inline bool vram_has_headroom(size_t bytes, size_t vfree, size_t vtotal,
                              size_t reserve_bytes) {
    (void)vtotal;
    if (vfree == 0) return true;              // unknown -- do not block
    return bytes + reserve_bytes <= vfree;
}

// Pure arithmetic used by the admission ledger and its component tests.  Keep
// this separate from /proc/meminfo so a test can prove the important boundary
// cases without depending on the machine's current free memory.
inline bool host_budget_allows(size_t budget, size_t current, size_t bytes,
                               size_t watermark_bytes = 0) {
    if (budget == 0) return true;
    if (current > budget || bytes > budget - current) return false;
    return watermark_bytes <= budget - current - bytes;
}

// Physical-memory admission must also count reservations that have not
// faulted pages in yet. posix_memalign is lazy, so MemAvailable can remain
// unchanged while several worker threads reserve large DDR slabs. Compare
// both the live kernel estimate and the startup snapshot minus every live
// reservation; the smaller remaining headroom is authoritative.
inline bool physical_host_budget_allows(size_t startup_available,
                                        size_t live_available,
                                        size_t reserved, size_t bytes,
                                        size_t stop_reserve,
                                        size_t watermark_bytes = 0) {
    if (startup_available == 0 || bytes == 0) return bytes == 0;
    if (stop_reserve > SIZE_MAX - watermark_bytes) return false;
    const size_t reserve = stop_reserve + watermark_bytes;
    if (reserved >= startup_available ||
        reserve >= startup_available - reserved ||
        bytes > startup_available - reserved - reserve)
        return false;
    if (live_available <= reserve || bytes > live_available - reserve)
        return false;
    return true;
}

// MemAvailable can remain high while the kernel is moving anonymous pages to
// swap to make room for file cache. Treat sustained reclaim as pressure too.
inline bool memory_reclaim_pressure_should_block(double mem_available_gib,
                                                 double psi_full_avg10_pct,
                                                 double psi_some_avg10_pct,
                                                 double swapout_mib_per_sec,
                                                 double swapout_limit_mib_per_sec = 64.0) {
  constexpr double kFullPressurePct = 4.0;
  constexpr double kFullPressureMemGiB = 32.0;
  constexpr double kSomePressurePct = 20.0;
  constexpr double kSomePressureMemGiB = 48.0;
  return swapout_mib_per_sec >= swapout_limit_mib_per_sec ||
         (psi_full_avg10_pct >= kFullPressurePct &&
          mem_available_gib < kFullPressureMemGiB) ||
         (psi_some_avg10_pct >= kSomePressurePct &&
          mem_available_gib < kSomePressureMemGiB);
}

class MemoryGuard {
public:
    static constexpr long kMinimumHostReserveMiB = 10 * 1024;
    static constexpr long effective_stop_limit_mb(long requested_mb) {
        return requested_mb < kMinimumHostReserveMiB
            ? kMinimumHostReserveMiB : requested_mb;
    }
  static constexpr long resolve_stop_limit_mb(long requested_mb,
                                               long graph_override_mb) {
    const long default_floor = effective_stop_limit_mb(requested_mb);
    return graph_override_mb >=
                   zeromoe::graphsettings::kMinimumConfigurableMemGuardFloorMiB
        ? graph_override_mb : default_floor;
  }
    // `host_ram_gb` is the process-wide host-memory ceiling, not merely a
    // suggestion for the RAM expert cache. Resident tensors, KV/state, RAM
    // slabs, graph source, and MTP scratch all share this ledger. A value of
    // zero preserves the historical auto-detect behavior.
    static void configure_host_budget(size_t bytes) {
        host_budget_bytes_.store(bytes, std::memory_order_relaxed);
        const long available_mb = read_available_mb();
        const size_t available_bytes = available_mb > 0
            ? static_cast<size_t>(available_mb) * 1024ull * 1024ull : 0;
        startup_available_bytes_.store(available_bytes,
                                       std::memory_order_relaxed);
        LOG_STREAM_INFO() << "[MEM-GUARD] host allocation budget: "
                          << (bytes ? (double)bytes / 1e9 : 0.0)
                          << (bytes ? " GB (hard process cap)"
                                    : " (auto; no explicit process cap)")
                          << "; startup MemAvailable: "
                          << (available_bytes ? (double)available_bytes / 1e9 : 0.0)
                          << " GB\n";
    }

    static size_t host_budget_bytes() {
        return host_budget_bytes_.load(std::memory_order_relaxed);
    }

    static size_t reserved_host_bytes() {
        return reserved_bytes_.load(std::memory_order_relaxed);
    }

    // Reads /proc/meminfo MemAvailable in MB. Returns -1 if unreadable (in
    // which case the guard disables itself rather than guessing).
    static long read_available_mb() {
        const std::string info = host_meminfo_text();
        const char* line = std::strstr(info.c_str(), "MemAvailable:");
        const long long kb = line ? std::strtoll(line + 13, nullptr, 10) : -1;
        return kb < 0 ? -1 : static_cast<long>(kb / 1024);
    }

    // The first warning comes with half as much again still free as the limit that stops allocations.
    static constexpr long warn_limit_mb(long stop_mb) { return stop_mb * 3 / 2; }

    void start(int poll_ms, double swapout_limit_mib_per_sec = 64.0) {
        if (running_.load()) return;
    // Explicit graph setting can lower the default floor, but only to the
    // supported 4.5 GiB minimum. The config parser enforces the same bound.
    stop_mb_ = resolve_stop_limit_mb(
        stop_mb_,
        zeromoe::graphsettings::active_settings().tun.mem_guard_floor_mb.value);
        warn_mb_ = warn_limit_mb(stop_mb_);
        poll_ms_ = poll_ms > 0 ? poll_ms : 500;
        swapout_limit_mib_per_sec_ = swapout_limit_mib_per_sec;
        stop_limit_mb_.store(stop_mb_, std::memory_order_relaxed);
        if (read_available_mb() < 0) {
            LOG_WARN("[MEM-GUARD] /proc/meminfo unreadable -- guard disabled\n");
            return;
        }
        running_.store(true);
        thread_ = std::thread([this] { loop(); });
        LOG_STREAM_INFO() << "[MEM-GUARD] started: warn below " << warn_mb_
                          << " MB, STOP allocating below " << stop_mb_
                          << " MB, sustained swap-out block at "
                          << swapout_limit_mib_per_sec_ << " MiB/s, polling every "
                          << poll_ms_ << " ms\n";
    }

    void stop() {
        if (!running_.exchange(false)) return;
        if (thread_.joinable()) thread_.join();
    }
    ~MemoryGuard() { stop(); }

    // Hot-path check. Any code about to grow host memory calls this first.
    // Deliberately a plain relaxed atomic read: this sits in the RAM tier's
    // allocation path, and the cost of being one poll interval stale is far
    // lower than the cost of synchronising.
    static bool allocation_blocked() {
        return blocked_.load(std::memory_order_relaxed);
    }

    // Synchronous, size-aware admission check for a new host allocation.
    // The background flag is only a low-latency early signal; a large
    // allocation must also account for its own bytes because the watchdog
    // may be one poll interval behind MemAvailable.
    static bool allocation_allowed(size_t bytes,
                                   size_t watermark_bytes = 0) {
        if (bytes == 0) return true;
        if (allocation_blocked()) return false;
        const size_t budget = host_budget_bytes();
        if (budget > 0) {
            const size_t current = reserved_host_bytes();
            if (!host_budget_allows(budget, current, bytes,
                                    watermark_bytes))
                return false;
        }
        const long available_mb = read_available_mb();
        if (available_mb < 0) return false;
        const size_t available = static_cast<size_t>(available_mb) * 1024ull * 1024ull;
        const long stop_mb = stop_limit_mb_.load(std::memory_order_relaxed);
        const size_t reserve = stop_mb > 0
                                   ? static_cast<size_t>(stop_mb) * 1024ull * 1024ull
                                   : 0;
        return physical_host_budget_allows(
            startup_available_bytes_.load(std::memory_order_relaxed),
            available, reserved_host_bytes(), bytes, reserve, watermark_bytes);
    }

    // Reserve host bytes for allocations that remain live. This is used by
    // graph-owned buffers, whose allocations are outside the RAM slab
    // allocator. It closes the race where several source allocations each
    // pass an independent MemAvailable check and collectively cross the
    // safety margin. `watermark_bytes` is an additional one-time safety
    // margin for allocations that are not part of the reservation (GGML
    // contexts, I/O fluctuation, and transient buffers).
    static bool try_reserve_host_bytes(size_t bytes,
                                       size_t watermark_bytes = 0) {
        if (bytes == 0) return true;
        if (!allocation_allowed(bytes, watermark_bytes)) return false;
        const long stop_mb = stop_limit_mb_.load(std::memory_order_relaxed);
        const size_t stop_reserve = stop_mb > 0
                                        ? static_cast<size_t>(stop_mb) * 1024ull * 1024ull
                                        : 0;
        size_t current = reserved_bytes_.load(std::memory_order_relaxed);
        for (;;) {
            // Re-read inside the reservation CAS loop: a competing process
            // can consume physical RAM after allocation_allowed() but before
            // this allocation is committed to the ledger.
            const long available_mb = read_available_mb();
            if (available_mb < 0) return false;
            const size_t available =
                static_cast<size_t>(available_mb) * 1024ull * 1024ull;
            const size_t startup_available =
                startup_available_bytes_.load(std::memory_order_relaxed);
            if (!physical_host_budget_allows(startup_available, available,
                                             current, bytes, stop_reserve,
                                             watermark_bytes))
                return false;
            const size_t host_budget = host_budget_bytes_.load(std::memory_order_relaxed);
            if (host_budget > 0 &&
                !host_budget_allows(host_budget, current, bytes,
                                    watermark_bytes))
                return false;
            if (reserved_bytes_.compare_exchange_weak(
                    current, current + bytes, std::memory_order_relaxed,
                    std::memory_order_relaxed))
                return true;
        }
    }

    static void release_host_bytes(size_t bytes) {
        if (!bytes) return;
        // A failed/partial initialization must never make the process-wide
        // counter wrap.  The CAS also makes release safe when graph teardown,
        // a worker, and the engine destructor overlap during error handling.
        size_t current = reserved_bytes_.load(std::memory_order_relaxed);
        for (;;) {
            if (current < bytes) {
                reserved_bytes_.store(0, std::memory_order_relaxed);
                return;
            }
            if (reserved_bytes_.compare_exchange_weak(
                    current, current - bytes, std::memory_order_relaxed,
                    std::memory_order_relaxed))
                return;
        }
    }

    static long last_available_mb() { return last_mb_.load(std::memory_order_relaxed); }
    static uint64_t block_events() { return n_block_.load(std::memory_order_relaxed); }
    static long min_seen_mb() { return min_mb_.load(std::memory_order_relaxed); }
    static long stop_limit_mb() { return stop_limit_mb_.load(std::memory_order_relaxed); }

private:
struct PressureSample {
double some_avg10_pct = -1.0;
double full_avg10_pct = -1.0;
uint64_t swapout_pages = 0;
bool swapout_valid = false;
};

static double parse_avg10(const char *line) {
const char *field = std::strstr(line, "avg10=");
if (!field) return -1.0;
field += 6;
char *end = nullptr;
const double value = std::strtod(field, &end);
return end == field ? -1.0 : value;
}

static PressureSample read_pressure_sample() {
PressureSample sample;
if (FILE *f = std::fopen("/proc/pressure/memory", "r")) {
char line[256];
while (std::fgets(line, sizeof(line), f)) {
if (std::strncmp(line, "some ", 5) == 0)
sample.some_avg10_pct = parse_avg10(line);
else if (std::strncmp(line, "full ", 5) == 0)
sample.full_avg10_pct = parse_avg10(line);
}
std::fclose(f);
}
if (FILE *f = std::fopen("/proc/vmstat", "r")) {
char line[256];
while (std::fgets(line, sizeof(line), f)) {
unsigned long long pages = 0;
if (std::sscanf(line, "pswpout %llu", &pages) == 1) {
sample.swapout_pages = static_cast<uint64_t>(pages);
sample.swapout_valid = true;
break;
}
}
std::fclose(f);
}
return sample;
}

    void loop() {
        bool was_blocked = false, was_warned = false;
int pressure_streak = 0;
PressureSample previous_pressure = read_pressure_sample();
const long page_size = std::max(1L, sysconf(_SC_PAGESIZE));
        while (running_.load()) {
            const long mb = read_available_mb();
            if (mb >= 0) {
                last_mb_.store(mb, std::memory_order_relaxed);
                long prev = min_mb_.load(std::memory_order_relaxed);
                while (mb < prev && !min_mb_.compare_exchange_weak(prev, mb)) {}

                const PressureSample pressure = read_pressure_sample();
double swapout_mib_per_sec = 0.0;
if (pressure.swapout_valid && previous_pressure.swapout_valid &&
    pressure.swapout_pages >= previous_pressure.swapout_pages) {
    const double elapsed_s =
        std::max(0.001, static_cast<double>(poll_ms_) / 1000.0);
    swapout_mib_per_sec =
        static_cast<double>(pressure.swapout_pages -
                            previous_pressure.swapout_pages) *
        static_cast<double>(page_size) / elapsed_s / (1024.0 * 1024.0);
}
const bool pressure_high = memory_reclaim_pressure_should_block(
    static_cast<double>(mb) / 1024.0, pressure.full_avg10_pct,
    pressure.some_avg10_pct, swapout_mib_per_sec,
    swapout_limit_mib_per_sec_);
pressure_streak = pressure_high ? std::min(pressure_streak + 1, 2) : 0;
const bool pressure_block = pressure_streak >= 2;
const bool block = (mb < stop_mb_) || pressure_block;
blocked_.store(block, std::memory_order_relaxed);
if (block && !was_blocked) {
    n_block_.fetch_add(1, std::memory_order_relaxed);
    LOG_ERROR("[MEM-GUARD] blocking host allocations: "
              "MemAvailable=%ld MB (floor=%ld MB), "
              "memory PSI some/full avg10=%.2f/%.2f%%, "
              "swap-out=%.1f MiB/s.\n",
              mb, stop_mb_, pressure.some_avg10_pct,
              pressure.full_avg10_pct, swapout_mib_per_sec);
} else if (!block && was_blocked) {
    LOG_STREAM_INFO() << "[MEM-GUARD] recovered: MemAvailable " << mb
                      << " MB and reclaim pressure subsided, "
                      << "allocations re-enabled\n";
}
was_blocked = block;
previous_pressure = pressure;

                if (!block && mb < warn_mb_ && !was_warned) {
                    LOG_WARN("[MEM-GUARD] MemAvailable %ld MB is below the warn threshold "
                             "%ld MB -- host_ram_gb may be too large for this model on this "
                             "machine (allocation latency rises sharply past this point)\n",
                             mb, warn_mb_);
                    was_warned = true;
                } else if (mb >= warn_mb_) {
                    was_warned = false;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms_));
        }
    }

    std::thread thread_;
    std::atomic<bool> running_{false};
    long warn_mb_ = 4096, stop_mb_ = 4096;
    int poll_ms_ = 500;
    double swapout_limit_mib_per_sec_ = 64.0;
    static inline std::atomic<bool> blocked_{false};
    static inline std::atomic<long> last_mb_{-1};
    static inline std::atomic<long> min_mb_{std::numeric_limits<long>::max()};
    static inline std::atomic<uint64_t> n_block_{0};
    static inline std::atomic<long> stop_limit_mb_{10240};
    static inline std::atomic<size_t> reserved_bytes_{0};
    static inline std::atomic<size_t> host_budget_bytes_{0};
    static inline std::atomic<size_t> startup_available_bytes_{0};
};
