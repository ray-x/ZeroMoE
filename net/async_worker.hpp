// async_worker.hpp -- the worker side of the session protocol as coroutines (Half-Sync/Half-Async,
// docs/design/cluster-pipeline.md, 5a). Same behavior and the same WorkerHandler as WorkerSession
// (cluster_session.hpp), without the reader thread, the item queue or the flag-ordering reasoning:
//
//   net thread (Proactor)                          engine thread (CUDA)
//   -----------------------                        ---------------------
//   reader():    frames -> checks -> Cmd ring  -->  engine_loop(): pops Cmd, calls the WorkerHandler,
//   completer(): Done ring  -> Result/Ack/Error <-- pushes Done (and wake())
//
// Both coroutines share one thread, so the session state (position, active, in-flight, pending cancel) is plain
// data: they interleave only at co_await. Only two things cross threads, each through a lock-free SPSC ring: commands
// (net -> engine) and completions (engine -> net), with step payloads received straight into slots of a fixed pool
// (no copy, no allocation). `cancel` is the one atomic the handler polls between layers.
//
// Use: spawn run() on the Proactor, run engine_loop() on the engine thread; both return when the session ends.
#pragma once

#include "async_link.hpp"
#include "cluster_session.hpp"
#include "slot_channel.hpp"

#include <array>
#include <memory>

namespace zeromoe::net {

struct AsyncWorkerOptions {
  Millis idle_timeout = kNoTimeout;      // max wait for the next frame from the master
  Millis send_timeout = Millis(10000);
  std::size_t slot_bytes = 16u << 20;    // largest step payload accepted (STEP prefix + tensors)
};

class AsyncWorkerSession {
 public:
  // `slot_memory` (optional) is 4 * slot_bytes of caller-owned memory, e.g. pinned; otherwise it is allocated.
  AsyncWorkerSession(AsyncLink &link, WorkerHandler &handler, const AsyncWorkerOptions &opts = {},
                     std::byte *slot_memory = nullptr);

  // Net thread. Ends on SESSION_END (Ok), a link failure or timeout, a protocol violation or a handler failure.
  Task<Status> run(std::string *reason = nullptr);
  // Engine thread. Runs the handler for the commands run() hands over; returns once the session is over.
  void engine_loop();

  // Optional timestamps; each ring has exactly one writer: `net` is written by the net thread (step received, result
  // sent), `engine` by the engine thread (handler begin/end).
  void set_trace(PhaseRing *net, PhaseRing *engine) { trace_net_ = net; trace_engine_ = engine; }

  std::uint32_t position() const { return position_.load(std::memory_order_relaxed); }
  // Steps the master may have in flight (each holds one of the 4 payload slots until the engine has used it).
  static constexpr unsigned kWindow = 3;

 private:
  enum class CmdKind : std::uint32_t { Begin, Step, Rollback, End, Shutdown };
  struct Cmd {
    CmdKind kind = CmdKind::Shutdown;
    std::uint32_t msg_type = 0;   // MsgType of a step
    std::uint32_t session = 0;
    std::uint32_t pos = 0;        // rollback target
    std::uint64_t seq = 0;
    SlotDesc slot;
    SessionParams params;
  };
  enum class DoneKind : std::uint32_t { Begin, Step, Rollback, End, Stop };
  enum Outcome : std::uint32_t { kOk = 0, kCancelled = 1, kFailed = 2, kRefused = 3 };
  struct Done {
    DoneKind kind = DoneKind::Stop;
    std::uint32_t outcome = kOk;
    std::uint32_t session = 0;
    std::uint32_t pos = 0;
    std::uint64_t seq = 0;
    std::uint32_t n_tokens = 0;
    std::uint32_t result_index = 0;
    char reason[160] = {};
  };
  static constexpr std::size_t kResultBufs = 4;

  Task<Status> reader();
  Task<void> completer();
  Task<Status> send_ack(MsgType acked, std::uint64_t seq, std::uint32_t session, std::uint32_t code,
                        std::string msg);
  Task<void> fail(Status st, std::uint64_t seq, std::uint32_t session, std::string why);
  void finish(Status st, std::string why);
  bool push_cmd(const Cmd &c);

  AsyncLink &link_;
  Proactor &p_;
  WorkerHandler &handler_;
  AsyncWorkerOptions opts_;
  std::unique_ptr<std::byte[]> owned_slots_;
  SlotChannel<4> slots_;
  SpscRing<Cmd, 16> to_engine_;
  SpscRing<Done, 16> from_engine_;
  struct ResultSlot { std::array<std::uint8_t, result_size(ResultMode::TopK, ResultBuf::kMaxEntries, 1, ResultBuf::kMaxCarry)> bytes; std::size_t len = 0; };
  std::array<ResultSlot, kResultBufs> result_bufs_;   // written by the engine thread, sent by the net thread
  ResultBuf result_scratch_;                          // the handler's in-place answer (engine thread only)
  std::atomic<bool> cancel_{false};
  AsyncEvent completer_done_;
  PhaseRing *trace_net_ = nullptr, *trace_engine_ = nullptr;

  // net-thread session state
  bool active_ = false, begin_inflight_ = false, control_inflight_ = false;
  unsigned inflight_ = 0;                 // accepted steps whose completion has not been processed yet
  std::uint32_t accept_pos_ = 0;          // position after every accepted step (what the next step must start at)
  bool cancel_ack_pending_ = false, finished_ = false, stop_sent_ = false;
  std::uint32_t session_ = 0;
  std::atomic<std::uint32_t> position_{0};
  std::uint64_t cancel_seq_ = 0;
  std::uint32_t pending_session_ = 0, pending_rollback_pos_ = 0;
  Status result_ = Status::Ok;
  std::string why_;
};

}  // namespace zeromoe::net
