// cluster_session.hpp -- request lifecycle on top of ClusterLink (docs/design/cluster-pipeline.md, 5).
//
//   master:  begin -> step* (prefill chunks, decode steps) [rollback | cancel]* -> end
//   worker:  serve() runs the same lifecycle against a WorkerHandler (the engine glue)
//
// Rules the worker enforces (a violation ends the session with an ERROR frame, never a guess):
//   * one session at a time; its id must match on every frame
//   * every step starts exactly at the worker's position (pos_base == position)
//   * a rollback can only move the position backwards
// Position is committed when the RESULT is sent. A cancelled step leaves the position unchanged and
// the handler is asked to restore its state to it.
#pragma once

#include "cluster_link.hpp"
#include "phase_trace.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

namespace zeromoe::net {

// ---- worker side -------------------------------------------------------------------------------

enum class StepOutcome { Ok, Cancelled, Failed };

// Caller-owned storage a handler fills in place (no vectors): the worker session owns one and encodes it into the RESULT
// frame. Capacities bound what one step may answer: a window of top-k rows plus the hyper-connection carry.
struct ResultBuf {
  static constexpr std::size_t kMaxEntries = 1024;   // n_tokens * k
  static constexpr std::size_t kMaxCarry = 256;      // bytes
  ResultMode mode = ResultMode::Argmax;
  std::uint32_t n_tokens = 0, k = 0;
  std::uint32_t us_h2d = 0, us_compute = 0, us_head = 0;
  std::uint32_t carry_bytes = 0;
  std::int32_t ids[kMaxEntries];
  float logits[kMaxEntries];                         // TopK only
  std::uint8_t carry[kMaxCarry];
};

// The engine glue implements this. Calls come from one thread (the thread that called serve()).
class WorkerHandler {
 public:
  virtual ~WorkerHandler() = default;
  // Allocate per-session state (KV/recurrent state reset to position 0). false + reason refuses.
  virtual bool begin_session(const SessionParams &params, std::string &reason) = 0;
  // Run the layers for `step`. May poll `cancel` between layers and return Cancelled. On Failed set
  // `error`; the session ends. `result` is sent only for Ok.
  virtual StepOutcome step(MsgType kind, const StepView &step, const std::atomic<bool> &cancel,
                           ResultPayload &result, std::string &error) = 0;
  // The allocation-free form of step(): the step is a view into the receive slot (valid only during the call) and the
  // answer is written into `out`. The default adapts to step() (copies into vector types, so it allocates); a handler for
  // the real data plane overrides this and leaves step() unused. Return Failed with `error` set if the answer would not fit.
  virtual StepOutcome step_in_place(MsgType kind, const StepRef &step, const std::atomic<bool> &cancel, ResultBuf &out,
                                    std::string &error);
  // Restore state to `pos` (a position the session has already passed, or the position before a
  // cancelled step). false + reason refuses a rollback; for the post-cancel call a refusal is fatal.
  virtual bool rollback(std::uint32_t pos, std::string &reason) = 0;
  // The session is over (SESSION_END, link failure, error): release per-session state.
  virtual void end_session() = 0;
};

struct WorkerSessionOptions {
  Millis idle_timeout = kNoTimeout;  // max wait for the next frame; kNoTimeout = wait for the master
  Millis send_timeout = Millis(10000);
};

class WorkerSession {
 public:
  WorkerSession(ClusterLink &link, WorkerHandler &handler, const WorkerSessionOptions &opts = {})
      : link_(link), handler_(handler), opts_(opts) {}
  // Serves until SESSION_END (Ok), a link failure or timeout, a protocol violation, or a handler
  // failure. `reason` describes a non-Ok result. A reader thread keeps PING answered and notices
  // CANCEL while a step is running.
  Status serve(std::string *reason = nullptr);

  std::uint32_t position() const { return position_; }

 private:
  struct Item {
    Frame frame;
    Status terminal = Status::Ok;
    bool is_terminal = false;
  };
  void reader_loop();
  bool pop(Item &out);
  Status fail(Status st, std::uint64_t seq, std::uint32_t session, const std::string &why, std::string *reason);
  void send_ack(MsgType acked, std::uint64_t seq, std::uint32_t session, std::uint32_t code, const std::string &msg);

  ClusterLink &link_;
  WorkerHandler &handler_;
  WorkerSessionOptions opts_;

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Item> queue_;
  std::atomic<bool> cancel_{false};
  std::atomic<bool> stop_reader_{false};
  std::thread reader_;

  bool active_ = false;
  std::uint32_t session_ = 0;
  std::uint32_t position_ = 0;
};

// ---- master side -------------------------------------------------------------------------------

enum class SessionState { Idle, Active, Failed, Ended };

class MasterSession {
 public:
  MasterSession(ClusterLink &link, std::uint32_t session_id, Millis step_timeout,
                Millis control_timeout = Millis(10000))
      : link_(link), id_(session_id), step_timeout_(step_timeout), control_timeout_(control_timeout) {}

  // Refused: the worker declined (reason says why). Any other non-Ok status leaves the session Failed.
  Status begin(const SessionParams &params, std::string &reason);

  // One prefill chunk (prefill = true) or decode step. pos_base is the session's current position.
  // Ok: `out` holds the worker's answer and the position advanced by n_tokens.
  // Cancelled: the worker abandoned the step; the position is unchanged and the session still usable.
  // Anything else: the session is Failed and the link should be closed.
  Status step(bool prefill, const std::int32_t *tokens, std::uint32_t n_tokens, const void *boundary,
              std::size_t boundary_bytes, const void *carry, std::size_t carry_bytes,
              ResultPayload &out, std::string *reason = nullptr, std::uint32_t prompt_end = 0);

  // ---- pipelined form (needs the coroutine worker; the blocking WorkerSession runs one step at a time) ----
  // submit() sends a step and returns at once; collect() returns the oldest outstanding step's answer, in order.
  // Up to kWindow steps may be outstanding; each starts where the previous one ends. position() counts only
  // collected (committed) steps. If a cancel (or a worker failure) hits, collect() returns Cancelled for the first
  // step it reaches and ALL still-outstanding steps are abandoned: position() stays at the last committed step.
  static constexpr unsigned kWindow = 3;
  unsigned outstanding() const { return count_; }
  Status submit(bool prefill, const std::int32_t *tokens, std::uint32_t n_tokens, const void *boundary,
                std::size_t boundary_bytes, const void *carry, std::size_t carry_bytes,
                std::string *reason = nullptr, std::uint32_t prompt_end = 0);
  Status collect(ResultPayload &out, std::string *reason = nullptr);

  // Move the worker back to `pos` (<= position()). Refused if the worker cannot.
  Status rollback(std::uint32_t pos, std::string &reason);

  // Thread-safe. Asks the worker to abandon the step in flight; a no-op when none is running. The
  // thread blocked in step() returns Cancelled (or Ok if the step finished first).
  Status cancel();

  Status end(std::string *reason = nullptr);

  // Optional: record submit/sent/result-received per step into a ring this thread owns (see phase_trace.hpp).
  void set_trace(PhaseRing *ring) { trace_ = ring; }

  std::uint32_t position() const { return position_.load(); }
  SessionState state() const { return state_.load(); }
  bool usable() const { return state_.load() == SessionState::Active; }

 private:
  // Waits for the ACK of (acked, seq). Pong frames are ignored.
  Status wait_ack(MsgType acked, std::uint64_t seq, Millis timeout, AckPayload &ack, std::string *reason);
  Status fail(Status st);

  ClusterLink &link_;
  const std::uint32_t id_;
  const Millis step_timeout_, control_timeout_;
  std::atomic<SessionState> state_{SessionState::Idle};
  std::atomic<std::uint32_t> position_{0};
  std::uint64_t seq_ = 0;

  struct Outstanding { std::uint64_t seq = 0; std::uint32_t n_tokens = 0; };
  std::mutex mu_;  // guards the outstanding ring, cancel_pending_ and orders CANCEL after its STEP frames
  std::array<Outstanding, kWindow> ring_{};
  unsigned head_ = 0, count_ = 0;
  std::uint32_t send_pos_ = 0;   // where the next submitted step starts (position_ + outstanding tokens)
  bool cancel_pending_ = false;
  std::uint64_t cancel_ack_seq_ = 0;
  Frame rx_frame_;
  PhaseRing *trace_ = nullptr;
};

}  // namespace zeromoe::net
