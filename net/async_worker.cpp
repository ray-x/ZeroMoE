#include "async_worker.hpp"

#include <cstring>

namespace zeromoe::net {

namespace {
std::byte *slot_memory_or(std::unique_ptr<std::byte[]> &owned, std::byte *given, std::size_t bytes) {
  if (given) return given;
  owned.reset(new std::byte[bytes]);   // uninitialised on purpose: pages are touched only when a step lands
  return owned.get();
}
void set_reason(char (&dst)[160], const std::string &s) {
  std::strncpy(dst, s.c_str(), sizeof(dst) - 1);
  dst[sizeof(dst) - 1] = 0;
}
}  // namespace

AsyncWorkerSession::AsyncWorkerSession(AsyncLink &link, WorkerHandler &handler, const AsyncWorkerOptions &opts,
                                       std::byte *slot_memory)
    : link_(link), p_(link.proactor()), handler_(handler), opts_(opts),
      slots_(slot_memory_or(owned_slots_, slot_memory, 4 * opts.slot_bytes), opts.slot_bytes),
      completer_done_(link.proactor()) {}

void AsyncWorkerSession::finish(Status st, std::string why) {
  if (finished_) return;
  finished_ = true;
  result_ = st;
  why_ = std::move(why);
  cancel_.store(true);   // a step still computing for a dead session should stop
  link_.shutdown_read(); // wake the reader if it is parked waiting for a frame the master will never send
}

bool AsyncWorkerSession::push_cmd(const Cmd &c) {
  if (!to_engine_.try_push(c)) return false;
  p_.external_begin();   // balanced by the completion the completer pops
  return true;
}

Task<Status> AsyncWorkerSession::send_ack(MsgType acked, std::uint64_t seq, std::uint32_t session,
                                          std::uint32_t code, std::string msg) {
  AckPayload a{acked, code, std::move(msg)};
  const auto bytes = encode_ack(a);
  co_return co_await link_.send(MsgType::Ack, session, seq, bytes, p_.now() + opts_.send_timeout);
}

Task<void> AsyncWorkerSession::fail(Status st, std::uint64_t seq, std::uint32_t session, std::string why) {
  ErrorPayload e{static_cast<std::uint32_t>(st), why};
  const auto bytes = encode_error(e);
  (void)co_await link_.send(MsgType::Error, session, seq, bytes, p_.now() + opts_.send_timeout);
  finish(st, std::move(why));
}

// ---- net thread: frames in -----------------------------------------------------------------------------------

Task<Status> AsyncWorkerSession::reader() {
  Header h;
  std::vector<std::uint8_t> ctl;   // small control payloads; keeps its capacity
  for (;;) {
    if (finished_) break;
    const auto deadline = opts_.idle_timeout.count() < 0 ? Clock::time_point::max() : p_.now() + opts_.idle_timeout;
    Status st = co_await link_.recv_header(h, deadline);
    if (st != Status::Ok) { finish(st, std::string("link ended: ") + status_name(st)); break; }

    if (h.type == MsgType::PrefillChunk || h.type == MsgType::DecodeStep) {
      if (!active_ || h.session != session_ || inflight_ >= kWindow || control_inflight_) {
        co_await fail(Status::Protocol, h.seq, h.session,
                      inflight_ >= kWindow ? "more steps in flight than the window allows"
                                           : std::string(msg_type_name(h.type)) + " outside the active session");
        break;
      }
      SlotDesc d;
      if (h.payload_len > slots_.slot_bytes() || !slots_.try_acquire(d)) {
        co_await fail(Status::Protocol, h.seq, h.session,
                      h.payload_len > slots_.slot_bytes() ? "step payload larger than a slot" : "no free step slot");
        break;
      }
      st = co_await link_.recv_payload(slots_.data(d), static_cast<std::size_t>(h.payload_len),
                                       p_.now() + opts_.send_timeout);
      StepRef ref;
      if (st == Status::Ok && decode_step_ref(reinterpret_cast<const std::uint8_t *>(slots_.data(d)),
                                              static_cast<std::size_t>(h.payload_len), ref) != Status::Ok)
        st = Status::BadPayload;
      // Error paths never return the slot: only the engine thread may push to the free ring (single producer), and the
      // session ends here anyway.
      if (st != Status::Ok) {
        if (st == Status::BadPayload) co_await fail(st, h.seq, h.session, "undecodable step");
        else finish(st, std::string("receiving step: ") + status_name(st));
        break;
      }
      if (ref.pos_base != accept_pos_) {
        co_await fail(Status::Protocol, h.seq, h.session,
                      "position gap: worker expects " + std::to_string(accept_pos_) + ", step starts at " +
                          std::to_string(ref.pos_base));
        break;
      }
      if (trace_net_) trace_net_->record(Phase::WorkerStepRecv, h.seq, h.session);
      d.len = static_cast<std::uint32_t>(h.payload_len);
      d.seq = h.seq;
      Cmd c;
      c.kind = CmdKind::Step;
      c.msg_type = static_cast<std::uint32_t>(h.type);
      c.session = h.session;
      c.seq = h.seq;
      c.slot = d;
      if (!push_cmd(c)) { co_await fail(Status::Protocol, h.seq, h.session, "engine queue full"); break; }
      accept_pos_ += ref.n_tokens;
      ++inflight_;
      continue;
    }

    // Everything else is a small control frame.
    if (h.payload_len > (64u << 10)) { co_await fail(Status::TooLarge, h.seq, h.session, "control payload too large"); break; }
    ctl.resize(static_cast<std::size_t>(h.payload_len));
    st = co_await link_.recv_payload(ctl.data(), ctl.size(), p_.now() + opts_.send_timeout);
    if (st != Status::Ok) { finish(st, std::string("receiving ") + msg_type_name(h.type) + ": " + status_name(st)); break; }

    switch (h.type) {
      case MsgType::Ping:   // answered here so liveness is visible while a step computes
        (void)co_await link_.send(MsgType::Pong, h.session, h.seq, ctl, p_.now() + opts_.send_timeout);
        continue;

      case MsgType::SessionBegin: {
        SessionParams params;
        if (active_ || begin_inflight_) {
          (void)co_await send_ack(MsgType::SessionBegin, h.seq, h.session, 1, "a session is already active");
          continue;
        }
        if (decode_session_params(ctl.data(), ctl.size(), params) != Status::Ok) {
          co_await fail(Status::BadPayload, h.seq, h.session, "undecodable SESSION_BEGIN");
          break;
        }
        Cmd c;
        c.kind = CmdKind::Begin; c.session = h.session; c.seq = h.seq; c.params = params;
        if (!push_cmd(c)) { co_await fail(Status::Protocol, h.seq, h.session, "engine queue full"); break; }
        begin_inflight_ = true;
        pending_session_ = h.session;
        continue;
      }

      case MsgType::SessionEnd: {
        if (!active_) {
          (void)co_await send_ack(MsgType::SessionEnd, h.seq, h.session, 0, "");
          finish(Status::Ok, "");
          break;
        }
        if (inflight_ || control_inflight_) { co_await fail(Status::Protocol, h.seq, h.session, "SESSION_END during a step"); break; }
        Cmd c;
        c.kind = CmdKind::End; c.session = h.session; c.seq = h.seq;
        if (!push_cmd(c)) { co_await fail(Status::Protocol, h.seq, h.session, "engine queue full"); break; }
        control_inflight_ = true;
        // The ACK and the end of the session follow the engine's completion (completer).
        goto stop_reading;
      }

      case MsgType::Cancel:
        if (inflight_) {   // the handler polls the flag; the ACK follows the completion of every step in flight
          cancel_.store(true);
          cancel_ack_pending_ = true;
          cancel_seq_ = h.seq;
        } else {                // nothing to cancel: any step the master meant has already been answered
          cancel_.store(false);
          (void)co_await send_ack(MsgType::Cancel, h.seq, h.session, 0, "");
        }
        continue;

      case MsgType::Rollback: {
        if (!active_ || h.session != session_ || inflight_ || control_inflight_) {
          co_await fail(Status::Protocol, h.seq, h.session, "ROLLBACK outside the active session or during a step");
          break;
        }
        std::uint32_t pos = 0;
        if (decode_rollback(ctl.data(), ctl.size(), pos) != Status::Ok) {
          co_await fail(Status::BadPayload, h.seq, h.session, "undecodable ROLLBACK");
          break;
        }
        if (pos > position_.load()) {
          (void)co_await send_ack(MsgType::Rollback, h.seq, h.session, 3,
                                  "cannot roll forward: position " + std::to_string(position_.load()) +
                                      ", requested " + std::to_string(pos));
          continue;
        }
        Cmd c;
        c.kind = CmdKind::Rollback; c.session = h.session; c.seq = h.seq; c.pos = pos;
        if (!push_cmd(c)) { co_await fail(Status::Protocol, h.seq, h.session, "engine queue full"); break; }
        control_inflight_ = true;
        pending_rollback_pos_ = pos;
        continue;
      }

      default:
        co_await fail(Status::Protocol, h.seq, h.session,
                      std::string("unexpected ") + msg_type_name(h.type) + " frame");
        break;
    }
    break;   // the switch cases that `break` end the session
  }
stop_reading:
  Cmd shutdown;
  shutdown.kind = CmdKind::Shutdown;
  while (!push_cmd(shutdown)) co_await p_.sleep_for(Millis(1));   // never in practice: the ring holds 16
  co_return result_;
}

// ---- net thread: completions out ------------------------------------------------------------------------------

Task<void> AsyncWorkerSession::completer() {
  Done d;
  for (;;) {
    const Status st = co_await p_.pop(from_engine_, d);
    if (st != Status::Ok) break;
    p_.external_end();
    const std::string reason(d.reason);
    switch (d.kind) {
      case DoneKind::Stop:
        completer_done_.set();
        co_return;

      case DoneKind::Begin:
        begin_inflight_ = false;
        if (d.outcome == kOk) {
          active_ = true;
          session_ = d.session;
          position_.store(0);
          accept_pos_ = 0;
          (void)co_await send_ack(MsgType::SessionBegin, d.seq, d.session, 0, "");
        } else {
          (void)co_await send_ack(MsgType::SessionBegin, d.seq, d.session, 2, reason.empty() ? "refused" : reason);
        }
        break;

      case DoneKind::Step: {
        --inflight_;
        if (d.outcome == kFailed) {
          co_await fail(Status::Failed, d.seq, d.session, reason.empty() ? "step failed" : reason);
          break;
        }
        if (d.outcome == kOk && !finished_) {
          position_.fetch_add(d.n_tokens);
          const auto &slot = result_bufs_[d.result_index];
          (void)co_await link_.send(MsgType::Result, d.session, d.seq, 0, slot.bytes.data(), slot.len, nullptr, 0,
                                    p_.now() + opts_.send_timeout);
          if (trace_net_) trace_net_->record(Phase::WorkerResultSent, d.seq, d.session);
        }
        // kCancelled: the engine restored its state and sent no RESULT (queued steps behind a cancelled one are
        // flushed the same way). Once every step in flight has completed or been flushed, the master gets its ACK.
        if (cancel_ack_pending_ && inflight_ == 0) {
          cancel_.store(false);   // cleared before the ACK, so it can never leak into the master's next step
          cancel_ack_pending_ = false;
          accept_pos_ = position_.load();   // steps the master abandoned are forgotten
          (void)co_await send_ack(MsgType::Cancel, cancel_seq_, d.session, 0, "");
        }
        break;
      }

      case DoneKind::Rollback:
        control_inflight_ = false;
        if (d.outcome == kOk) {
          position_.store(pending_rollback_pos_);
          accept_pos_ = pending_rollback_pos_;
          (void)co_await send_ack(MsgType::Rollback, d.seq, d.session, 0, "");
        } else {
          (void)co_await send_ack(MsgType::Rollback, d.seq, d.session, 4, reason.empty() ? "refused" : reason);
        }
        break;

      case DoneKind::End:
        control_inflight_ = false;
        active_ = false;
        (void)co_await send_ack(MsgType::SessionEnd, d.seq, d.session, 0, "");
        finish(Status::Ok, "");
        break;
    }
  }
  completer_done_.set();
}

Task<Status> AsyncWorkerSession::run(std::string *reason) {
  p_.spawn([](AsyncWorkerSession *self) -> Task<void> { co_await self->completer(); }(this));
  (void)co_await reader();
  co_await completer_done_.wait();   // the engine has drained: result_ is final (the completer may still have failed it)
  if (reason && result_ != Status::Ok) *reason = why_;
  co_return result_;
}

// ---- engine thread --------------------------------------------------------------------------------------------

void AsyncWorkerSession::engine_loop() {
  bool engine_active = false;
  Cmd c;
  std::size_t next_result = 0;
  bool flushed = false;   // state already restored to the first cancelled step's position
  auto publish = [&](const Done &d) {
    from_engine_.push_wait(d);
    p_.wake();
  };
  for (;;) {
    to_engine_.pop_wait(c);
    Done d;
    d.session = c.session;
    d.seq = c.seq;
    switch (c.kind) {
      case CmdKind::Begin: {
        d.kind = DoneKind::Begin;
        std::string refusal;
        if (handler_.begin_session(c.params, refusal)) { engine_active = true; d.outcome = kOk; }
        else { d.outcome = kRefused; set_reason(d.reason, refusal); }
        publish(d);
        break;
      }
      case CmdKind::Step: {
        d.kind = DoneKind::Step;
        StepRef view;
        std::string err;
        StepOutcome oc = StepOutcome::Failed;
        if (decode_step_ref(reinterpret_cast<const std::uint8_t *>(slots_.data(c.slot)), c.slot.len, view) == Status::Ok) {
          if (cancel_.load()) {
            // A cancel is pending: steps queued behind it are not run. The first one restores the state.
            oc = StepOutcome::Cancelled;
            if (!flushed) {
              std::string refusal;
              if (!handler_.rollback(view.pos_base, refusal)) {
                oc = StepOutcome::Failed;
                err = "cannot restore state after cancel: " + refusal;
              }
              flushed = true;
            }
          } else {
            flushed = false;
            if (trace_engine_) trace_engine_->record(Phase::WorkerEngineBegin, c.seq, c.session);
            try {
              oc = handler_.step_in_place(static_cast<MsgType>(c.msg_type), view, cancel_, result_scratch_, err);
            } catch (const std::exception &ex) {
              oc = StepOutcome::Failed;
              err = std::string("worker step threw: ") + ex.what();
            } catch (...) {
              oc = StepOutcome::Failed;
              err = "worker step threw an unknown exception";
            }
          }
        } else {
          err = "undecodable step";
        }
        if (trace_engine_)
          trace_engine_->record(Phase::WorkerEngineEnd, c.seq, c.session,
                                oc == StepOutcome::Ok ? 0 : oc == StepOutcome::Cancelled ? 1 : 2);
        slots_.release(c.slot);   // the handler is done with the tensor bytes
        if (oc == StepOutcome::Cancelled && !flushed) {
          flushed = true;
          std::string refusal;
          if (!handler_.rollback(view.pos_base, refusal)) {
            oc = StepOutcome::Failed;
            err = "cannot restore state after cancel: " + refusal;
          }
        }
        d.outcome = oc == StepOutcome::Ok ? kOk : oc == StepOutcome::Cancelled ? kCancelled : kFailed;
        if (oc == StepOutcome::Ok) {
          d.n_tokens = view.n_tokens;
          d.result_index = static_cast<std::uint32_t>(next_result);
          const ResultBuf &rb = result_scratch_;
          auto &slot = result_bufs_[next_result];
          slot.len = encode_result_into(slot.bytes.data(), slot.bytes.size(), rb.mode, rb.n_tokens, rb.k, rb.ids, rb.logits,
                                        rb.us_h2d, rb.us_compute, rb.us_head, rb.carry, rb.carry_bytes);
          if (slot.len == 0) { d.outcome = kFailed; set_reason(d.reason, "step answer does not fit a RESULT frame"); }
          next_result = (next_result + 1) % kResultBufs;
        } else if (oc == StepOutcome::Failed) {
          set_reason(d.reason, err);
        }
        publish(d);
        break;
      }
      case CmdKind::Rollback: {
        d.kind = DoneKind::Rollback;
        std::string refusal;
        if (handler_.rollback(c.pos, refusal)) d.outcome = kOk;
        else { d.outcome = kRefused; set_reason(d.reason, refusal); }
        publish(d);
        break;
      }
      case CmdKind::End:
        d.kind = DoneKind::End;
        if (engine_active) { handler_.end_session(); engine_active = false; }
        publish(d);
        break;
      case CmdKind::Shutdown:
        if (engine_active) { handler_.end_session(); engine_active = false; }
        d.kind = DoneKind::Stop;
        publish(d);
        return;
    }
  }
}

}  // namespace zeromoe::net
