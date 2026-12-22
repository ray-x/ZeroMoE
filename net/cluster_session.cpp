#include "cluster_session.hpp"

#include <algorithm>

namespace zeromoe::net {

StepOutcome WorkerHandler::step_in_place(MsgType kind, const StepRef &ref, const std::atomic<bool> &cancel,
                                         ResultBuf &out, std::string &error) {
  StepView view;
  view.pos_base = ref.pos_base;
  view.n_tokens = ref.n_tokens;
  view.token_ids.resize(ref.n_tokens);
  for (std::uint32_t i = 0; i < ref.n_tokens; ++i) view.token_ids[i] = ref.token(i);
  view.boundary = ref.boundary; view.boundary_bytes = ref.boundary_bytes;
  view.carry = ref.carry; view.carry_bytes = ref.carry_bytes;
  view.prompt_end = ref.prompt_end;
  ResultPayload r;
  const StepOutcome oc = step(kind, view, cancel, r, error);
  if (oc != StepOutcome::Ok) return oc;
  const std::size_t entries = static_cast<std::size_t>(r.n_tokens) * r.k;
  if (entries > ResultBuf::kMaxEntries || r.carry.size() > ResultBuf::kMaxCarry || r.ids.size() != entries ||
      (r.mode == ResultMode::TopK && r.logits.size() != entries)) {
    error = "step answer does not fit a ResultBuf";
    return StepOutcome::Failed;
  }
  out.mode = r.mode; out.n_tokens = r.n_tokens; out.k = r.k;
  out.us_h2d = r.us_h2d; out.us_compute = r.us_compute; out.us_head = r.us_head;
  std::copy(r.ids.begin(), r.ids.end(), out.ids);
  if (r.mode == ResultMode::TopK) std::copy(r.logits.begin(), r.logits.end(), out.logits);
  out.carry_bytes = static_cast<std::uint32_t>(r.carry.size());
  std::copy(r.carry.begin(), r.carry.end(), out.carry);
  return StepOutcome::Ok;
}

// =================================================================================================
// WorkerSession
// =================================================================================================

void WorkerSession::reader_loop() {
  Frame f;
  while (!stop_reader_.load()) {
    Status st = link_.recv(f, opts_.idle_timeout);
    Item it;
    if (st != Status::Ok) {
      it.is_terminal = true;
      it.terminal = st;
    } else if (f.header.type == MsgType::Ping) {
      // Answered here so liveness checks work while a step is computing.
      (void)link_.send(MsgType::Pong, f.header.session, f.header.seq, f.payload, opts_.send_timeout);
      continue;
    } else {
      if (f.header.type == MsgType::Cancel) cancel_.store(true);
      it.frame = std::move(f);
      f = Frame{};
    }
    const bool terminal = it.is_terminal;
    {
      std::lock_guard<std::mutex> g(mu_);
      queue_.push_back(std::move(it));
    }
    cv_.notify_one();
    if (terminal) return;
  }
}

bool WorkerSession::pop(Item &out) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&] { return !queue_.empty(); });
  out = std::move(queue_.front());
  queue_.pop_front();
  return true;
}

void WorkerSession::send_ack(MsgType acked, std::uint64_t seq, std::uint32_t session, std::uint32_t code,
                             const std::string &msg) {
  AckPayload a{acked, code, msg};
  (void)link_.send(MsgType::Ack, session, seq, encode_ack(a), opts_.send_timeout);
}

Status WorkerSession::fail(Status st, std::uint64_t seq, std::uint32_t session, const std::string &why,
                           std::string *reason) {
  if (reason) *reason = why;
  ErrorPayload e{static_cast<std::uint32_t>(st), why};
  (void)link_.send(MsgType::Error, session, seq, encode_error(e), opts_.send_timeout);
  return st;
}

Status WorkerSession::serve(std::string *reason) {
  stop_reader_ = false;
  cancel_ = false;
  reader_ = std::thread([this] { reader_loop(); });
  Status result = Status::Ok;
  std::string why;

  for (;;) {
    Item it;
    pop(it);
    if (it.is_terminal) {
      result = it.terminal;
      why = std::string("link ended: ") + status_name(it.terminal);
      break;
    }
    const Header &h = it.frame.header;
    const auto *pl = it.frame.payload.data();
    const std::size_t n = it.frame.payload.size();

    if (h.type == MsgType::SessionBegin) {
      SessionParams params;
      if (active_) {
        send_ack(MsgType::SessionBegin, h.seq, h.session, 1, "a session is already active");
        continue;
      }
      if (decode_session_params(pl, n, params) != Status::Ok) {
        result = fail(Status::BadPayload, h.seq, h.session, "undecodable SESSION_BEGIN", &why);
        break;
      }
      std::string refusal;
      if (!handler_.begin_session(params, refusal)) {
        send_ack(MsgType::SessionBegin, h.seq, h.session, 2, refusal.empty() ? "refused" : refusal);
        continue;
      }
      active_ = true;
      session_ = h.session;
      position_ = 0;
      send_ack(MsgType::SessionBegin, h.seq, h.session, 0, "");
      continue;
    }

    if (h.type == MsgType::SessionEnd) {
      if (active_) { handler_.end_session(); active_ = false; }
      send_ack(MsgType::SessionEnd, h.seq, h.session, 0, "");
      result = Status::Ok;
      break;
    }

    if (h.type == MsgType::Cancel) {
      // Any step the flag was meant for has finished by now (the master sends nothing else until it
      // has this ACK), so the flag is cleared here and never leaks into the next step.
      cancel_.store(false);
      send_ack(MsgType::Cancel, h.seq, h.session, 0, "");
      continue;
    }

    if (!active_ || h.session != session_) {
      result = fail(Status::Protocol, h.seq, h.session,
                    std::string(msg_type_name(h.type)) + " outside the active session", &why);
      break;
    }

    if (h.type == MsgType::Rollback) {
      std::uint32_t pos = 0;
      if (decode_rollback(pl, n, pos) != Status::Ok) {
        result = fail(Status::BadPayload, h.seq, h.session, "undecodable ROLLBACK", &why);
        break;
      }
      if (pos > position_) {
        send_ack(MsgType::Rollback, h.seq, h.session, 3,
                 "cannot roll forward: position " + std::to_string(position_) + ", requested " + std::to_string(pos));
        continue;
      }
      std::string refusal;
      if (!handler_.rollback(pos, refusal)) {
        send_ack(MsgType::Rollback, h.seq, h.session, 4, refusal.empty() ? "refused" : refusal);
        continue;
      }
      position_ = pos;
      send_ack(MsgType::Rollback, h.seq, h.session, 0, "");
      continue;
    }

    if (h.type == MsgType::PrefillChunk || h.type == MsgType::DecodeStep) {
      StepView step;
      if (decode_step(pl, n, step) != Status::Ok) {
        result = fail(Status::BadPayload, h.seq, h.session, "undecodable step", &why);
        break;
      }
      if (step.pos_base != position_) {
        result = fail(Status::Protocol, h.seq, h.session,
                      "position gap: worker at " + std::to_string(position_) + ", step starts at " +
                          std::to_string(step.pos_base),
                      &why);
        break;
      }
      ResultPayload out;
      std::string err;
      StepOutcome oc = StepOutcome::Failed;
      try {
        oc = handler_.step(h.type, step, cancel_, out, err);
      } catch (const std::exception &ex) {
        oc = StepOutcome::Failed;
        err = std::string("worker step threw: ") + ex.what();
      } catch (...) {
        oc = StepOutcome::Failed;
        err = "worker step threw an unknown exception";
      }
      if (oc == StepOutcome::Failed) {
        result = fail(Status::Failed, h.seq, h.session, err.empty() ? "step failed" : err, &why);
        break;
      }
      if (oc == StepOutcome::Cancelled) {
        std::string refusal;
        if (!handler_.rollback(position_, refusal)) {
          result = fail(Status::Failed, h.seq, h.session, "cannot restore state after cancel: " + refusal, &why);
          break;
        }
        // The ACK for the CANCEL frame (next in the queue) tells the master the step is abandoned.
        continue;
      }
      position_ += step.n_tokens;
      const Status st = link_.send(MsgType::Result, h.session, h.seq, encode_result(out), opts_.send_timeout);
      if (st != Status::Ok) {
        result = st;
        why = std::string("send RESULT: ") + status_name(st);
        break;
      }
      continue;
    }

    result = fail(Status::Protocol, h.seq, h.session,
                  std::string("unexpected ") + msg_type_name(h.type) + " frame", &why);
    break;
  }

  if (active_) { handler_.end_session(); active_ = false; }
  // Stop the reader without cutting off ACK/ERROR frames still queued for sending.
  stop_reader_ = true;
  link_.shutdown_read();
  if (reader_.joinable()) reader_.join();
  if (reason && result != Status::Ok) *reason = why;
  return result;
}

// =================================================================================================
// MasterSession
// =================================================================================================

Status MasterSession::fail(Status st) {
  state_ = SessionState::Failed;
  return st;
}

Status MasterSession::wait_ack(MsgType acked, std::uint64_t seq, Millis timeout, AckPayload &ack,
                               std::string *reason) {
  const auto deadline = deadline_after(timeout);
  Frame f;
  for (;;) {
    const auto left = std::chrono::duration_cast<Millis>(deadline - Clock::now());
    Status st = link_.recv(f, left.count() < 1 ? Millis(1) : left);
    if (st != Status::Ok) { if (reason) *reason = std::string("waiting for ACK: ") + status_name(st); return st; }
    if (f.header.type == MsgType::Pong) continue;
    if (f.header.type == MsgType::Error) {
      ErrorPayload e;
      if (reason) *reason = decode_error(f.payload.data(), f.payload.size(), e) == Status::Ok ? e.message : "peer error";
      return Status::PeerError;
    }
    if (f.header.type != MsgType::Ack || decode_ack(f.payload.data(), f.payload.size(), ack) != Status::Ok ||
        ack.acked != acked || f.header.seq != seq) {
      if (reason) *reason = std::string("unexpected ") + msg_type_name(f.header.type) + " while waiting for ACK";
      return Status::Protocol;
    }
    return Status::Ok;
  }
}

Status MasterSession::begin(const SessionParams &params, std::string &reason) {
  if (state_ != SessionState::Idle) { reason = "session already used"; return Status::Protocol; }
  const std::uint64_t seq = ++seq_;
  Status st = link_.send(MsgType::SessionBegin, id_, seq, encode_session_params(params), control_timeout_);
  if (st != Status::Ok) { reason = std::string("send SESSION_BEGIN: ") + status_name(st); return fail(st); }
  AckPayload ack;
  st = wait_ack(MsgType::SessionBegin, seq, control_timeout_, ack, &reason);
  if (st != Status::Ok) return fail(st);
  if (ack.code != 0) { reason = ack.message; return Status::Refused; }  // the link stays healthy; state stays Idle
  position_ = 0;
  send_pos_ = 0;
  state_ = SessionState::Active;
  return Status::Ok;
}

Status MasterSession::submit(bool prefill, const std::int32_t *tokens, std::uint32_t n_tokens, const void *boundary,
                             std::size_t boundary_bytes, const void *carry, std::size_t carry_bytes,
                             std::string *reason, std::uint32_t prompt_end) {
  if (state_ != SessionState::Active) { if (reason) *reason = "session not active"; return Status::Protocol; }
  std::lock_guard<std::mutex> g(mu_);
  if (count_ >= kWindow) { if (reason) *reason = "window full"; return Status::Protocol; }
  const std::uint64_t seq = ++seq_;
  if (trace_) trace_->record(Phase::MasterSubmit, seq, id_);
  // A stack buffer for small prefixes keeps the decode path free of heap use.
  std::uint8_t small[512];
  std::vector<std::uint8_t> big;
  const std::size_t need = step_prefix_size(n_tokens, carry_bytes, prompt_end);
  std::uint8_t *pre = small;
  if (need > sizeof(small)) { big.resize(need); pre = big.data(); }
  encode_step_prefix_into(pre, need, send_pos_, tokens, n_tokens, boundary_bytes, carry, carry_bytes, prompt_end);
  // Sent under the lock: a CANCEL from another thread can then never overtake a step it is meant to cover.
  const Status st = link_.send(prefill ? MsgType::PrefillChunk : MsgType::DecodeStep, id_, seq, 0, pre, need, boundary,
                               boundary_bytes, step_timeout_);
  if (st != Status::Ok) {
    if (reason) *reason = std::string("send step: ") + status_name(st);
    return fail(st);
  }
  if (trace_) trace_->record(Phase::MasterSent, seq, id_);
  ring_[(head_ + count_) % kWindow] = {seq, n_tokens};
  ++count_;
  send_pos_ += n_tokens;
  return Status::Ok;
}

Status MasterSession::collect(ResultPayload &out, std::string *reason) {
  if (state_ != SessionState::Active) { if (reason) *reason = "session not active"; return Status::Protocol; }
  Outstanding front;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (count_ == 0) { if (reason) *reason = "nothing outstanding"; return Status::Protocol; }
    front = ring_[head_];
  }
  Status outcome = Status::Ok;
  std::string why;
  const auto deadline = deadline_after(step_timeout_);
  Frame &f = rx_frame_;   // reused: keeps its payload capacity, so a steady-state collect() allocates nothing
  for (;;) {
    const auto left = std::chrono::duration_cast<Millis>(deadline - Clock::now());
    Status st = link_.recv(f, left.count() < 1 ? Millis(1) : left);
    if (st != Status::Ok) { outcome = st; why = std::string("waiting for RESULT: ") + status_name(st); break; }
    const Header &h = f.header;
    if (h.type == MsgType::Pong) continue;
    if (h.type == MsgType::Error) {
      ErrorPayload e;
      why = decode_error(f.payload.data(), f.payload.size(), e) == Status::Ok ? e.message : "peer error";
      outcome = Status::PeerError;
      break;
    }
    if (h.type == MsgType::Result && h.seq == front.seq) {
      outcome = decode_result(f.payload.data(), f.payload.size(), out) == Status::Ok ? Status::Ok : Status::BadPayload;
      if (outcome != Status::Ok) why = "undecodable RESULT";
      break;
    }
    AckPayload ack;
    if (h.type == MsgType::Ack && decode_ack(f.payload.data(), f.payload.size(), ack) == Status::Ok &&
        ack.acked == MsgType::Cancel) {
      outcome = Status::Cancelled;   // the worker finished or flushed everything outstanding; nothing more will come
      break;
    }
    outcome = Status::Protocol;
    why = std::string("unexpected ") + msg_type_name(h.type) + " while waiting for RESULT";
    break;
  }

  bool drain = false;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (trace_) trace_->record(outcome == Status::Ok ? Phase::MasterResultRecv : Phase::MasterCancelled, front.seq, id_);
    if (outcome == Status::Ok) {
      head_ = (head_ + 1) % kWindow;
      --count_;
      position_ += front.n_tokens;
      // A CANCEL was sent but the steps finished first: its ACK is still on the wire and must be consumed.
      drain = cancel_pending_ && count_ == 0;
      if (drain) cancel_pending_ = false;
    } else if (outcome == Status::Cancelled) {
      head_ = 0; count_ = 0; cancel_pending_ = false;
      send_pos_ = position_;
    }
  }
  if (drain) {
    AckPayload ack;
    std::string dr;
    const Status st = wait_ack(MsgType::Cancel, cancel_ack_seq_, control_timeout_, ack, &dr);
    if (st != Status::Ok) { if (reason) *reason = dr; return fail(st); }
  }
  if (reason) *reason = why;
  if (outcome == Status::Ok || outcome == Status::Cancelled) return outcome;
  return fail(outcome);
}

Status MasterSession::step(bool prefill, const std::int32_t *tokens, std::uint32_t n_tokens, const void *boundary,
                           std::size_t boundary_bytes, const void *carry, std::size_t carry_bytes,
                           ResultPayload &out, std::string *reason, std::uint32_t prompt_end) {
  Status st = submit(prefill, tokens, n_tokens, boundary, boundary_bytes, carry, carry_bytes, reason, prompt_end);
  if (st != Status::Ok) return st;
  return collect(out, reason);
}

Status MasterSession::cancel() {
  std::lock_guard<std::mutex> g(mu_);
  if (count_ == 0 || cancel_pending_) return Status::Ok;
  const std::uint64_t seq = ring_[(head_ + count_ - 1) % kWindow].seq;   // covers the newest outstanding step
  cancel_ack_seq_ = seq;
  const Status st = link_.send(MsgType::Cancel, id_, seq, std::vector<std::uint8_t>{}, control_timeout_);
  if (st == Status::Ok) cancel_pending_ = true;
  return st;
}

Status MasterSession::rollback(std::uint32_t pos, std::string &reason) {
  if (state_ != SessionState::Active) { reason = "session not active"; return Status::Protocol; }
  if (count_ != 0) { reason = "steps outstanding"; return Status::Protocol; }
  if (pos > position_) { reason = "cannot roll forward"; return Status::Refused; }
  const std::uint64_t seq = ++seq_;
  Status st = link_.send(MsgType::Rollback, id_, seq, encode_rollback(pos), control_timeout_);
  if (st != Status::Ok) { reason = std::string("send ROLLBACK: ") + status_name(st); return fail(st); }
  AckPayload ack;
  st = wait_ack(MsgType::Rollback, seq, control_timeout_, ack, &reason);
  if (st != Status::Ok) return fail(st);
  if (ack.code != 0) { reason = ack.message; return Status::Refused; }
  position_ = pos;
  send_pos_ = pos;
  return Status::Ok;
}

Status MasterSession::end(std::string *reason) {
  if (state_ != SessionState::Active) return Status::Ok;
  const std::uint64_t seq = ++seq_;
  Status st = link_.send(MsgType::SessionEnd, id_, seq, std::vector<std::uint8_t>{}, control_timeout_);
  AckPayload ack;
  std::string r;
  if (st == Status::Ok) st = wait_ack(MsgType::SessionEnd, seq, control_timeout_, ack, &r);
  if (reason) *reason = r;
  state_ = st == Status::Ok ? SessionState::Ended : SessionState::Failed;
  return st;
}

}  // namespace zeromoe::net
