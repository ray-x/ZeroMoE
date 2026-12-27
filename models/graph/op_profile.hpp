#pragma once
// Per-operation time of a decode graph, printed once after `kSteps` steps at log level DEBUG. Every
// node is synchronized, so the totals are larger than in a normal run: use them to rank operations,
// never as a performance result. The early CPU lane allows no node callback: profile with
// graph_early_ready = false.
#include "ggml-backend.h"
#include "logger.hpp"

#include <algorithm>
#include <chrono>
#include <map>
#include <string>
#include <vector>

namespace zeromoe::graph {
class OpProfile {
 public:
  void begin(ggml_backend_sched_t sched) {
    active_ = steps_ < kSteps && Logger::instance().would_log(LogLevel::DEBUG);
    if (!active_) return;
    ggml_backend_sched_set_eval_callback(sched, &OpProfile::on_node, this);
    last_ = Clock::now();
  }

  void end(ggml_backend_sched_t sched, const char *tag) {
    if (!active_) return;
    ggml_backend_sched_set_eval_callback(sched, nullptr, nullptr);
    if (++steps_ < kSteps) return;
    std::vector<std::pair<std::string, Entry>> rows(entries_.begin(), entries_.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });
    if (rows.size() > 40) rows.resize(40);
    for (const auto &[key, e] : rows)
      LOG_DEBUG("%s %-60s %.2f ms/token, %.1f nodes/token, %.1f us each\n", tag, key.c_str(),
                e.ms / kSteps, double(e.nodes) / kSteps, 1000.0 * e.ms / e.nodes);
  }

 private:
  using Clock = std::chrono::steady_clock;
  struct Entry {
    double ms = 0;
    int nodes = 0;
  };
  static constexpr int kSteps = 30;

  static bool on_node(ggml_tensor *t, bool ask, void *data) {
    if (ask) return true;
    auto &self = *static_cast<OpProfile *>(data);
    const auto now = Clock::now();
    std::string key = ggml_op_name(t->op);
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID)
      key += std::string(" ") + ggml_type_name(t->src[0]->type);
    if (t->buffer) key += std::string(" @") + ggml_backend_buffer_name(t->buffer);
    Entry &e = self.entries_[key];
    e.ms += std::chrono::duration<double, std::milli>(now - self.last_).count();
    ++e.nodes;
    self.last_ = Clock::now();
    return true;
  }

  std::map<std::string, Entry> entries_;
  Clock::time_point last_;
  int steps_ = 0;
  bool active_ = false;
};
}  // namespace zeromoe::graph
