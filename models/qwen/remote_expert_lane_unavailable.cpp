// Stand-in for remote_expert_lane.cpp on platforms without the net/ transport: the lane is always off.
#include "remote_expert_lane.hpp"

#include "graph_settings_global.hpp"
#include "logger.hpp"

namespace qwen4exp_remote {

bool enabled() {
  static const bool ignored = [] {
    if (zeromoe::graphsettings::active_settings().tun.remote_experts.value.empty()) return false;
    LOG_WARN("[OPTION-B] graph_remote_experts is ignored: the remote expert lane is only available in the Linux build\n");
    return true;
  }();
  (void)ignored;
  return false;
}
std::string set_file_path() { return {}; }
bool overlap() { return false; }
ggml_tensor *build(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int) { return nullptr; }
ggml_tensor *build_send(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int) { return nullptr; }
ggml_tensor *build_recv(ggml_context *, ggml_tensor *, ggml_tensor *, int, int) { return nullptr; }

}  // namespace qwen4exp_remote
