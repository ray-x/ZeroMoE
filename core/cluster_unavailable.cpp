// Stand-in for cluster_range_net.cpp on platforms without the net/ transport (epoll, eventfd, io_uring).
#include "engine_runner.hpp"

std::expected<void, std::string> EngineRunner::run_net_worker() {
  return std::unexpected("cluster mode (--cluster-serve) is only available in the Linux build");
}

std::expected<void, std::string> EngineRunner::run_net_master() {
  return std::unexpected("cluster mode (--cluster-connect) is only available in the Linux build");
}
