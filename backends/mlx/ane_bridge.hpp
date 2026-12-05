#pragma once

#include <string>

namespace zeromoe::mlx {

// Core ML is the only public path to the Apple Neural Engine.  The first MLX
// milestone runs the Inkling 2 graph on Metal; this bridge reports whether an
// ANE device is present and is the future home of Core ML subgraph execution.
bool ane_available();
std::string ane_device_name();

} // namespace zeromoe::mlx
