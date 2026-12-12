// inkling2_window.hpp -- Inkling's DSpark verify-size policy is the shared one (models/spec/window_policy.hpp):
// every size resident, cheap switching, sizes {2, 3, 4, 6} below the block plus the block.
#pragma once

#include "window_policy.hpp"

namespace inkling2 {

using WindowPolicy = zeromoe::spec::WindowPolicy;

}  // namespace inkling2
