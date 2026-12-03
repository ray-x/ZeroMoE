#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include "ane_bridge.hpp"

namespace zeromoe::mlx {

bool ane_available() {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && \
    __MAC_OS_X_VERSION_MAX_ALLOWED >= 130000
  if (@available(macOS 13.0, *)) {
    for (id<MLComputeDeviceProtocol> device in MLAllComputeDevices()) {
      if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]])
        return true;
    }
  }
#endif
  return false;
}

std::string ane_device_name() {
  if (!ane_available())
    return "unavailable";
  return "Apple Neural Engine";
}

} // namespace zeromoe::mlx
