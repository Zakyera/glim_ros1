#pragma once

#include <memory>

namespace ros {
class NodeHandle;
}

namespace glim {

class GlimCbsBridge;

class GlimFactorGraphInspector {
 public:
  explicit GlimFactorGraphInspector(ros::NodeHandle& private_nh,
                                    const GlimCbsBridge* cbs_bridge = nullptr);
  ~GlimFactorGraphInspector();

  void shutdown();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace glim
