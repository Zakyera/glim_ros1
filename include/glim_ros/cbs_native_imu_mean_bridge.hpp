#pragma once

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <glim/common/imu_integration.hpp>

namespace glim {
// Nominal-only historical bridge; delegates all integration to native GLIM.
// Incoming measurement covariance is deliberately outside this interface.
class CbsNativeImuMeanBridge {
 public:
  explicit CbsNativeImuMeanBridge(const IMUIntegrationParams& params)
      : imu_(params) {}

  void append(double stamp, const Eigen::Vector3d& acc,
              const Eigen::Vector3d& gyro) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& data = imu_.imu_data_in_queue();
    if (!std::isfinite(stamp) || !acc.allFinite() || !gyro.allFinite() ||
        (!data.empty() && stamp <= data.back()[0]))
      throw std::runtime_error("GLIM mean bridge: invalid/nonmonotonic native IMU");
    if (data.size() >= 100000)
      throw std::runtime_error("GLIM mean bridge: history capacity exceeded");
    imu_.insert_imu(stamp, acc, gyro);
  }

  void pruneBefore(double stamp) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& data = imu_.imu_data_in_queue();
    size_t n = 0;
    // Retain the predecessor needed to establish right/left boundary support.
    while (n + 1 < data.size() && data[n + 1][0] <= stamp) ++n;
    imu_.erase_imu_data(static_cast<int>(n));
  }

  double availableUntil() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& data = imu_.imu_data_in_queue();
    if (data.empty())
      throw std::runtime_error("GLIM mean bridge: no received native IMU");
    return data.back()[0];
  }

  gtsam::Pose3 between(double anchor_stamp, const gtsam::NavState& anchor,
                       const gtsam::imuBias::ConstantBias& bias,
                       double from, double to, double available_until) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto& data = imu_.imu_data_in_queue();
    if (!std::isfinite(from) || !std::isfinite(to) ||
        std::min(from, to) < anchor_stamp || std::max(from, to) > available_until)
      throw std::runtime_error("GLIM mean bridge: noncausal/invalid endpoint");
    if (from == to) return gtsam::Pose3();
    if (data.empty() || data.front()[0] > anchor_stamp ||
        data.back()[0] < std::max(from, to))
      throw std::runtime_error("GLIM mean bridge: insufficient native IMU history");
    auto pose_at = [&](double stamp) {
      if (stamp == anchor_stamp) return anchor.pose();
      int count = 0;
      imu_.integrate_imu(anchor_stamp, stamp, bias, &count);
      return imu_.integrated_measurements().predict(anchor, bias).pose();
    };
    const auto first = pose_at(from);
    return first.between(pose_at(to));
  }

 private:
  std::mutex mutex_;
  IMUIntegration imu_;
};
}  // namespace glim
