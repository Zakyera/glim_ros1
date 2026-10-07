#include <glim_ros/glim_factor_graph_inspector.hpp>

#include <aria_viz/visualizer_rerun.h>
#include <glim_ros/cbs_bridge.hpp>
#include <glim/odometry/callbacks.hpp>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/nonlinear/LinearContainerFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam_points/factors/linear_damping_factor.hpp>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>
#include <ros/ros.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace glim {
namespace {

constexpr char kPoseSymbol = 'x';
constexpr char kVelocitySymbol = 'v';
constexpr char kBiasSymbol = 'b';

uint64_t stampSecToNSec(const double stamp_sec) {
  if (!std::isfinite(stamp_sec) || stamp_sec <= 0.0) {
    return 0ull;
  }
  return static_cast<uint64_t>(std::llround(stamp_sec * 1.0e9));
}

std::vector<std::pair<gtsam::Point3, gtsam::Point3>> makeArrowLineSegments(
    const gtsam::Point3& origin,
    const gtsam::Point3& endpoint) {
  const Eigen::Vector3d direction = endpoint - origin;
  const double length = direction.norm();
  if (!std::isfinite(length) || length < 1e-9) {
    return {};
  }

  const Eigen::Vector3d unit = direction / length;
  Eigen::Vector3d lateral = unit.cross(Eigen::Vector3d::UnitZ());
  if (lateral.norm() < 1e-6) {
    lateral = unit.cross(Eigen::Vector3d::UnitY());
  }
  lateral.normalize();

  const double head_length = std::min(0.25 * length, 0.08);
  const double head_width = 0.55 * head_length;
  const gtsam::Point3 head_base = endpoint - head_length * unit;
  const gtsam::Point3 head_left = head_base + head_width * lateral;
  const gtsam::Point3 head_right = head_base - head_width * lateral;
  return {{origin, endpoint}, {head_left, endpoint}, {head_right, endpoint}};
}

std::string getDockerGatewayIp() {
  std::ifstream route_file("/proc/net/route");
  std::string line;
  std::getline(route_file, line);
  while (std::getline(route_file, line)) {
    std::istringstream iss(line);
    std::string iface;
    std::string destination;
    std::string gateway;
    unsigned int flags = 0u;
    if (!(iss >> iface >> destination >> gateway >> std::hex >> flags)) {
      continue;
    }
    if (destination != "00000000" || gateway.size() != 8u) {
      continue;
    }

    const unsigned long raw_gateway = std::stoul(gateway, nullptr, 16);
    std::ostringstream ip;
    ip << (raw_gateway & 0xfful) << "." << ((raw_gateway >> 8u) & 0xfful)
       << "." << ((raw_gateway >> 16u) & 0xfful) << "."
       << ((raw_gateway >> 24u) & 0xfful);
    return ip.str();
  }
  return "";
}

std::string defaultRerunHost() {
  const char* env_host = std::getenv("CBSMS_RERUN_HOST");
  if (env_host != nullptr && !std::string(env_host).empty()) {
    return env_host;
  }
  const std::string gateway_ip = getDockerGatewayIp();
  if (!gateway_ip.empty()) {
    return "rerun+http://" + gateway_ip + ":9876/proxy";
  }
  return "rerun+http://host.docker.internal:9876/proxy";
}

enum class FactorKind {
  Imu,
  BiasBetween,
  PoseBetween,
  CbsPoseBetween,
  PosePrior,
  Marginal,
  Damping,
  VelocityBetween,
  Other,
};

FactorKind classifyFactor(const gtsam::NonlinearFactor& factor) {
  if (dynamic_cast<const gtsam::ImuFactor*>(&factor) != nullptr) {
    return FactorKind::Imu;
  }
  if (dynamic_cast<const gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>*>(
          &factor) != nullptr) {
    return FactorKind::BiasBetween;
  }
  if (dynamic_cast<const gtsam::BetweenFactor<gtsam::Pose3>*>(&factor) !=
      nullptr) {
    return FactorKind::PoseBetween;
  }
  if (dynamic_cast<const gtsam::PriorFactor<gtsam::Pose3>*>(&factor) !=
      nullptr) {
    return FactorKind::PosePrior;
  }
  if (dynamic_cast<const gtsam_points::LinearDampingFactor*>(&factor) !=
      nullptr) {
    return FactorKind::Damping;
  }
  if (dynamic_cast<const gtsam::LinearContainerFactor*>(&factor) != nullptr) {
    return FactorKind::Marginal;
  }
  if (dynamic_cast<const gtsam::BetweenFactor<gtsam::Vector3>*>(&factor) !=
      nullptr) {
    return FactorKind::VelocityBetween;
  }
  return FactorKind::Other;
}

const char* factorKindName(const FactorKind kind) {
  switch (kind) {
    case FactorKind::Imu:
      return "imu_preintegration";
    case FactorKind::BiasBetween:
      return "bias_random_walk";
    case FactorKind::PoseBetween:
      return "scan_pose_between";
    case FactorKind::CbsPoseBetween:
      return "cbs_k2g_pose_between";
    case FactorKind::PosePrior:
      return "scan_pose_prior";
    case FactorKind::Marginal:
      return "marginal_prior";
    case FactorKind::Damping:
      return "initial_damping";
    case FactorKind::VelocityBetween:
      return "velocity_fallback";
    case FactorKind::Other:
      return "other";
  }
  return "other";
}

Eigen::Vector4f factorColor(const FactorKind kind) {
  switch (kind) {
    case FactorKind::Imu:
      return Eigen::Vector4f(245.f, 65.f, 55.f, 255.f);
    case FactorKind::BiasBetween:
      return Eigen::Vector4f(255.f, 205.f, 20.f, 255.f);
    case FactorKind::PoseBetween:
      return Eigen::Vector4f(0.f, 220.f, 255.f, 255.f);
    case FactorKind::CbsPoseBetween:
      return Eigen::Vector4f(255.f, 75.f, 190.f, 255.f);
    case FactorKind::PosePrior:
      return Eigen::Vector4f(255.f, 145.f, 35.f, 255.f);
    case FactorKind::Marginal:
      return Eigen::Vector4f(155.f, 89.f, 182.f, 170.f);
    case FactorKind::Damping:
      return Eigen::Vector4f(215.f, 220.f, 225.f, 240.f);
    case FactorKind::VelocityBetween:
      return Eigen::Vector4f(75.f, 220.f, 135.f, 255.f);
    case FactorKind::Other:
      return Eigen::Vector4f(150.f, 160.f, 170.f, 210.f);
  }
  return Eigen::Vector4f(150.f, 160.f, 170.f, 210.f);
}

double factorLateralSign(const FactorKind kind) {
  switch (kind) {
    case FactorKind::Imu:
      return 1.0;
    case FactorKind::BiasBetween:
      return -1.0;
    case FactorKind::PoseBetween:
      return 1.7;
    case FactorKind::CbsPoseBetween:
      return -2.2;
    case FactorKind::VelocityBetween:
      return -1.7;
    default:
      return 0.0;
  }
}

}  // namespace

class GlimFactorGraphInspector::Impl {
 public:
  explicit Impl(ros::NodeHandle& private_nh,
                const GlimCbsBridge* cbs_bridge)
      : cbs_bridge_(cbs_bridge) {
    private_nh.param<bool>(
        "glim_factor_graph_inspector_enable", enabled_, false);
    private_nh.param<int>(
        "glim_factor_graph_inspector_stride", publish_stride_, 5);
    private_nh.param<int>(
        "glim_dcreg_visualization_stride",
        dcreg_publish_stride_,
        5);
    private_nh.param<int>("glim_factor_graph_inspector_context_windows",
                          context_windows_,
                          2);
    private_nh.param<bool>(
        "glim_factor_graph_inspector_full_history_enable",
        full_history_enable_,
        false);
    private_nh.param<std::string>("glim_factor_graph_inspector_recording_id",
                                  recording_id_,
                                  "");
    private_nh.param<std::string>(
        "glim_factor_graph_inspector_host", rerun_host_, "auto");
    private_nh.param<std::string>(
        "glim_factor_graph_inspector_entity_prefix", entity_prefix_, "glim");
    while (!entity_prefix_.empty() && entity_prefix_.front() == '/') {
      entity_prefix_.erase(entity_prefix_.begin());
    }
    while (!entity_prefix_.empty() && entity_prefix_.back() == '/') {
      entity_prefix_.pop_back();
    }
    if (entity_prefix_.empty()) {
      entity_prefix_ = "glim";
    }
    publish_stride_ = std::max(1, publish_stride_);
    dcreg_publish_stride_ = std::max(1, dcreg_publish_stride_);
    context_windows_ = std::max(1, context_windows_);
    if (!enabled_) {
      return;
    }

    if (recording_id_.empty()) {
      ros::param::param<std::string>(
          "/cbsms/rerun_recording_id", recording_id_, "");
    }
    if (recording_id_.empty()) {
      recording_id_ = "glim_factor_graph_inspector";
    }
    if (rerun_host_.empty() || rerun_host_ == "auto") {
      rerun_host_ = defaultRerunHost();
    }
    visualizer_ = std::make_unique<aria::viz::VisualizerRerun>(
        aria::viz::VisualizerRerun::Params(
            "cbsms", recording_id_, rerun_host_));

    using std::placeholders::_1;
    using std::placeholders::_2;
    using std::placeholders::_3;
    using std::placeholders::_4;
    using std::placeholders::_5;
    update_callback_id_ = OdometryEstimationCallbacks::on_smoother_update.add(
        std::bind(&Impl::onSmootherUpdate, this, _1, _2, _3, _4, _5));
    finish_callback_id_ =
        OdometryEstimationCallbacks::on_smoother_update_finish.add(
            std::bind(&Impl::onSmootherUpdateFinish, this, _1));
    dcreg_callback_id_ =
        OdometryEstimationCallbacks::on_scan_dcreg_diagnostics.add(
            std::bind(&Impl::onScanDcregDiagnostics, this, _1));
    callbacks_registered_ = true;

    ROS_INFO_STREAM("GLIM factor graph inspector enabled. recording_id='"
                    << recording_id_ << "', stride=" << publish_stride_
                    << ", dcreg_stride=" << dcreg_publish_stride_
                    << ", context_windows=" << context_windows_
                    << ", full_history="
                    << (full_history_enable_ ? "true" : "false")
                    << ", entity_prefix='" << entity_prefix_ << "'.");
  }

  ~Impl() { shutdown(); }

  void shutdown() {
    if (!callbacks_registered_) {
      return;
    }
    OdometryEstimationCallbacks::on_smoother_update.remove(
        update_callback_id_);
    OdometryEstimationCallbacks::on_smoother_update_finish.remove(
        finish_callback_id_);
    OdometryEstimationCallbacks::on_scan_dcreg_diagnostics.remove(
        dcreg_callback_id_);
    callbacks_registered_ = false;
  }

 private:
  using Smoother =
      gtsam_points::IncrementalFixedLagSmootherExtWithFallback;

  void onSmootherUpdate(Smoother&,
                        gtsam::NonlinearFactorGraph&,
                        gtsam::Values&,
                        std::map<std::uint64_t, double>& new_stamps,
                        gtsam::FactorIndices&) {
    for (const auto& key_stamp : new_stamps) {
      const gtsam::Symbol symbol(key_stamp.first);
      if (symbol.chr() != kPoseSymbol) {
        continue;
      }
      if (!have_latest_pose_ || symbol.index() >= latest_pose_index_) {
        latest_pose_index_ = symbol.index();
        latest_stamp_sec_ = key_stamp.second;
        have_latest_pose_ = true;
      }
    }
  }

  void onSmootherUpdateFinish(Smoother& smoother) {
    if (!enabled_ || !visualizer_ || !have_latest_pose_ ||
        latest_pose_index_ == last_published_pose_index_ ||
        latest_pose_index_ % static_cast<uint64_t>(publish_stride_) != 0u) {
      return;
    }

    try {
      publishSnapshot(smoother);
      last_published_pose_index_ = latest_pose_index_;
    } catch (const std::exception& error) {
      ROS_WARN_STREAM_THROTTLE(
          1.0, "GLIM factor graph inspector failed: " << error.what());
    }
  }

  void onScanDcregDiagnostics(
      const ScanDcregDiagnostics& diagnostics) {
    if (!enabled_ || !visualizer_) {
      return;
    }
    if (diagnostics.frame_index %
            static_cast<std::size_t>(dcreg_publish_stride_) !=
        0u) {
      return;
    }

    try {
      const uint64_t stamp_nsec =
          stampSecToNSec(diagnostics.stamp_sec);
      if (stamp_nsec > 0ull) {
        visualizer_->setTimeNSec(stamp_nsec);
      }

      const ScanDcregSchurDiagnostics& schur =
          diagnostics.aggregate_schur;
      const std::string root = "glim/dcreg_health/";
      visualizer_->drawScalar(root + "status/valid",
                              diagnostics.valid ? 1.0 : 0.0);
      visualizer_->drawScalar(
          root + "status/reference_ready",
          diagnostics.reference_ready ? 1.0 : 0.0);
      visualizer_->drawScalar(
          root + "status/health_available",
          diagnostics.health_available ? 1.0 : 0.0);
      visualizer_->drawScalar(
          root + "status/registration_converged",
          diagnostics.registration_converged ? 1.0 : 0.0);
      visualizer_->drawScalar(
          root + "status/linear_solve_success",
          diagnostics.linear_solve_success ? 1.0 : 0.0);
      visualizer_->drawScalar(
          root + "status/code",
          static_cast<double>(static_cast<int>(schur.status)));
      visualizer_->drawScalar(
          root + "status/rotation_negative_eigenvalues",
          static_cast<double>(
              schur.rotation_indefinite_eigenvalues));
      visualizer_->drawScalar(
          root + "status/translation_negative_eigenvalues",
          static_cast<double>(
              schur.translation_indefinite_eigenvalues));
      visualizer_->drawScalar(
          root + "rank/eliminated_translation_block",
          static_cast<double>(schur.translation_block_rank));
      visualizer_->drawScalar(
          root + "rank/eliminated_rotation_block",
          static_cast<double>(schur.rotation_block_rank));
      visualizer_->drawScalar(root + "condition/rotation",
                              schur.rotation_condition_ratios.maxCoeff());
      visualizer_->drawScalar(root + "condition/translation",
                              schur.translation_condition_ratios.maxCoeff());
      visualizer_->drawScalar(root + "condition/threshold",
                              schur.condition_threshold);
      visualizer_->drawScalar(
          root + "support/aggregate_hessian_trace",
          diagnostics.aggregate_hessian.trace);
      visualizer_->drawScalar(
          root + "support/aggregate_trace_per_source_point",
          diagnostics.aggregate_hessian.trace_per_source_point);
      visualizer_->drawScalar(
          root + "support/source_point_count",
          static_cast<double>(diagnostics.source_point_count));
      visualizer_->drawScalar(
          root + "runtime/evaluation_ms",
          diagnostics.evaluation_time_ms);

      static const std::array<const char*, 3> mode_names = {
          "aligned_mode_0", "aligned_mode_1", "aligned_mode_2"};
      static const std::array<const char*, 3> rotation_axis_names = {
          "local_rx", "local_ry", "local_rz"};
      static const std::array<const char*, 3> translation_axis_names = {
          "local_tx", "local_ty", "local_tz"};
      for (int i = 0; i < 3; ++i) {
        visualizer_->drawScalar(
            root + "eigenvalue/aligned_rotation/" + mode_names[i],
            schur.aligned_rotation_eigenvalues[i]);
        visualizer_->drawScalar(
            root + "eigenvalue/aligned_translation/" + mode_names[i],
            schur.aligned_translation_eigenvalues[i]);
        visualizer_->drawScalar(
            root + "condition_ratio/rotation/" + mode_names[i],
            schur.rotation_condition_ratios[i]);
        visualizer_->drawScalar(
            root + "condition_ratio/translation/" + mode_names[i],
            schur.translation_condition_ratios[i]);
        visualizer_->drawScalar(
            root + "absolute_mask/rotation/" + mode_names[i],
            static_cast<double>(
                schur.absolute_rotation_degenerate_mask[i]));
        visualizer_->drawScalar(
            root + "absolute_mask/translation/" + mode_names[i],
            static_cast<double>(
                schur.absolute_translation_degenerate_mask[i]));
        visualizer_->drawScalar(
            root + "relative_mask/rotation/" + mode_names[i],
            static_cast<double>(
                diagnostics.relative_rotation_degraded_mask[i]));
        visualizer_->drawScalar(
            root + "relative_mask/translation/" + mode_names[i],
            static_cast<double>(
                diagnostics.relative_translation_degraded_mask[i]));
        visualizer_->drawScalar(
            root + "health/raw_rotation/" + mode_names[i],
            diagnostics.rotation_health_raw[i]);
        visualizer_->drawScalar(
            root + "health/raw_translation/" + mode_names[i],
            diagnostics.translation_health_raw[i]);
        visualizer_->drawScalar(
            root + "health/smoothed_rotation/" + mode_names[i],
            diagnostics.rotation_health_smoothed[i]);
        visualizer_->drawScalar(
            root + "health/smoothed_translation/" + mode_names[i],
            diagnostics.translation_health_smoothed[i]);
        visualizer_->drawScalar(
            root + "reference/rotation/" + mode_names[i],
            diagnostics.rotation_reference_ratios[i]);
        visualizer_->drawScalar(
            root + "reference/translation/" + mode_names[i],
            diagnostics.translation_reference_ratios[i]);
        visualizer_->drawScalar(
            root + "interpretation/rotation_alignment_confidence/" +
                mode_names[i],
            schur.rotation_alignment_confidence[i]);
        visualizer_->drawScalar(
            root + "interpretation/translation_alignment_confidence/" +
                mode_names[i],
            schur.translation_alignment_confidence[i]);
        visualizer_->drawScalar(
            root + "interpretation/rotation_cluster/" + mode_names[i],
            static_cast<double>(
                schur.rotation_spectral_cluster_flags[i]));
        visualizer_->drawScalar(
            root + "interpretation/translation_cluster/" + mode_names[i],
            static_cast<double>(
                schur.translation_spectral_cluster_flags[i]));
        for (int mode = 0; mode < 3; ++mode) {
          visualizer_->drawScalar(
              root + "contribution/rotation/" +
                  rotation_axis_names[i] + "/" + mode_names[mode],
              schur.rotation_axis_contribution_ratios(i, mode));
          visualizer_->drawScalar(
              root + "contribution/translation/" +
                  translation_axis_names[i] + "/" + mode_names[mode],
              schur.translation_axis_contribution_ratios(i, mode));
        }
      }
      for (const auto& factor : diagnostics.per_factor) {
        const std::string factor_root =
            root + "support/factor_" +
            std::to_string(factor.factor_index) + "/";
        visualizer_->drawScalar(
            factor_root + "resolution", factor.resolution);
        visualizer_->drawScalar(
            factor_root + "inlier_count",
            static_cast<double>(factor.inlier_count));
        visualizer_->drawScalar(
            factor_root + "inlier_fraction",
            factor.inlier_fraction);
        visualizer_->drawScalar(
            factor_root + "initial_cost", factor.initial_cost);
        visualizer_->drawScalar(
            factor_root + "final_cost", factor.final_cost);
        visualizer_->drawScalar(
            factor_root + "hessian_trace", factor.hessian.trace);
      }

      const std::string spatial_root = root + "spatial";
      visualizer_->rec()->log(spatial_root, rerun::Clear(true));
      if (!diagnostics.valid) {
        return;
      }

      const gtsam::Point3 pose_origin =
          diagnostics.T_world_imu.translation();
      const Eigen::Matrix3d world_rotation =
          diagnostics.T_world_imu.linear();
      const gtsam::Point3 rotation_origin =
          pose_origin + 0.10 * world_rotation.col(2);
      const gtsam::Point3 translation_origin =
          pose_origin - 0.10 * world_rotation.col(2);
      const std::array<Eigen::Vector4f, 3> mode_colors = {
          Eigen::Vector4f(255.f, 70.f, 85.f, 255.f),
          Eigen::Vector4f(255.f, 185.f, 45.f, 255.f),
          Eigen::Vector4f(90.f, 150.f, 255.f, 255.f)};
      const double arrow_length = 0.55;

      visualizer_->drawPoints(
          spatial_root + "/origin",
          {pose_origin},
          Eigen::Vector4f(255.f, 255.f, 255.f, 255.f),
          std::vector<float>{8.0f},
          {"DCReg local tangent origin x" +
           std::to_string(diagnostics.frame_index)},
          false);
      for (int mode = 0; mode < 3; ++mode) {
        if (schur.absolute_rotation_degenerate_mask[mode] != 0) {
          const Eigen::Vector3d world_direction =
              world_rotation *
              schur.aligned_rotation_basis.col(mode);
          const gtsam::Point3 endpoint =
              rotation_origin + arrow_length * world_direction;
          std::ostringstream label;
          label << "weak rotation mode " << mode << " local=["
                << schur.aligned_rotation_basis(0, mode) << ","
                << schur.aligned_rotation_basis(1, mode) << ","
                << schur.aligned_rotation_basis(2, mode) << "]"
                << " confidence="
                << schur.rotation_alignment_confidence[mode]
                << " clustered="
                << schur.rotation_spectral_cluster_flags[mode];
          visualizer_->drawLines(
              spatial_root + "/weak_rotation/mode_" +
                  std::to_string(mode),
              makeArrowLineSegments(rotation_origin, endpoint),
              {mode_colors[mode]},
              5.0f);
          visualizer_->drawPoints(
              spatial_root + "/weak_rotation/endpoints/mode_" +
                  std::to_string(mode),
              {endpoint},
              mode_colors[mode],
              std::vector<float>{7.0f},
              {label.str()},
              false);
        }
        if (schur.absolute_translation_degenerate_mask[mode] != 0) {
          const Eigen::Vector3d world_direction =
              world_rotation *
              schur.aligned_translation_basis.col(mode);
          const gtsam::Point3 endpoint =
              translation_origin + arrow_length * world_direction;
          std::ostringstream label;
          label << "weak translation mode " << mode << " local=["
                << schur.aligned_translation_basis(0, mode) << ","
                << schur.aligned_translation_basis(1, mode) << ","
                << schur.aligned_translation_basis(2, mode) << "]"
                << " confidence="
                << schur.translation_alignment_confidence[mode]
                << " clustered="
                << schur.translation_spectral_cluster_flags[mode];
          visualizer_->drawLines(
              spatial_root + "/weak_translation/mode_" +
                  std::to_string(mode),
              makeArrowLineSegments(translation_origin, endpoint),
              {mode_colors[mode]},
              5.0f);
          visualizer_->drawPoints(
              spatial_root + "/weak_translation/endpoints/mode_" +
                  std::to_string(mode),
              {endpoint},
              mode_colors[mode],
              std::vector<float>{7.0f},
              {label.str()},
              false);
        }
      }
    } catch (const std::exception& error) {
      ROS_WARN_STREAM_THROTTLE(
          1.0, "GLIM DCReg visualization failed: " << error.what());
    }
  }

  void publishSnapshot(Smoother& smoother) {
    const gtsam::NonlinearFactorGraph& graph = smoother.getFactors();
    // This callback runs on the estimator thread.  calculateEstimate() forces
    // the GPU VGICP factors down a synchronous linearization path and can make
    // online playback lag far enough to invalidate fixed-lag CBS matching.
    // The current linearization point already contains every active key and is
    // sufficient for a diagnostic factor-graph visualization.
    const gtsam::Values& state = smoother.getLinearizationPoint();

    std::map<uint64_t, std::pair<gtsam::Key, gtsam::Pose3>> active_poses;
    size_t active_velocity_keys = 0u;
    size_t active_bias_keys = 0u;
    for (const auto& key_value : state) {
      const gtsam::Symbol symbol(key_value.key);
      if (symbol.chr() == kPoseSymbol) {
        active_poses.emplace(
            symbol.index(),
            std::make_pair(
                key_value.key, state.at<gtsam::Pose3>(key_value.key)));
      } else if (symbol.chr() == kVelocitySymbol) {
        ++active_velocity_keys;
      } else if (symbol.chr() == kBiasSymbol) {
        ++active_bias_keys;
      }
    }
    if (active_poses.empty()) {
      return;
    }

    const auto latest_active = active_poses.rbegin();
    if (trajectory_history_.empty() ||
        latest_active->first != trajectory_history_latest_index_) {
      trajectory_history_.push_back(latest_active->second.second);
      trajectory_history_latest_index_ = latest_active->first;
    }

    const auto positionForKey =
        [&](const gtsam::Key key) -> std::optional<gtsam::Point3> {
      const gtsam::Symbol symbol(key);
      if (symbol.chr() != kPoseSymbol && symbol.chr() != kVelocitySymbol &&
          symbol.chr() != kBiasSymbol) {
        return std::nullopt;
      }
      const auto found = active_poses.find(symbol.index());
      if (found == active_poses.end()) {
        return std::nullopt;
      }
      return found->second.second.translation();
    };

    std::map<FactorKind,
             std::vector<std::pair<gtsam::Point3, gtsam::Point3>>>
        factor_lines;
    std::map<FactorKind, std::vector<gtsam::Point3>> factor_markers;
    std::map<FactorKind, size_t> factor_counts;
    size_t live_factors = 0u;
    size_t missing_key_references = 0u;
    std::set<gtsam::Key> unique_missing_keys;

    for (size_t slot = 0u; slot < graph.size(); ++slot) {
      if (!graph.exists(slot)) {
        continue;
      }
      const auto& factor = graph.at(slot);
      if (!factor) {
        continue;
      }
      ++live_factors;
      FactorKind kind = classifyFactor(*factor);
      if (kind == FactorKind::PoseBetween) {
        const auto* pose_between =
            dynamic_cast<const gtsam::BetweenFactor<gtsam::Pose3>*>(
                factor.get());
        const auto isotropic =
            std::dynamic_pointer_cast<gtsam::noiseModel::Isotropic>(
                pose_between->noiseModel());
        // GLIM's native scan surrogate uses Isotropic::Precision. Received
        // K2G factors use Gaussian::Covariance and can connect adjacent poses
        // when the GLIM output rate changes, so key span is not a reliable tag.
        if (!isotropic) {
          kind = FactorKind::CbsPoseBetween;
        }
      }
      ++factor_counts[kind];

      std::map<uint64_t, gtsam::Point3> endpoints;
      for (const gtsam::Key key : factor->keys()) {
        if (!state.exists(key)) {
          ++missing_key_references;
          unique_missing_keys.insert(key);
        }
        const auto position = positionForKey(key);
        if (position) {
          endpoints.emplace(gtsam::Symbol(key).index(), *position);
        }
      }
      if (endpoints.empty()) {
        continue;
      }

      if (kind == FactorKind::Marginal) {
        std::vector<gtsam::Point3> rail_points;
        rail_points.reserve(endpoints.size());
        for (const auto& index_position : endpoints) {
          gtsam::Point3 point = index_position.second;
          point.z() += 0.4;
          rail_points.push_back(point);
        }
        for (size_t i = 1u; i < rail_points.size(); ++i) {
          factor_lines[kind].emplace_back(rail_points[i - 1u], rail_points[i]);
        }
        factor_markers[kind].push_back(
            rail_points[rail_points.size() / 2u]);
        continue;
      }

      if (endpoints.size() == 1u) {
        gtsam::Point3 marker = endpoints.begin()->second;
        if (kind == FactorKind::PosePrior) {
          marker.z() += 0.18;
        } else if (kind == FactorKind::Damping) {
          marker.z() += 0.28;
        }
        factor_markers[kind].push_back(marker);
        continue;
      }

      const gtsam::Point3 from = endpoints.begin()->second;
      const gtsam::Point3 to = endpoints.rbegin()->second;
      const Eigen::Vector3d segment = to - from;
      Eigen::Vector3d lateral = segment.cross(Eigen::Vector3d::UnitZ());
      if (lateral.norm() < 1e-6) {
        lateral = segment.cross(Eigen::Vector3d::UnitY());
      }
      if (lateral.norm() < 1e-6) {
        lateral = Eigen::Vector3d::UnitX();
      } else {
        lateral.normalize();
      }
      const double offset =
          factorLateralSign(kind) * std::clamp(0.45 * segment.norm(), 0.08, 0.25);
      gtsam::Point3 midpoint = 0.5 * (from + to) + offset * lateral;
      if (kind == FactorKind::Imu) {
        midpoint.z() += 0.04;
      } else if (kind == FactorKind::BiasBetween) {
        midpoint.z() -= 0.04;
      } else if (kind == FactorKind::PoseBetween) {
        midpoint.z() += 0.12;
      } else if (kind == FactorKind::CbsPoseBetween) {
        midpoint.z() -= 0.12;
      }
      factor_lines[kind].emplace_back(from, midpoint);
      factor_lines[kind].emplace_back(midpoint, to);
      factor_markers[kind].push_back(midpoint);
    }

    const uint64_t stamp_nsec = stampSecToNSec(latest_stamp_sec_);
    if (stamp_nsec > 0ull) {
      visualizer_->setTimeNSec(stamp_nsec);
    }

    const std::string spatial_root =
        entity_prefix_ + "/factor_graph_inspector/spatial";
    visualizer_->rec()->log(spatial_root, rerun::Clear(true));

    const size_t context_limit = std::max<size_t>(
        2u,
        static_cast<size_t>(context_windows_) * active_poses.size());
    const size_t context_begin =
        !full_history_enable_ && trajectory_history_.size() > context_limit
            ? trajectory_history_.size() - context_limit
            : 0u;
    if (trajectory_history_.size() - context_begin > 1u) {
      std::vector<gtsam::Pose3> context(
          trajectory_history_.begin() +
              static_cast<std::ptrdiff_t>(context_begin),
          trajectory_history_.end());
      visualizer_->drawTrajectory(
          spatial_root + "/context/trajectory_history",
          context,
          Eigen::Vector4f(170.f, 176.f, 186.f, 150.f),
          2.0f);
    }

    std::vector<gtsam::Point3> active_points;
    std::vector<std::string> active_labels;
    std::vector<std::pair<gtsam::Point3, gtsam::Point3>> active_chain;
    for (const auto& index_pose : active_poses) {
      active_points.push_back(index_pose.second.second.translation());
      active_labels.push_back(gtsam::DefaultKeyFormatter(index_pose.second.first));
      if (active_points.size() > 1u) {
        active_chain.emplace_back(active_points[active_points.size() - 2u],
                                  active_points.back());
      }
    }
    visualizer_->drawPoints(spatial_root + "/states/active_poses",
                            active_points,
                            Eigen::Vector4f(65.f, 105.f, 225.f, 255.f),
                            std::vector<float>(active_points.size(), 6.0f),
                            active_labels,
                            false);
    visualizer_->drawLines(spatial_root + "/states/active_pose_chain",
                           active_chain,
                           {Eigen::Vector4f(110.f, 150.f, 255.f, 170.f)},
                           1.5f);
    const auto& latest_pose = latest_active->second;
    visualizer_->drawPoints(
        spatial_root + "/states/latest_pose",
        {latest_pose.second.translation()},
        Eigen::Vector4f(255.f, 255.f, 255.f, 255.f),
        std::vector<float>{9.0f},
        {gtsam::DefaultKeyFormatter(latest_pose.first) + " latest"},
        false);
    const gtsam::Point3 latest_origin = latest_pose.second.translation();
    const Eigen::Matrix3d latest_rotation =
        latest_pose.second.rotation().matrix();
    const double latest_axis_length = 0.2;
    visualizer_->drawLines(
        spatial_root + "/states/latest_pose_axes/x",
        {{latest_origin,
          latest_origin + latest_axis_length * latest_rotation.col(0)}},
        {Eigen::Vector4f(255.f, 65.f, 80.f, 255.f)},
        4.0f);
    visualizer_->drawLines(
        spatial_root + "/states/latest_pose_axes/y",
        {{latest_origin,
          latest_origin + latest_axis_length * latest_rotation.col(1)}},
        {Eigen::Vector4f(60.f, 220.f, 110.f, 255.f)},
        4.0f);
    visualizer_->drawLines(
        spatial_root + "/states/latest_pose_axes/z",
        {{latest_origin,
          latest_origin + latest_axis_length * latest_rotation.col(2)}},
        {Eigen::Vector4f(85.f, 130.f, 255.f, 255.f)},
        4.0f);

    if (cbs_bridge_) {
      const GlimCbsBridge::PoseMergeDiagnostic merge =
          cbs_bridge_->poseMergeDiagnostic();
      if (merge.valid && state.exists(merge.from_pose_key) &&
          state.exists(merge.to_pose_key)) {
        const gtsam::Pose3 anchor =
            state.at<gtsam::Pose3>(merge.from_pose_key);
        const gtsam::Pose3 local_pose =
            anchor.compose(merge.local_relative_before);
        const gtsam::Pose3 external_pose =
            anchor.compose(merge.external_relative);
        const gtsam::Pose3 final_pose =
            anchor.compose(merge.final_relative_after);
        const gtsam::Point3 origin = anchor.translation();
        const std::string edge_label =
            gtsam::DefaultKeyFormatter(merge.from_pose_key) + "->" +
            gtsam::DefaultKeyFormatter(merge.to_pose_key);
        const std::string merge_root = spatial_root + "/cbs_merge";
        const Eigen::Vector4f local_color(255.f, 156.f, 45.f, 255.f);
        const Eigen::Vector4f external_color(255.f, 65.f, 180.f, 255.f);
        const Eigen::Vector4f final_color(55.f, 220.f, 125.f, 255.f);

        visualizer_->drawLines(
            merge_root + "/arrows/local_before",
            makeArrowLineSegments(origin, local_pose.translation()),
            {local_color},
            6.0f);
        visualizer_->drawLines(
            merge_root + "/arrows/external_k2g",
            makeArrowLineSegments(origin, external_pose.translation()),
            {external_color},
            6.0f);
        visualizer_->drawLines(
            merge_root + "/arrows/final_after",
            makeArrowLineSegments(origin, final_pose.translation()),
            {final_color},
            6.0f);
        visualizer_->drawPoints(
            merge_root + "/origin",
            {origin},
            Eigen::Vector4f(255.f, 255.f, 255.f, 255.f),
            std::vector<float>{8.0f},
            {"Merge origin " +
             gtsam::DefaultKeyFormatter(merge.from_pose_key)},
            false);
        visualizer_->drawPoints(
            merge_root + "/endpoints/local_before",
            {local_pose.translation()},
            local_color,
            std::vector<float>{9.0f},
            {"GLIM local before " + edge_label},
            false);
        visualizer_->drawPoints(
            merge_root + "/endpoints/external_k2g",
            {external_pose.translation()},
            external_color,
            std::vector<float>{9.0f},
            {"External K2G " + edge_label},
            false);
        visualizer_->drawPoints(
            merge_root + "/endpoints/final_after",
            {final_pose.translation()},
            final_color,
            std::vector<float>{9.0f},
            {"Final optimized " + edge_label},
            false);
        visualizer_->drawTf(
            merge_root + "/frames/local_before", local_pose, 0.12f);
        visualizer_->drawTf(
            merge_root + "/frames/external_k2g", external_pose, 0.12f);
        visualizer_->drawTf(
            merge_root + "/frames/final_after", final_pose, 0.12f);
      }
    }

    for (const FactorKind kind : {FactorKind::Imu,
                                  FactorKind::BiasBetween,
                                  FactorKind::PoseBetween,
                                  FactorKind::CbsPoseBetween,
                                  FactorKind::PosePrior,
                                  FactorKind::Marginal,
                                  FactorKind::Damping,
                                  FactorKind::VelocityBetween,
                                  FactorKind::Other}) {
      const std::string factor_path =
          spatial_root + "/factors/" + factorKindName(kind);
      const float width = kind == FactorKind::Imu
                              ? 4.0f
                              : (kind == FactorKind::BiasBetween ? 3.0f : 2.5f);
      visualizer_->drawLines(
          factor_path, factor_lines[kind], {factorColor(kind)}, width);
      visualizer_->drawPoints(
          spatial_root + "/factor_markers/" + factorKindName(kind),
          factor_markers[kind],
          factorColor(kind),
          kind == FactorKind::Marginal ? 8.0f : 5.0f,
          false);
    }

    const std::string counts =
        entity_prefix_ + "/factor_graph_inspector/counts/";
    const size_t tombstones = graph.size() >= live_factors
                                  ? graph.size() - live_factors
                                  : 0u;
    const auto drawCount = [&](const std::string& name, const size_t value) {
      visualizer_->drawScalar(counts + name, static_cast<double>(value));
    };
    drawCount("raw_factor_slots", graph.size());
    drawCount("live_factors", live_factors);
    drawCount("tombstone_slots", tombstones);
    drawCount("state_values", state.size());
    drawCount("active_pose_keys", active_poses.size());
    drawCount("active_velocity_keys", active_velocity_keys);
    drawCount("active_bias_keys", active_bias_keys);
    drawCount("imu_factors", factor_counts[FactorKind::Imu]);
    drawCount("bias_between_factors", factor_counts[FactorKind::BiasBetween]);
    drawCount("scan_pose_between_factors",
              factor_counts[FactorKind::PoseBetween]);
    drawCount("cbs_k2g_pose_between_factors",
              factor_counts[FactorKind::CbsPoseBetween]);
    drawCount("scan_pose_prior_factors", factor_counts[FactorKind::PosePrior]);
    drawCount("marginal_factors", factor_counts[FactorKind::Marginal]);
    drawCount("damping_factors", factor_counts[FactorKind::Damping]);
    drawCount("velocity_fallback_factors",
              factor_counts[FactorKind::VelocityBetween]);
    drawCount("other_factors", factor_counts[FactorKind::Other]);
    drawCount("missing_key_references", missing_key_references);
    drawCount("unique_missing_keys", unique_missing_keys.size());
    drawCount("trajectory_history_poses", trajectory_history_.size());
    drawCount("context_poses_drawn",
              trajectory_history_.size() - context_begin);

    ROS_INFO_STREAM(std::setprecision(12)
                    << "GLIM_FACTOR_GRAPH_INSPECTOR_ROW,"
                    << latest_stamp_sec_ << "," << latest_pose_index_ << ","
                    << graph.size() << "," << live_factors << ","
                    << tombstones << "," << state.size() << ","
                    << active_poses.size() << "," << active_velocity_keys
                    << "," << active_bias_keys << ","
                    << factor_counts[FactorKind::Imu] << ","
                    << factor_counts[FactorKind::BiasBetween] << ","
                    << factor_counts[FactorKind::PoseBetween] << ","
                    << factor_counts[FactorKind::CbsPoseBetween] << ","
                    << factor_counts[FactorKind::PosePrior] << ","
                    << factor_counts[FactorKind::Marginal] << ","
                    << factor_counts[FactorKind::Damping] << ","
                    << factor_counts[FactorKind::VelocityBetween] << ","
                    << factor_counts[FactorKind::Other] << ","
                    << missing_key_references << ","
                    << unique_missing_keys.size());
  }

 private:
  bool enabled_ = false;
  bool callbacks_registered_ = false;
  int publish_stride_ = 5;
  int dcreg_publish_stride_ = 5;
  int context_windows_ = 2;
  bool full_history_enable_ = false;
  int update_callback_id_ = -1;
  int finish_callback_id_ = -1;
  int dcreg_callback_id_ = -1;
  std::string recording_id_;
  std::string rerun_host_;
  std::string entity_prefix_ = "glim";
  const GlimCbsBridge* cbs_bridge_ = nullptr;
  std::unique_ptr<aria::viz::VisualizerRerun> visualizer_;
  bool have_latest_pose_ = false;
  uint64_t latest_pose_index_ = 0u;
  uint64_t last_published_pose_index_ =
      std::numeric_limits<uint64_t>::max();
  uint64_t trajectory_history_latest_index_ =
      std::numeric_limits<uint64_t>::max();
  double latest_stamp_sec_ = 0.0;
  std::vector<gtsam::Pose3> trajectory_history_;
};

GlimFactorGraphInspector::GlimFactorGraphInspector(
    ros::NodeHandle& private_nh,
    const GlimCbsBridge* cbs_bridge)
    : impl_(std::make_unique<Impl>(private_nh, cbs_bridge)) {}

GlimFactorGraphInspector::~GlimFactorGraphInspector() { shutdown(); }

void GlimFactorGraphInspector::shutdown() {
  if (impl_) {
    impl_->shutdown();
  }
}

}  // namespace glim
