#include <glim_ros/cbs_bridge.hpp>

#include <aria_viz/visualizer_rerun.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/dataset.h>
#include <gtsam/nonlinear/ISAM2Params.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>
#include <glim/odometry/callbacks.hpp>
#include <glim/util/config.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace glim {
namespace {

using gtsam::symbol_shorthand::X;

constexpr double kMinQuaternionNorm = 1e-9;
constexpr size_t kNsecPerSec = 1000000000ull;

uint64_t stampToNSec(const ros::Time& stamp) {
  return static_cast<uint64_t>(stamp.sec) * kNsecPerSec +
         static_cast<uint64_t>(stamp.nsec);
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
  if (env_host != nullptr && std::string(env_host).empty() == false) {
    return env_host;
  }

  const std::string gateway_ip = getDockerGatewayIp();
  if (!gateway_ip.empty()) {
    return "rerun+http://" + gateway_ip + ":9876/proxy";
  }
  return "rerun+http://host.docker.internal:9876/proxy";
}

std::string makeRerunRecordingId(const std::string& prefix) {
  const std::time_t now = std::time(nullptr);
  std::tm local_time;
  localtime_r(&now, &local_time);

  char buffer[32];
  std::strftime(buffer, sizeof(buffer), "%Y%m%d_%H%M%S", &local_time);
  return prefix + "_" + buffer;
}

bool finitePose(const gtsam::Pose3& pose) {
  return pose.matrix().allFinite();
}

}  // namespace

class GlimCbsBridge::RerunImpl {
 public:
  RerunImpl(const std::string& recording_id, const std::string& host)
      : visualizer(aria::viz::VisualizerRerun::Params(
            "cbsms", recording_id, host)) {}

  aria::viz::VisualizerRerun visualizer;
};

GlimCbsBridge::GlimCbsBridge(ros::NodeHandle& private_nh) : nh_(private_nh) {
  configure(private_nh);
  if (!enabled_) {
    return;
  }

  gtsam::ISAM2Params isam2_params;
  isam2_params.findUnusedFactorSlots = true;
  isam2_params.relinearizeSkip = 1;
  isam2_params.setRelinearizeThreshold(0.1);

  cbs::BPSAM::Params bpsam_params;
  bpsam_params.robot_id = self_agent_id_;
  bpsam_params.sam_params_ = isam2_params;
  bpsam_params.reject_first_message = false;
  bpsam_params.use_temporary_cbs_linear_factors = true;
  bpsam_params.temporary_linear_already_applied_gate_enable = true;
  bpsam_params.gbp_update_params.enable_soft_reset = true;
  bpsam_params.gbp_update_params.d_reset = 0.1;
  sidecar_ = std::make_unique<cbs::IncrementalFixedLagBpsamSmoother>(
      smoother_lag_sec_, bpsam_params);

  belief_sub_ = nh_.subscribe<liorf::pose_odom_belief_array>(
      belief_in_topic_,
      50,
      &GlimCbsBridge::beliefCallback,
      this,
      ros::TransportHints().tcpNoDelay());
  belief_pub_ =
      nh_.advertise<liorf::pose_odom_belief_array>(belief_out_topic_, 50);
  odom_pub_ = nh_.advertise<nav_msgs::Odometry>(odometry_topic_, 10);
  if (receive_start_delay_sec_ > 0.0) {
    clock_sub_ = nh_.subscribe<rosgraph_msgs::Clock>(
        "/clock",
        10,
        &GlimCbsBridge::clockCallback,
        this,
        ros::TransportHints().tcpNoDelay());
  }

  initRerun();
  registerCallbacks();

  ROS_INFO_STREAM("GLIM CBS bridge enabled. mode="
                  << (mode_ == Mode::Inject ? "inject" : "observe_only")
                  << ", self_agent=" << static_cast<char>(self_agent_id_)
                  << ", peer_agent=" << static_cast<char>(peer_agent_id_)
                  << ", in='" << belief_in_topic_ << "', out='"
                  << belief_out_topic_ << "', odom='" << odometry_topic_
                  << "', sender_mode='" << sender_mode_ << "'.");
}

GlimCbsBridge::~GlimCbsBridge() {
  shutdown();
}

void GlimCbsBridge::shutdown() {
  if (callbacks_registered_) {
    OdometryEstimationCallbacks::on_smoother_update.remove(
        smoother_update_callback_id_);
    OdometryEstimationCallbacks::on_smoother_update_finish.remove(
        smoother_update_finish_callback_id_);
    callbacks_registered_ = false;
  }
  belief_sub_.shutdown();
  clock_sub_.shutdown();
}

void GlimCbsBridge::configure(ros::NodeHandle& private_nh) {
  private_nh.param<bool>("glim_cbs_bridge_enable", enabled_, false);
  std::string mode = "observe_only";
  private_nh.param<std::string>("glim_cbs_mode", mode, mode);
  if (mode == "inject") {
    mode_ = Mode::Inject;
  } else {
    mode_ = Mode::ObserveOnly;
  }

  std::string self_agent = "g";
  std::string peer_agent = "k";
  private_nh.param<std::string>("glim_cbs_self_agent_id",
                                self_agent,
                                self_agent);
  private_nh.param<std::string>("glim_cbs_peer_agent_id",
                                peer_agent,
                                peer_agent);
  self_agent_id_ = parseAgentId(self_agent, self_agent_id_);
  peer_agent_id_ = parseAgentId(peer_agent, peer_agent_id_);

  private_nh.param<std::string>("glim_cbs_odom_belief_in_topic",
                                belief_in_topic_,
                                belief_in_topic_);
  private_nh.param<std::string>("glim_cbs_odom_belief_out_topic",
                                belief_out_topic_,
                                belief_out_topic_);
  private_nh.param<std::string>(
      "glim_cbs_odometry_topic", odometry_topic_, odometry_topic_);
  private_nh.param<std::string>("glim_cbs_frame_id", frame_id_, frame_id_);
  private_nh.param<std::string>(
      "glim_cbs_child_frame_id", child_frame_id_, child_frame_id_);
  private_nh.param<std::string>(
      "glim_cbs_odom_sender_mode", sender_mode_, sender_mode_);

  try {
    Config config(GlobalConfig::get_config_path("config_odometry"));
    smoother_lag_sec_ =
        config.param<double>("odometry_estimation", "smoother_lag", 5.0);
  } catch (const std::exception&) {
    smoother_lag_sec_ = 5.0;
  }
  private_nh.param<double>(
      "glim_cbs_smoother_lag_sec", smoother_lag_sec_, smoother_lag_sec_);
  private_nh.param<double>("glim_cbs_belief_timestamp_tolerance_sec",
                           timestamp_tolerance_sec_,
                           timestamp_tolerance_sec_);
  private_nh.param<double>("glim_cbs_belief_receive_start_delay_sec",
                           receive_start_delay_sec_,
                           receive_start_delay_sec_);
  private_nh.param<double>("glim_cbs_odom_unmatched_retry_max_age_sec",
                           unmatched_retry_max_age_sec_,
                           unmatched_retry_max_age_sec_);
  int retry_max_beliefs = static_cast<int>(unmatched_retry_max_beliefs_);
  private_nh.param<int>("glim_cbs_odom_unmatched_retry_max_beliefs",
                        retry_max_beliefs,
                        retry_max_beliefs);
  unmatched_retry_max_beliefs_ =
      retry_max_beliefs > 0 ? static_cast<size_t>(retry_max_beliefs) : 0u;
  private_nh.param<int>("glim_cbs_belief_exchange_window_size",
                        belief_exchange_window_size_,
                        belief_exchange_window_size_);
  private_nh.param<double>("glim_cbs_k2g_odom_factor_covariance_scale",
                           covariance_scale_,
                           covariance_scale_);
  private_nh.param<double>(
      "glim_cbs_odom_relax_factor", relax_factor_, relax_factor_);
  int max_trajectory_len = static_cast<int>(max_trajectory_len_);
  private_nh.param<int>(
      "glim_cbs_rerun_max_trajectory_len", max_trajectory_len, max_trajectory_len);
  max_trajectory_len_ = std::max(2, max_trajectory_len);

  private_nh.param<bool>(
      "glim_cbs_rerun_visualizer_enable", rerun_enable_, false);
  private_nh.param<double>("glim_cbs_rerun_uncertainty_scale",
                           rerun_uncertainty_scale_,
                           rerun_uncertainty_scale_);
  if (!std::isfinite(rerun_uncertainty_scale_) ||
      rerun_uncertainty_scale_ <= 0.0) {
    rerun_uncertainty_scale_ = 1.25;
  }
  private_nh.param<std::string>(
      "glim_cbs_rerun_recording_id", rerun_recording_id_, "");
  private_nh.param<std::string>(
      "glim_cbs_rerun_host", rerun_host_, rerun_host_);

  if (!std::isfinite(smoother_lag_sec_) || smoother_lag_sec_ <= 0.0) {
    smoother_lag_sec_ = 5.0;
  }
  if (!std::isfinite(timestamp_tolerance_sec_) ||
      timestamp_tolerance_sec_ <= 0.0) {
    timestamp_tolerance_sec_ = 0.12;
  }
  if (!std::isfinite(receive_start_delay_sec_) ||
      receive_start_delay_sec_ < 0.0) {
    receive_start_delay_sec_ = 0.0;
  }
  if (!std::isfinite(unmatched_retry_max_age_sec_) ||
      unmatched_retry_max_age_sec_ < 0.0) {
    unmatched_retry_max_age_sec_ = 5.0;
  }
  if (!std::isfinite(covariance_scale_) || covariance_scale_ <= 0.0) {
    covariance_scale_ = 1.0;
  }
  if (belief_exchange_window_size_ < 2) {
    belief_exchange_window_size_ = 2;
  }
  if (sender_mode_ != "adjacent_window" && sender_mode_ != "latest_edge" &&
      sender_mode_ != "new_edge_once") {
    ROS_WARN_STREAM("Invalid glim_cbs_odom_sender_mode='"
                    << sender_mode_
                    << "'; falling back to adjacent_window.");
    sender_mode_ = "adjacent_window";
  }
}

void GlimCbsBridge::registerCallbacks() {
  using std::placeholders::_1;
  using std::placeholders::_2;
  using std::placeholders::_3;
  using std::placeholders::_4;
  smoother_update_callback_id_ =
      OdometryEstimationCallbacks::on_smoother_update.add(
          std::bind(&GlimCbsBridge::onSmootherUpdate,
                    this,
                    _1,
                    _2,
                    _3,
                    _4));
  smoother_update_finish_callback_id_ =
      OdometryEstimationCallbacks::on_smoother_update_finish.add(
          std::bind(&GlimCbsBridge::onSmootherUpdateFinish, this, _1));
  callbacks_registered_ = true;
}

void GlimCbsBridge::beliefCallback(
    const liorf::pose_odom_belief_arrayConstPtr& msg) {
  if (!msg || !enabled_) {
    return;
  }

  if (receive_start_delay_sec_ > 0.0 && !receive_gate_reference_set_) {
    const double stamp_sec = msg->header.stamp.toSec();
    if (std::isfinite(stamp_sec) && stamp_sec > 0.0) {
      receive_gate_reference_stamp_sec_ = stamp_sec;
      receive_gate_reference_set_ = true;
      ROS_INFO_STREAM(std::fixed << std::setprecision(9)
                      << "GLIM CBS receive gate reference stamp="
                      << receive_gate_reference_stamp_sec_
                      << ", accepting beliefs after "
                      << receive_gate_reference_stamp_sec_ +
                             receive_start_delay_sec_);
    }
  }

  std::deque<IncomingBelief> accepted;
  size_t dropped_by_gate = 0u;
  for (const auto& belief_msg : msg->beliefs) {
    IncomingBelief belief;
    belief.source_agent = static_cast<cbs::AgentId>(belief_msg.source_agent);
    if (belief.source_agent == self_agent_id_) {
      continue;
    }
    belief.from_pose_index = static_cast<size_t>(belief_msg.from_pose_index);
    belief.to_pose_index = static_cast<size_t>(belief_msg.to_pose_index);
    belief.from_stamp_sec = belief_msg.from_stamp_sec;
    belief.to_stamp_sec = belief_msg.to_stamp_sec > 0.0
                               ? belief_msg.to_stamp_sec
                               : belief_msg.header.stamp.toSec();
    belief.relax_factor = belief_msg.relax_factor;
    for (size_t i = 0; i < belief.relative_mu.size(); ++i) {
      belief.relative_mu[i] = belief_msg.relative_mu[i];
    }
    for (size_t i = 0; i < belief.covariance.size(); ++i) {
      belief.covariance[i] = belief_msg.covariance[i];
    }

    const double gate_stamp = belief.to_stamp_sec > 0.0 ? belief.to_stamp_sec
                                                        : belief.from_stamp_sec;
    if (!finiteArray(belief.relative_mu) || !finiteArray(belief.covariance) ||
        (receive_start_delay_sec_ > 0.0 &&
         (!receive_gate_reference_set_ ||
          gate_stamp < receive_gate_reference_stamp_sec_ +
                           receive_start_delay_sec_))) {
      ++dropped_by_gate;
      continue;
    }
    accepted.push_back(belief);
  }

  if (!accepted.empty()) {
    std::lock_guard<std::mutex> lock(incoming_mutex_);
    for (const auto& belief : accepted) {
      incoming_.push_back(belief);
    }
  }
  received_total_.fetch_add(accepted.size(), std::memory_order_relaxed);
  dropped_total_.fetch_add(dropped_by_gate, std::memory_order_relaxed);
}

void GlimCbsBridge::clockCallback(const rosgraph_msgs::ClockConstPtr& msg) {
  if (!msg || receive_start_delay_sec_ <= 0.0 ||
      receive_gate_reference_set_) {
    return;
  }
  const double stamp_sec = msg->clock.toSec();
  if (!std::isfinite(stamp_sec) || stamp_sec <= 0.0) {
    return;
  }
  receive_gate_reference_stamp_sec_ = stamp_sec;
  receive_gate_reference_set_ = true;
  clock_sub_.shutdown();
  ROS_INFO_STREAM(std::fixed << std::setprecision(9)
                  << "GLIM CBS receive gate reference stamp="
                  << receive_gate_reference_stamp_sec_
                  << " from /clock, accepting beliefs after "
                  << receive_gate_reference_stamp_sec_ +
                         receive_start_delay_sec_);
}

void GlimCbsBridge::onSmootherUpdate(
    gtsam_points::IncrementalFixedLagSmootherExtWithFallback& smoother,
    gtsam::NonlinearFactorGraph& new_factors,
    gtsam::Values& new_values,
    std::map<std::uint64_t, double>& new_stamps) {
  if (!enabled_) {
    return;
  }

  updatePoseTimestamps(new_stamps);

  const std::vector<MatchedBelief> matched_beliefs = consumeIncoming();
  size_t injected = 0u;
  size_t duplicates = 0u;
  size_t rejected = 0u;

  for (const auto& matched : matched_beliefs) {
    const bool duplicate_or_observe_skip = !shouldInject(matched);
    if (duplicate_or_observe_skip) {
      if (mode_ == Mode::Inject) {
        ++duplicates;
      }
      drawRerunBeliefDebug(matched, smoother, new_values);
      continue;
    }
    if (appendExternalFactor(matched, &new_factors)) {
      ++injected;
      drawRerunBeliefDebug(matched, smoother, new_values);
    } else {
      ++rejected;
    }
  }

  updateSidecar(new_factors, new_values, new_stamps);
  injected_total_.fetch_add(injected, std::memory_order_relaxed);
  duplicate_total_.fetch_add(duplicates, std::memory_order_relaxed);
  rejected_total_.fetch_add(rejected, std::memory_order_relaxed);
  size_t pending_count = 0u;
  {
    std::lock_guard<std::mutex> lock(incoming_mutex_);
    pending_count = incoming_.size();
  }

  ROS_INFO_STREAM_THROTTLE(
      1.0,
      "GLIM CBS incoming flow: matched="
          << matched_beliefs.size() << " injected=" << injected
          << " duplicate=" << duplicates << " rejected=" << rejected
          << " pending=" << pending_count);
}

void GlimCbsBridge::onSmootherUpdateFinish(
    gtsam_points::IncrementalFixedLagSmootherExtWithFallback& smoother) {
  if (!enabled_) {
    return;
  }
  publishOdometryAndRerun(smoother);
  const ros::Time stamp =
      has_last_pose_key_
          ? ros::Time(pose_timestamps_sec_.at(poseIndex(last_pose_key_)))
          : ros::Time::now();
  publishOutgoingBeliefs(stamp);
  drawRerunScalars(stamp);
}

void GlimCbsBridge::updatePoseTimestamps(
    const std::map<std::uint64_t, double>& new_stamps) {
  for (const auto& [key, stamp] : new_stamps) {
    if (!isPoseKey(key)) {
      continue;
    }
    const size_t index = poseIndex(key);
    if (pose_timestamps_sec_.size() <= index) {
      pose_timestamps_sec_.resize(
          index + 1u, std::numeric_limits<double>::quiet_NaN());
    }
    pose_timestamps_sec_[index] = stamp;
    last_pose_key_ = key;
    has_last_pose_key_ = true;
  }
}

bool GlimCbsBridge::findClosestPoseByStamp(double stamp_sec,
                                           size_t* index,
                                           double* abs_dt) const {
  if (!std::isfinite(stamp_sec) || stamp_sec <= 0.0 ||
      pose_timestamps_sec_.empty()) {
    return false;
  }

  double best_dt = std::numeric_limits<double>::infinity();
  size_t best_index = 0u;
  for (size_t i = 0; i < pose_timestamps_sec_.size(); ++i) {
    const double candidate = pose_timestamps_sec_[i];
    if (!std::isfinite(candidate) || candidate <= 0.0) {
      continue;
    }
    const double dt = std::abs(candidate - stamp_sec);
    if (dt < best_dt) {
      best_dt = dt;
      best_index = i;
    }
  }
  if (!std::isfinite(best_dt) || best_dt > timestamp_tolerance_sec_) {
    return false;
  }
  if (index) {
    *index = best_index;
  }
  if (abs_dt) {
    *abs_dt = best_dt;
  }
  return true;
}

bool GlimCbsBridge::isLikelyActivePose(size_t index) const {
  if (index >= pose_timestamps_sec_.size()) {
    return false;
  }
  const double stamp = pose_timestamps_sec_[index];
  const double latest_stamp = latestPoseStamp();
  if (!std::isfinite(stamp) || !std::isfinite(latest_stamp)) {
    return false;
  }
  return stamp >= latest_stamp - smoother_lag_sec_ - timestamp_tolerance_sec_;
}

bool GlimCbsBridge::shouldRetry(const IncomingBelief& belief) const {
  if (unmatched_retry_max_beliefs_ == 0u || pose_timestamps_sec_.empty()) {
    return false;
  }
  const double latest_stamp = latestPoseStamp();
  if (!std::isfinite(latest_stamp) || latest_stamp <= 0.0) {
    return true;
  }
  const double belief_stamp =
      belief.to_stamp_sec > 0.0 ? belief.to_stamp_sec : belief.from_stamp_sec;
  if (!std::isfinite(belief_stamp) || belief_stamp <= 0.0) {
    return false;
  }
  return latest_stamp - belief_stamp <= unmatched_retry_max_age_sec_;
}

double GlimCbsBridge::latestPoseStamp() const {
  for (auto it = pose_timestamps_sec_.rbegin();
       it != pose_timestamps_sec_.rend();
       ++it) {
    if (std::isfinite(*it) && *it > 0.0) {
      return *it;
    }
  }
  return std::numeric_limits<double>::quiet_NaN();
}

std::vector<GlimCbsBridge::MatchedBelief> GlimCbsBridge::consumeIncoming() {
  std::deque<IncomingBelief> pending;
  {
    std::lock_guard<std::mutex> lock(incoming_mutex_);
    pending.swap(incoming_);
  }
  if (pending.empty()) {
    return {};
  }

  std::vector<MatchedBelief> matched;
  std::vector<IncomingBelief> retry;
  size_t dropped = 0u;
  size_t retried = 0u;
  for (const auto& incoming : pending) {
    size_t from_index = 0u;
    size_t to_index = 0u;
    double from_abs_dt = std::numeric_limits<double>::quiet_NaN();
    double to_abs_dt = std::numeric_limits<double>::quiet_NaN();
    const bool from_matched = findClosestPoseByStamp(
        incoming.from_stamp_sec, &from_index, &from_abs_dt);
    const bool to_matched =
        findClosestPoseByStamp(incoming.to_stamp_sec, &to_index, &to_abs_dt);
    if (!from_matched || !to_matched || from_index == to_index ||
        !isLikelyActivePose(from_index) || !isLikelyActivePose(to_index)) {
      if (shouldRetry(incoming)) {
        retry.push_back(incoming);
        ++retried;
      } else {
        ++dropped;
      }
      continue;
    }

    MatchedBelief item;
    item.incoming = incoming;
    item.local_from_index = from_index;
    item.local_to_index = to_index;
    item.local_from_key = poseKey(from_index);
    item.local_to_key = poseKey(to_index);
    item.from_abs_dt = from_abs_dt;
    item.to_abs_dt = to_abs_dt;
    matched.push_back(item);
  }

  if (!retry.empty()) {
    std::lock_guard<std::mutex> lock(incoming_mutex_);
    for (const auto& belief : retry) {
      incoming_.push_back(belief);
    }
    while (incoming_.size() > unmatched_retry_max_beliefs_) {
      incoming_.pop_front();
      ++dropped;
    }
  }

  matched_total_.fetch_add(matched.size(), std::memory_order_relaxed);
  dropped_total_.fetch_add(dropped, std::memory_order_relaxed);
  retried_total_.fetch_add(retried, std::memory_order_relaxed);
  return matched;
}

bool GlimCbsBridge::shouldInject(const MatchedBelief& matched) {
  if (mode_ != Mode::Inject) {
    return false;
  }
  const auto edge_id = std::make_tuple(
      static_cast<int>(matched.incoming.source_agent),
      matched.incoming.from_pose_index,
      matched.incoming.to_pose_index,
      matched.local_from_index,
      matched.local_to_index);
  const auto [_, inserted] = injected_edges_.insert(edge_id);
  return inserted;
}

bool GlimCbsBridge::appendExternalFactor(
    const MatchedBelief& matched,
    gtsam::NonlinearFactorGraph* new_factors) {
  if (!new_factors) {
    return false;
  }
  try {
    gtsam::Matrix6 covariance = matrix6FromArray(matched.incoming.covariance);
    covariance *= covariance_scale_;
    const gtsam::Pose3 measured =
        gtsam::Pose3::Expmap(vector6FromArray(matched.incoming.relative_mu));
    const auto noise = gtsam::noiseModel::Gaussian::Covariance(covariance);
    new_factors->emplace_shared<gtsam::BetweenFactor<gtsam::Pose3>>(
        matched.local_from_key, matched.local_to_key, measured, noise);
    ROS_INFO_STREAM(
        "GLIM_CBS_ODOM_INJECT_ROW,"
        << poseToken(matched.incoming.source_agent,
                     matched.incoming.from_pose_index)
        << "->"
        << poseToken(matched.incoming.source_agent,
                     matched.incoming.to_pose_index)
        << "," << poseToken(self_agent_id_, matched.local_from_index) << "->"
        << poseToken(self_agent_id_, matched.local_to_index) << ","
        << matched.from_abs_dt << "," << matched.to_abs_dt << ","
        << covariance.trace() << ",injected");
    return true;
  } catch (const std::exception& e) {
    ROS_WARN_STREAM("GLIM CBS failed to append external odometry factor: "
                    << e.what());
    return false;
  }
}

void GlimCbsBridge::updateSidecar(
    const gtsam::NonlinearFactorGraph& new_factors,
    const gtsam::Values& new_values,
    const std::map<std::uint64_t, double>& new_stamps) {
  if (!sidecar_) {
    return;
  }
  try {
    sidecar_->update(new_factors, new_values, new_stamps);
  } catch (const std::exception& e) {
    ROS_WARN_STREAM_THROTTLE(
        1.0, "GLIM CBS sidecar smoother update failed: " << e.what());
  }
}

void GlimCbsBridge::publishOutgoingBeliefs(const ros::Time& stamp) {
  if (!sidecar_ || !belief_pub_ || belief_pub_.getNumSubscribers() == 0 ||
      pose_timestamps_sec_.size() < 2u) {
    return;
  }

  gtsam::KeySet request_keys;
  const size_t last_index = pose_timestamps_sec_.size() - 1u;
  const size_t first_index =
      last_index > static_cast<size_t>(belief_exchange_window_size_)
          ? last_index - static_cast<size_t>(belief_exchange_window_size_)
          : 0u;
  std::vector<gtsam::Key> latest_candidate_keys;
  for (size_t i = first_index; i <= last_index; ++i) {
    if (!std::isfinite(pose_timestamps_sec_[i]) ||
        pose_timestamps_sec_[i] <= 0.0) {
      continue;
    }
    const gtsam::Key key = poseKey(i);
    if (sender_mode_ == "adjacent_window") {
      request_keys.insert(key);
    } else if (sidecar_->valueExists(key)) {
      latest_candidate_keys.push_back(key);
    }
  }

  bool latest_pair_valid = false;
  gtsam::Key latest_from_key = 0u;
  gtsam::Key latest_to_key = 0u;
  if (sender_mode_ == "latest_edge" || sender_mode_ == "new_edge_once") {
    if (latest_candidate_keys.size() < 2u) {
      return;
    }
    latest_from_key = latest_candidate_keys[latest_candidate_keys.size() - 2u];
    latest_to_key = latest_candidate_keys.back();
    latest_pair_valid = true;
    if (sender_mode_ == "new_edge_once" && last_outgoing_pair_valid_ &&
        latest_from_key == last_outgoing_from_key_ &&
        latest_to_key == last_outgoing_to_key_) {
      return;
    }
    request_keys.insert(latest_from_key);
    request_keys.insert(latest_to_key);
  }
  if (request_keys.size() < 2u) {
    return;
  }

  std::vector<cbs::BPSAM::CbsOdometryBelief> outgoing;
  try {
    sidecar_->setMarginalizationGraph(cbs::BPSAM::MarginalizationType::LOCAL);
    outgoing = sidecar_->getOdometryBeliefs(request_keys, peer_agent_id_);
  } catch (const std::exception& e) {
    ROS_WARN_STREAM_THROTTLE(
        1.0, "GLIM CBS failed to create outgoing beliefs: " << e.what());
    return;
  }

  liorf::pose_odom_belief_array msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id_;
  msg.beliefs.reserve(outgoing.size());
  for (const auto& odom : outgoing) {
    const size_t from_index = poseIndex(odom.from_pose_key);
    const size_t to_index = poseIndex(odom.to_pose_key);
    if (from_index >= pose_timestamps_sec_.size() ||
        to_index >= pose_timestamps_sec_.size() ||
        pose_timestamps_sec_[from_index] <= 0.0 ||
        pose_timestamps_sec_[to_index] <= 0.0) {
      continue;
    }

    liorf::pose_odom_belief belief_msg;
    belief_msg.header = msg.header;
    belief_msg.source_agent = static_cast<uint8_t>(self_agent_id_);
    belief_msg.from_pose_index = static_cast<uint32_t>(from_index);
    belief_msg.to_pose_index = static_cast<uint32_t>(to_index);
    belief_msg.from_stamp_sec = pose_timestamps_sec_[from_index];
    belief_msg.to_stamp_sec = pose_timestamps_sec_[to_index];
    belief_msg.relax_factor =
        relax_factor_ > 0.0 ? relax_factor_ : odom.relax_factor;
    std::array<double, 6> relative_mu;
    std::array<double, 36> covariance;
    vector6ToArray(gtsam::Pose3::Logmap(odom.measured_from_to), &relative_mu);
    matrix6ToArray(odom.covariance, &covariance);
    for (size_t i = 0; i < relative_mu.size(); ++i) {
      belief_msg.relative_mu[i] = relative_mu[i];
    }
    for (size_t i = 0; i < covariance.size(); ++i) {
      belief_msg.covariance[i] = covariance[i];
    }
    msg.beliefs.push_back(belief_msg);
  }

  if (latest_pair_valid && !msg.beliefs.empty()) {
    last_outgoing_pair_valid_ = true;
    last_outgoing_from_key_ = latest_from_key;
    last_outgoing_to_key_ = latest_to_key;
  }

  if (!msg.beliefs.empty()) {
    belief_pub_.publish(msg);
    outgoing_total_.fetch_add(msg.beliefs.size(), std::memory_order_relaxed);
  }
}

void GlimCbsBridge::publishOdometryAndRerun(
    const gtsam_points::IncrementalFixedLagSmootherExtWithFallback& smoother) {
  if (!has_last_pose_key_) {
    return;
  }
  const size_t index = poseIndex(last_pose_key_);
  if (index >= pose_timestamps_sec_.size()) {
    return;
  }
  const ros::Time stamp(pose_timestamps_sec_[index]);
  try {
    const gtsam::Pose3 pose =
        smoother.calculateEstimate<gtsam::Pose3>(last_pose_key_);
    if (!finitePose(pose)) {
      return;
    }

    nav_msgs::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = frame_id_;
    odom.child_frame_id = child_frame_id_;
    odom.pose.pose.position.x = pose.translation().x();
    odom.pose.pose.position.y = pose.translation().y();
    odom.pose.pose.position.z = pose.translation().z();
    const auto quat = pose.rotation().toQuaternion();
    odom.pose.pose.orientation.x = quat.x();
    odom.pose.pose.orientation.y = quat.y();
    odom.pose.pose.orientation.z = quat.z();
    odom.pose.pose.orientation.w = quat.w();

    gtsam::Matrix covariance;
    try {
      covariance = smoother.marginalCovariance(last_pose_key_);
      writePoseCovarianceToOdometry(covariance, &odom);
    } catch (const std::exception& e) {
      ROS_WARN_STREAM_THROTTLE(
          1.0, "GLIM CBS failed to compute pose covariance: " << e.what());
    }
    odom_pub_.publish(odom);

    if (rerun_) {
      rerun_->visualizer.setTimeNSec(stampToNSec(stamp));
      rerun_->visualizer.drawTf("glim/base_link", pose, 0.5f);
      rerun_trajectory_.push_back(pose);
      if (rerun_trajectory_.size() > max_trajectory_len_) {
        const size_t extra = rerun_trajectory_.size() - max_trajectory_len_;
        rerun_trajectory_.erase(rerun_trajectory_.begin(),
                                rerun_trajectory_.begin() + extra);
      }
      if (rerun_trajectory_.size() > 1u) {
        rerun_->visualizer.drawTrajectory(
            "glim/trajectory",
            rerun_trajectory_,
            Eigen::Vector4f(245.f, 180.f, 20.f, 220.f),
            1.5f);
      }
      if (covariance.rows() >= 6 && covariance.cols() >= 6) {
        const Eigen::Matrix3d position_covariance =
            covariance.block<3, 3>(3, 3);
        if (position_covariance.allFinite()) {
          rerun_->visualizer.drawUncertainty(
              "glim/current_pose/uncertainty",
              pose,
              position_covariance,
              Eigen::Vector4f(245.f, 180.f, 20.f, 180.f),
              static_cast<float>(rerun_uncertainty_scale_));
          rerun_->visualizer.drawScalar(
              "glim/current_pose/uncertainty_frobenius_norm",
              position_covariance.norm());
        }
      }
    }
  } catch (const std::exception& e) {
    ROS_WARN_STREAM_THROTTLE(
        1.0, "GLIM CBS failed to publish current odometry: " << e.what());
  }
}

gtsam::Pose3 GlimCbsBridge::lookupPose(
    gtsam::Key key,
    const gtsam_points::IncrementalFixedLagSmootherExtWithFallback* smoother,
    const gtsam::Values* new_values) const {
  if (new_values && new_values->exists(key)) {
    return new_values->at<gtsam::Pose3>(key);
  }
  if (!smoother) {
    throw std::runtime_error("No smoother provided for pose lookup");
  }
  return smoother->calculateEstimate<gtsam::Pose3>(key);
}

void GlimCbsBridge::initRerun() {
  if (!rerun_enable_) {
    return;
  }
  if (rerun_recording_id_.empty()) {
    ros::param::param<std::string>(
        "/cbsms/rerun_recording_id", rerun_recording_id_, "");
  }
  if (rerun_recording_id_.empty()) {
    rerun_recording_id_ = makeRerunRecordingId("glim_cbs");
  }
  if (rerun_host_.empty() || rerun_host_ == "auto") {
    rerun_host_ = defaultRerunHost();
  }
  rerun_ = std::make_unique<RerunImpl>(rerun_recording_id_, rerun_host_);
}

void GlimCbsBridge::drawRerunScalars(const ros::Time& stamp) {
  if (!rerun_) {
    return;
  }
  rerun_->visualizer.setTimeNSec(stampToNSec(stamp));
  rerun_->visualizer.drawScalar(
      "glim/cbs/received_total",
      static_cast<double>(received_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/matched_total",
      static_cast<double>(matched_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/injected_total",
      static_cast<double>(injected_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/duplicate_total",
      static_cast<double>(duplicate_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/rejected_total",
      static_cast<double>(rejected_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/dropped_total",
      static_cast<double>(dropped_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/retried_total",
      static_cast<double>(retried_total_.load(std::memory_order_relaxed)));
  rerun_->visualizer.drawScalar(
      "glim/cbs/outgoing_total",
      static_cast<double>(outgoing_total_.load(std::memory_order_relaxed)));
}

void GlimCbsBridge::drawRerunBeliefDebug(
    const MatchedBelief& matched,
    const gtsam_points::IncrementalFixedLagSmootherExtWithFallback& smoother,
    const gtsam::Values& new_values) {
  if (!rerun_) {
    return;
  }
  try {
    const gtsam::Pose3 local_from =
        lookupPose(matched.local_from_key, &smoother, &new_values);
    const gtsam::Pose3 local_to =
        lookupPose(matched.local_to_key, &smoother, &new_values);
    const gtsam::Pose3 external_to = local_from.compose(gtsam::Pose3::Expmap(
        vector6FromArray(matched.incoming.relative_mu)));
    std::vector<std::pair<gtsam::Point3, gtsam::Point3>> local_edge;
    local_edge.emplace_back(local_from.translation(), local_to.translation());
    std::vector<std::pair<gtsam::Point3, gtsam::Point3>> external_edge;
    external_edge.emplace_back(local_from.translation(),
                               external_to.translation());
    const ros::Time stamp(pose_timestamps_sec_.at(matched.local_to_index));
    rerun_->visualizer.setTimeNSec(stampToNSec(stamp));
    rerun_->visualizer.drawLines(
        "glim/cbs/k2g_debug/local_edge",
        local_edge,
        {Eigen::Vector4f(245.f, 180.f, 20.f, 220.f)},
        1.25f);
    rerun_->visualizer.drawLines(
        "glim/cbs/k2g_debug/kimera_belief_edge",
        external_edge,
        {Eigen::Vector4f(40.f, 220.f, 80.f, 220.f)},
        1.25f);
  } catch (const std::exception&) {
  }
}

cbs::AgentId GlimCbsBridge::parseAgentId(const std::string& value,
                                          cbs::AgentId fallback) {
  if (value.empty()) {
    return fallback;
  }
  return static_cast<cbs::AgentId>(value.front());
}

gtsam::Matrix6 GlimCbsBridge::matrix6FromArray(
    const std::array<double, 36>& values) {
  gtsam::Matrix6 matrix;
  for (int row = 0; row < 6; ++row) {
    for (int col = 0; col < 6; ++col) {
      matrix(row, col) = values[static_cast<size_t>(row * 6 + col)];
    }
  }
  return matrix;
}

gtsam::Vector6 GlimCbsBridge::vector6FromArray(
    const std::array<double, 6>& values) {
  gtsam::Vector6 vector;
  for (int i = 0; i < 6; ++i) {
    vector(i) = values[static_cast<size_t>(i)];
  }
  return vector;
}

void GlimCbsBridge::matrix6ToArray(const gtsam::Matrix& matrix,
                                   std::array<double, 36>* values) {
  if (!values) {
    return;
  }
  values->fill(0.0);
  const int rows = std::min<int>(6, matrix.rows());
  const int cols = std::min<int>(6, matrix.cols());
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      (*values)[static_cast<size_t>(row * 6 + col)] = matrix(row, col);
    }
  }
}

void GlimCbsBridge::vector6ToArray(const gtsam::Vector6& vector,
                                   std::array<double, 6>* values) {
  if (!values) {
    return;
  }
  for (int i = 0; i < 6; ++i) {
    (*values)[static_cast<size_t>(i)] = vector(i);
  }
}

bool GlimCbsBridge::finiteArray(const std::array<double, 6>& values) {
  for (const double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

bool GlimCbsBridge::finiteArray(const std::array<double, 36>& values) {
  for (const double value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

bool GlimCbsBridge::isPoseKey(gtsam::Key key) {
  return gtsam::Symbol(key).chr() == 'x';
}

size_t GlimCbsBridge::poseIndex(gtsam::Key key) {
  return static_cast<size_t>(gtsam::Symbol(key).index());
}

gtsam::Key GlimCbsBridge::poseKey(size_t index) {
  return X(static_cast<int>(index));
}

std::string GlimCbsBridge::poseToken(cbs::AgentId agent, size_t index) {
  std::ostringstream stream;
  stream << static_cast<char>(agent) << index;
  return stream.str();
}

void GlimCbsBridge::writePoseCovarianceToOdometry(
    const gtsam::Matrix& covariance,
    nav_msgs::Odometry* odometry) {
  if (!odometry || covariance.rows() < 6 || covariance.cols() < 6) {
    return;
  }
  static const int remapping[6] = {3, 4, 5, 0, 1, 2};
  for (int row = 0; row < 6; ++row) {
    for (int col = 0; col < 6; ++col) {
      odometry->pose.covariance[remapping[row] * 6 + remapping[col]] =
          covariance(row, col);
    }
  }
}

}  // namespace glim
