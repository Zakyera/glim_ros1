#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <thread>
#include <memory>
#include <ros/ros.h>
#include <opencv2/core.hpp>
#include <glim/util/ros_cloud_converter.hpp>

namespace glim {

class TimeKeeper;
class CloudPreprocessor;
class OdometryEstimationBase;
class AsyncOdometryEstimation;
class AsyncSubMapping;
class AsyncGlobalMapping;
class GlimCbsBridge;
class GlimFactorGraphInspector;

class ExtensionModule;
class GenericTopicSubscription;

/**
 * @brief glim instance for ROS environments
 */
class GlimROS {
public:
  GlimROS(ros::NodeHandle& nh);
  ~GlimROS();

  const std::vector<std::shared_ptr<ExtensionModule>>& extensions();
  const std::vector<std::shared_ptr<GenericTopicSubscription>>& extension_subscriptions();

  void insert_image(const double stamp, const cv::Mat& image);
  void insert_imu(
    double stamp,
    const Eigen::Vector3d& linear_acc,
    const Eigen::Vector3d& angular_vel,
    std::uint64_t source_sequence = 0,
    std::uint64_t bag_record_stamp_ns = 0,
    std::uint64_t message_stamp_ns = 0);
  void insert_frame(
    const glim::RawPoints::Ptr& raw_points,
    std::uint64_t source_sequence = 0,
    std::uint64_t bag_record_stamp_ns = 0,
    std::uint64_t message_stamp_ns = 0);

  /** Test-only replay barrier; it does not alter estimator mathematics. */
  bool wait_for_odometry_idle(double timeout_sec);

  void wait(bool auto_quit);

  void save(const std::string& path);

private:
  void loop();
  void record_input_event(
    const char* event_type,
    double stamp,
    std::uint64_t source_sequence,
    std::uint64_t bag_record_stamp_ns,
    std::uint64_t message_stamp_ns);

private:
  std::atomic_bool kill_switch;
  std::thread thread;

  std::mutex input_event_mutex;
  std::ofstream input_event_stream;
  std::uint64_t input_event_index = 0;

  bool keep_raw_points;
  bool timing_enable;
  double imu_time_offset;
  double acc_scale;
  std::unique_ptr<glim::TimeKeeper> time_keeper;
  std::unique_ptr<glim::CloudPreprocessor> preprocessor;

  std::unique_ptr<glim::AsyncOdometryEstimation> odometry_estimation;
  std::unique_ptr<glim::AsyncSubMapping> sub_mapping;
  std::unique_ptr<glim::AsyncGlobalMapping> global_mapping;
  std::unique_ptr<glim::GlimCbsBridge> cbs_bridge;
  std::unique_ptr<glim::GlimFactorGraphInspector> factor_graph_inspector;

  std::vector<std::shared_ptr<ExtensionModule>> extension_modules;
  std::vector<std::shared_ptr<GenericTopicSubscription>> extension_subs;
};

}  // namespace glim
