#include <glim_ros/cbs_bridge.hpp>
#include <glim_ros/glim_factor_graph_inspector.hpp>
#include <glim_ros/glim_ros.hpp>

#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <ros/package.h>

#include <gtsam_points/optimizers/linearization_hook.hpp>
#include <gtsam_points/cuda/nonlinear_factor_set_gpu_create.hpp>

#include <glim/util/config.hpp>
#include <glim/util/logging.hpp>
#include <glim/util/time_keeper.hpp>
#include <glim/util/extension_module.hpp>
#include <glim/util/extension_module_ros.hpp>
#include <glim/util/ros_cloud_converter.hpp>
#include <glim/util/timing.hpp>
#include <glim/preprocess/cloud_preprocessor.hpp>
#include <glim/odometry/async_odometry_estimation.hpp>
#include <glim/odometry/odometry_estimation_ct.hpp>
#include <glim/odometry/odometry_estimation_cpu.hpp>
#include <glim/odometry/odometry_estimation_gpu.hpp>
#include <glim/mapping/async_sub_mapping.hpp>
#include <glim/mapping/sub_mapping.hpp>
#include <glim/mapping/async_global_mapping.hpp>
#include <glim/mapping/global_mapping.hpp>

namespace glim {

GlimROS::GlimROS(ros::NodeHandle& nh) {
  // Setup logger
  auto logger = spdlog::default_logger();
  auto ringbuffer_sink = get_ringbuffer_sink();
  logger->sinks().push_back(ringbuffer_sink);
  glim::set_default_logger(logger);

  if (nh.param<bool>("debug", false)) {
    spdlog::info("enable debug printing");
    logger->set_level(spdlog::level::trace);

    if (!logger->sinks().empty()) {
      auto console_sink = logger->sinks()[0];
      console_sink->set_level(spdlog::level::debug);
    }

    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>("/tmp/glim_log.log", true);
    file_sink->set_level(spdlog::level::trace);
    logger->sinks().push_back(file_sink);
  }

  spdlog::info("register linearization hooks");
#ifdef BUILD_GTSAM_POINTS_GPU
  gtsam_points::LinearizationHook::register_hook([]() { return gtsam_points::create_nonlinear_factor_set_gpu(); });
#endif

  std::string config_path = nh.param<std::string>("config_path", "config");
  if (config_path[0] != '/') {
    // config_path is relative to the glim directory
    config_path = ros::package::getPath("glim") + "/" + config_path;
  }

  spdlog::info("config_path: {}", config_path);
  glim::GlobalConfig::instance(config_path);
  glim::Config config_ros(glim::GlobalConfig::get_config_path("config_ros"));

  timing_enable = nh.param<bool>("glim_timing_enable", false);
  glim::set_timing_enabled(timing_enable);
  if (timing_enable) {
    spdlog::info("GLIM timing rows enabled");
  }

  keep_raw_points = config_ros.param<bool>("glim_ros", "keep_raw_points", false);

  const std::string input_event_log_path =
    nh.param<std::string>("deterministic_input_event_log_path", "");
  if (!input_event_log_path.empty()) {
    const std::filesystem::path path(input_event_log_path);
    if (path.has_parent_path()) {
      std::filesystem::create_directories(path.parent_path());
    }
    input_event_stream.open(path, std::ios::out | std::ios::trunc);
    if (input_event_stream) {
      input_event_stream
        << "event_index,event_type,message_stamp_ns,"
        << "bag_record_stamp_ns,source_sequence\n";
      input_event_stream.flush();
      spdlog::info(
        "deterministic input event logging enabled: {}",
        input_event_log_path);
    } else {
      spdlog::error(
        "failed to open deterministic input event log: {}",
        input_event_log_path);
    }
  }

  // Preprocessing
  imu_time_offset = config_ros.param<double>("glim_ros", "imu_time_offset", 0.0);
  acc_scale = config_ros.param<double>("glim_ros", "acc_scale", 1.0);

  time_keeper.reset(new glim::TimeKeeper);
  preprocessor.reset(new glim::CloudPreprocessor);
  cbs_bridge.reset(new glim::GlimCbsBridge(nh));
  factor_graph_inspector.reset(
      new glim::GlimFactorGraphInspector(nh, cbs_bridge.get()));

  // Odometry estimation
  glim::Config config_odometry(glim::GlobalConfig::get_config_path("config_odometry"));
  const std::string odometry_estimation_so_name = config_odometry.param<std::string>("odometry_estimation", "so_name", "libodometry_estimation_cpu.so");
  spdlog::info("load {}", odometry_estimation_so_name);

  std::shared_ptr<glim::OdometryEstimationBase> odom = OdometryEstimationBase::load_module(odometry_estimation_so_name);
  if (!odom) {
    spdlog::critical("failed to load odometry estimation module");
    abort();
  }
  odometry_estimation.reset(new glim::AsyncOdometryEstimation(odom, odom->requires_imu()));

  // Sub mapping
  if (config_ros.param<bool>("glim_ros", "enable_local_mapping", true)) {
    const std::string sub_mapping_so_name = glim::Config(glim::GlobalConfig::get_config_path("config_sub_mapping")).param<std::string>("sub_mapping", "so_name", "libsub_mapping.so");
    if (!sub_mapping_so_name.empty()) {
      spdlog::info("load {}", sub_mapping_so_name);
      auto sub = SubMappingBase::load_module(sub_mapping_so_name);
      if (sub) {
        sub_mapping.reset(new AsyncSubMapping(sub));
      }
    }
  }

  // Global mapping
  if (config_ros.param<bool>("glim_ros", "enable_global_mapping", true)) {
    const std::string global_mapping_so_name =
      glim::Config(glim::GlobalConfig::get_config_path("config_global_mapping")).param<std::string>("global_mapping", "so_name", "libglobal_mapping.so");
    if (!global_mapping_so_name.empty()) {
      spdlog::info("load {}", global_mapping_so_name);
      auto global = GlobalMappingBase::load_module(global_mapping_so_name);
      if (global) {
        global_mapping.reset(new AsyncGlobalMapping(global));
      }
    }
  }

  // Extention modules
  const auto extensions = config_ros.param<std::vector<std::string>>("glim_ros", "extension_modules");
  if (extensions && !extensions->empty()) {
    for (const auto& extension : *extensions) {
      if (extension.find("viewer") == std::string::npos) {
        spdlog::warn("Extension modules are enabled!!");
        spdlog::warn("You must carefully check and follow the licenses of ext modules");

        const std::string config_ext_path = ros::package::getPath("glim_ext") + "/config";
          spdlog::info("config_ext_path: {}", config_ext_path);
        glim::GlobalConfig::instance()->override_param<std::string>("global", "config_ext", config_ext_path);

        break;
      }
    }

    for (const auto& extension : *extensions) {
      spdlog::info("load {}", extension);
      auto ext_module = ExtensionModule::load_module(extension);
      if (ext_module == nullptr) {
        spdlog::error("failed to load {}", extension);
        continue;
      } else {
        extension_modules.push_back(ext_module);

        auto ext_module_ros = std::dynamic_pointer_cast<ExtensionModuleROS>(ext_module);
        if (ext_module_ros) {
          const auto subs = ext_module_ros->create_subscriptions();
          extension_subs.insert(extension_subs.end(), subs.begin(), subs.end());
        }
      }
    }
  }

  // Start process loop
  kill_switch = false;
  thread = std::thread([this] { loop(); });

  spdlog::debug("initialized");
}

GlimROS::~GlimROS() {
  kill_switch = true;
  thread.join();
  if (cbs_bridge) {
    cbs_bridge->shutdown();
  }
  if (factor_graph_inspector) {
    factor_graph_inspector->shutdown();
  }
}

const std::vector<std::shared_ptr<ExtensionModule>>& GlimROS::extensions() {
  return extension_modules;
}

const std::vector<std::shared_ptr<GenericTopicSubscription>>& GlimROS::extension_subscriptions() {
  return extension_subs;
}

void GlimROS::insert_image(const double stamp, const cv::Mat& image) {
  spdlog::trace("image: {:.6f}", stamp);

  odometry_estimation->insert_image(stamp, image);

  if (sub_mapping) {
    sub_mapping->insert_image(stamp, image);
  }
  if (global_mapping) {
    global_mapping->insert_image(stamp, image);
  }
}

void GlimROS::insert_imu(
  double stamp,
  const Eigen::Vector3d& linear_acc,
  const Eigen::Vector3d& angular_vel,
  std::uint64_t source_sequence,
  std::uint64_t bag_record_stamp_ns,
  std::uint64_t message_stamp_ns) {
  record_input_event(
    "IMU",
    stamp,
    source_sequence,
    bag_record_stamp_ns,
    message_stamp_ns);
  spdlog::trace("IMU: {:.6f}", stamp);

  stamp += imu_time_offset;
  time_keeper->validate_imu_stamp(stamp);

  if (cbs_bridge)
    cbs_bridge->cacheNativeImu(stamp, acc_scale * linear_acc, angular_vel);

  odometry_estimation->insert_imu(stamp, acc_scale * linear_acc, angular_vel);

  if (sub_mapping) {
    sub_mapping->insert_imu(stamp, acc_scale * linear_acc, angular_vel);
  }
  if (global_mapping) {
    global_mapping->insert_imu(stamp, acc_scale * linear_acc, angular_vel);
  }
}

void GlimROS::insert_frame(
  const glim::RawPoints::Ptr& raw_points,
  std::uint64_t source_sequence,
  std::uint64_t bag_record_stamp_ns,
  std::uint64_t message_stamp_ns) {
  record_input_event(
    "PointCloud2",
    raw_points->stamp,
    source_sequence,
    bag_record_stamp_ns,
    message_stamp_ns);
  spdlog::trace("points: {:.6f}", raw_points->stamp);

  const bool timing = glim::timing_enabled();
  const auto total_start = glim::TimingClock::now();

  const auto time_keeper_start = glim::TimingClock::now();
  time_keeper->process(raw_points);
  const double time_keeper_ms =
    timing ? glim::timing_elapsed_ms(time_keeper_start) : 0.0;

  // auto preprocessed = preprocessor->preprocess(raw_points->stamp, raw_points->times, raw_points->points);
  const auto preprocess_start = glim::TimingClock::now();
  auto preprocessed = preprocessor->preprocess(raw_points);
  const double preprocess_ms =
    timing ? glim::timing_elapsed_ms(preprocess_start) : 0.0;

  if (!preprocessed || preprocessed->size() < 100) {
    spdlog::warn("skipping frame with too few points");
    if (timing) {
      ROS_INFO_STREAM(
        "GLIM_ROS_INPUT_TIMING_ROW,"
        << raw_points->stamp << "," << raw_points->size() << ",0,"
        << time_keeper_ms << "," << preprocess_ms << ",0,0,"
        << glim::timing_elapsed_ms(total_start) << ",-1,-1,0,1");
    }
    return;
  }

  if (keep_raw_points) {
    // note: Raw points are used only in extension modules for visualization purposes.
    //       If you need to reduce the memory footprint, you can safely comment out the following line.
    preprocessed->raw_points = raw_points;
  }

  int workload_before_wait = timing ? odometry_estimation->workload() : -1;
  int wait_loops = 0;
  const auto wait_start = glim::TimingClock::now();
  while (odometry_estimation->workload() > 10) {
    ++wait_loops;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const double workload_wait_ms =
    timing ? glim::timing_elapsed_ms(wait_start) : 0.0;
  const int workload_after_wait = timing ? odometry_estimation->workload() : -1;

  const auto enqueue_start = glim::TimingClock::now();
  odometry_estimation->insert_frame(preprocessed);
  const double enqueue_ms = timing ? glim::timing_elapsed_ms(enqueue_start) : 0.0;

  if (timing) {
    ROS_INFO_STREAM(
      "GLIM_ROS_INPUT_TIMING_ROW,"
      << raw_points->stamp << "," << raw_points->size() << ","
      << preprocessed->size() << "," << time_keeper_ms << ","
      << preprocess_ms << "," << workload_wait_ms << "," << enqueue_ms
      << "," << glim::timing_elapsed_ms(total_start) << ","
      << workload_before_wait << "," << workload_after_wait << ","
      << wait_loops << ",0");
  }
}

bool GlimROS::wait_for_odometry_idle(double timeout_sec) {
  const auto start = std::chrono::steady_clock::now();
  while (odometry_estimation->workload() > 0) {
    if (std::chrono::duration<double>(
          std::chrono::steady_clock::now() - start).count() >
        timeout_sec) {
      spdlog::error(
        "deterministic replay timed out waiting for odometry idle "
        "(workload={})",
        odometry_estimation->workload());
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return true;
}

void GlimROS::record_input_event(
  const char* event_type,
  double stamp,
  std::uint64_t source_sequence,
  std::uint64_t bag_record_stamp_ns,
  std::uint64_t message_stamp_ns) {
  if (!input_event_stream) {
    return;
  }
  if (message_stamp_ns == 0) {
    message_stamp_ns = static_cast<std::uint64_t>(
      std::llround(stamp * 1.0e9));
  }
  std::lock_guard<std::mutex> lock(input_event_mutex);
  input_event_stream
    << input_event_index++ << ',' << event_type << ','
    << message_stamp_ns << ',' << bag_record_stamp_ns << ','
    << source_sequence << '\n';
}

void GlimROS::loop() {
  while (!kill_switch) {
    for (const auto& ext_module : extension_modules) {
      if (!ext_module->ok()) {
        ros::shutdown();
      }
    }

    std::vector<glim::EstimationFrame::ConstPtr> estimation_results;
    std::vector<glim::EstimationFrame::ConstPtr> marginalized_frames;
    odometry_estimation->get_results(estimation_results, marginalized_frames);

    if (estimation_results.empty() && marginalized_frames.empty()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    if (sub_mapping) {
      for (const auto& marginalized_frame : marginalized_frames) {
        sub_mapping->insert_frame(marginalized_frame);
      }
      const auto submaps = sub_mapping->get_results();

      if (global_mapping) {
        for (const auto& submap : submaps) {
          global_mapping->insert_submap(submap);
        }
      }
    }
  }
}

void GlimROS::save(const std::string& path) {
  if (global_mapping) {
    global_mapping->save(path);
  }
}

void GlimROS::wait(bool auto_quit) {
  spdlog::info("waiting for odometry estimation");
  odometry_estimation->join();

  if (sub_mapping) {
    std::vector<glim::EstimationFrame::ConstPtr> estimation_results;
    std::vector<glim::EstimationFrame::ConstPtr> marginalized_frames;
    odometry_estimation->get_results(estimation_results, marginalized_frames);
    for (const auto& marginalized_frame : marginalized_frames) {
      sub_mapping->insert_frame(marginalized_frame);
    }

    spdlog::info("waiting for local mapping");
    sub_mapping->join();
    const auto submaps = sub_mapping->get_results();

    if (global_mapping) {
      for (const auto& submap : submaps) {
        global_mapping->insert_submap(submap);
      }

      spdlog::info("waiting for global mapping");
      global_mapping->join();
    }
  }

  if (!auto_quit) {
    bool terminate = false;
    while (ros::ok() && !terminate) {
      for (const auto& ext_module : extension_modules) {
        terminate |= (!ext_module->ok());
      }
    }
  }
}

}  // namespace glim
