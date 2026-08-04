#include <glob.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <thread>
#include <memory>
#include <iostream>
#include <spdlog/spdlog.h>

#include <ros/ros.h>
#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <ros/package.h>

#include <sensor_msgs/Imu.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/CompressedImage.h>
#include <sensor_msgs/PointCloud2.h>
#include <cv_bridge/cv_bridge.h>
#include <rosgraph_msgs/Clock.h>

#include <glim/util/config.hpp>
#include <glim/util/extension_module_ros.hpp>

#include <glim_ros/glim_ros.hpp>

class SpeedCounter {
public:
  SpeedCounter(const ros::Time& begin_time, const ros::Time& end_time) : begin_time(begin_time), end_time(end_time), last_real_time(std::chrono::high_resolution_clock::now()) {}

  void update(const ros::Time& stamp) {
    const auto now = std::chrono::high_resolution_clock::now();
    if (now - last_real_time < std::chrono::seconds(15)) {
      return;
    }

    if (last_sim_time.sec && last_sim_time.nsec) {
      const auto real = now - last_real_time;
      const auto sim = stamp - last_sim_time;
      const double playback_speed = sim.toSec() / (std::chrono::duration_cast<std::chrono::nanoseconds>(real).count() / 1e9);

      const double current = (stamp - begin_time).toSec();
      const double duration = (end_time - begin_time).toSec();
      const double percentage = 100.0 * current / duration;

      spdlog::info((boost::format("playback speed:%.3fx %.2fs/%.2fs (%.2f%%)") % playback_speed % current % duration % percentage).str());
    }

    last_sim_time = stamp;
    last_real_time = now;
  }

private:
  const ros::Time begin_time;
  const ros::Time end_time;

  ros::Time last_sim_time;
  std::chrono::high_resolution_clock::time_point last_real_time;
};

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: glim_rosbag input_rosbag_path" << std::endl;
    return 0;
  }

  ros::init(argc, argv, "glim_rosbag");
  ros::NodeHandle nh("~");
  ros::Publisher clock_pub = nh.advertise<rosgraph_msgs::Clock>("/clock", 1);
  const bool deterministic_replay =
    nh.param<bool>("deterministic_replay_enable", false);
  const double deterministic_wait_timeout =
    nh.param<double>("deterministic_replay_wait_timeout_sec", 60.0);
  const double bag_start_offset =
    nh.param<double>("bag_start_offset_sec", 0.0);
  const double bag_duration =
    nh.param<double>("bag_duration_sec", -1.0);

  ROS_INFO_STREAM("Starting GLIM");

  // Initialize GLIM
  glim::GlimROS glim_ros(nh);

  // List input topics
  glim::Config config_ros(glim::GlobalConfig::get_config_path("config_ros"));
  const std::string imu_topic = config_ros.param<std::string>("glim_ros", "imu_topic", "");
  const std::string points_topic = config_ros.param<std::string>("glim_ros", "points_topic", "");
  const std::string image_topic = config_ros.param<std::string>("glim_ros", "image_topic", "");

  std::vector<std::string> topics = {imu_topic, points_topic, image_topic};
  topics.erase(std::remove_if(topics.begin(), topics.end(), [](const std::string& topic) { return topic.empty(); }), topics.end());

  std::unordered_map<std::string, std::vector<glim::GenericTopicSubscription::Ptr>> subscription_map;
  for (const auto& sub : glim_ros.extension_subscriptions()) {
    topics.push_back(sub->topic);
    subscription_map[sub->topic].push_back(sub);
  }

  spdlog::info("topics:");
  for (const auto& topic : topics) {
    spdlog::info("- {}", topic);
  }

  // List input rosbag filenames
  std::vector<std::string> bag_filenames;

  for (int i = 1; i < argc; i++) {
    std::vector<std::string> filenames;
    glob_t globbuf;
    int ret = glob(argv[i], 0, nullptr, &globbuf);
    for (int i = 0; i < globbuf.gl_pathc; i++) {
      filenames.push_back(globbuf.gl_pathv[i]);
    }
    globfree(&globbuf);

    bag_filenames.insert(bag_filenames.end(), filenames.begin(), filenames.end());
  }
  std::sort(bag_filenames.begin(), bag_filenames.end());

  spdlog::info("bag_filenames:");
  for (const auto& bag_filename : bag_filenames) {
    spdlog::info("- {}", bag_filename);
  }

  // Bag read function
  const auto read_bag = [&](const std::string& bag_filename, const std::vector<std::string>& topics) {
    spdlog::info("opening {}", bag_filename);
    rosbag::Bag bag(bag_filename, rosbag::bagmode::Read);
    if (!bag.isOpen()) {
      spdlog::error("failed to open {}", bag_filename);
      return false;
    }

    rosbag::View complete_view(bag, rosbag::TopicQuery(topics));
    const ros::Time begin_time =
      complete_view.getBeginTime() + ros::Duration(bag_start_offset);
    const ros::Time end_time =
      bag_duration > 0.0
        ? begin_time + ros::Duration(bag_duration)
        : complete_view.getEndTime();
    rosbag::View view(
      bag,
      rosbag::TopicQuery(topics),
      begin_time,
      end_time);

    SpeedCounter speed_counter(view.getBeginTime(), view.getEndTime());

    std::optional<double> pending_scan_end_time;
    double last_dispatched_imu_time =
      -std::numeric_limits<double>::infinity();
    std::uint64_t bag_event_index = 0;
    const auto stamp_ns = [](const ros::Time& stamp) {
      return static_cast<std::uint64_t>(stamp.sec) * 1000000000ull +
             static_cast<std::uint64_t>(stamp.nsec);
    };
    const auto flush_pending_frame = [&]() {
      if (!pending_scan_end_time ||
          last_dispatched_imu_time < *pending_scan_end_time) {
        return true;
      }
      if (!glim_ros.wait_for_odometry_idle(
            deterministic_wait_timeout)) {
        return false;
      }
      pending_scan_end_time.reset();
      return true;
    };

    // Read messages. rosbag::View preserves bag-index order for equal times.
    for (rosbag::MessageInstance const m : view) {
      if (!ros::ok()) {
        return false;
      }
      speed_counter.update(m.getTime());

      const std::string topic = m.getTopic();

      // IMU message
      if (topic == imu_topic) {
        const auto imu_msg = m.instantiate<sensor_msgs::Imu>();
        if (imu_msg) {
          const double stamp = imu_msg->header.stamp.toSec();
          const auto& linear_acc = imu_msg->linear_acceleration;
          const auto& angular_vel = imu_msg->angular_velocity;

          glim_ros.insert_imu(
            stamp,
            Eigen::Vector3d(
              linear_acc.x, linear_acc.y, linear_acc.z),
            Eigen::Vector3d(
              angular_vel.x, angular_vel.y, angular_vel.z),
            imu_msg->header.seq,
            stamp_ns(m.getTime()),
            stamp_ns(imu_msg->header.stamp));
          last_dispatched_imu_time = stamp;
          if (deterministic_replay && !flush_pending_frame()) {
            return false;
          }
        } else {
          spdlog::error("failed to instantiate IMU message");
        }
      }
      // PointCloud2 message
      else if (topic == points_topic) {
        const auto points_msg = m.instantiate<sensor_msgs::PointCloud2>();
        if (points_msg) {
          if (deterministic_replay && pending_scan_end_time) {
            spdlog::error(
              "next PointCloud2 arrived before prior scan obtained "
              "its deterministic IMU coverage");
            return false;
          }
          auto raw_points = glim::extract_raw_points(points_msg);
          if (!raw_points) {
            spdlog::error("failed to extract PointCloud2 fields");
            return false;
          }
          const auto maximum_time = std::max_element(
            raw_points->times.begin(), raw_points->times.end());
          const double scan_end_time =
            raw_points->stamp +
            (maximum_time == raw_points->times.end()
               ? 0.0
               : *maximum_time);
          glim_ros.insert_frame(
            raw_points,
            points_msg->header.seq,
            stamp_ns(m.getTime()),
            stamp_ns(points_msg->header.stamp));
          if (deterministic_replay) {
            pending_scan_end_time = scan_end_time;
            if (!flush_pending_frame()) {
              return false;
            }
          }
        } else {
          spdlog::error("failed to instantiate PointCloud2 message");
        }
      }
      // Image message
      else if (topic == image_topic) {
        // sensor_msgs::CompressedImage
        const auto compressed_img_msg = m.instantiate<sensor_msgs::CompressedImage>();
        if (compressed_img_msg) {
          auto cv_image = cv_bridge::toCvCopy(compressed_img_msg, "bgr8");
          glim_ros.insert_image(compressed_img_msg->header.stamp.toSec(), cv_image->image);
        }

        const auto img_msg = m.instantiate<sensor_msgs::Image>();
        if (img_msg) {
          auto cv_image = cv_bridge::toCvCopy(img_msg, "bgr8");
          glim_ros.insert_image(img_msg->header.stamp.toSec(), cv_image->image);
        }

        if (!compressed_img_msg && !img_msg) {
          spdlog::error("failed to instantiate Image message");
        }
      }

      // Extension modules
      const auto found = subscription_map.find(m.getTopic());
      if (found != subscription_map.end()) {
        for (const auto& sub : found->second) {
          sub->insert_message_instance(m);
        }
      }

      for (int i = 0; i < glim_ros.extensions().size(); i++) {
        if (glim_ros.extensions()[i]->needs_wait()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
          spdlog::warn("throttling the mapping process for extension module {}", i);
          i = -1;
        }
      }

      // Publish clock
      rosgraph_msgs::Clock::Ptr clock_msg(new rosgraph_msgs::Clock);
      clock_msg->clock.sec = m.getTime().sec;
      clock_msg->clock.nsec = m.getTime().nsec;
      clock_pub.publish(clock_msg);
      ros::spinOnce();
      ++bag_event_index;
    }

    if (deterministic_replay) {
      if (pending_scan_end_time &&
          last_dispatched_imu_time < *pending_scan_end_time) {
        spdlog::error(
          "bag ended before final scan obtained deterministic IMU "
          "coverage (scan_end={:.9f}, imu={:.9f})",
          *pending_scan_end_time,
          last_dispatched_imu_time);
        return false;
      }
      if (!flush_pending_frame()) {
        return false;
      }
      spdlog::info(
        "deterministic replay consumed {} bag records",
        bag_event_index);
    }

    return true;
  };

  // Read all rosbags
  bool replay_succeeded = true;
  for (const auto& bag_filename : bag_filenames) {
    if (!read_bag(bag_filename, topics)) {
      replay_succeeded = false;
      break;
    }
  }

  glim_ros.wait(nh.param<bool>("auto_quit", false));
  glim_ros.save("/tmp/dump");

  return replay_succeeded ? 0 : 2;
}
