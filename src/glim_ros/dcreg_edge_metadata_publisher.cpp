#include <glim_ros/dcreg_edge_metadata.hpp>
#include <glim_ros/bounded_spsc_queue.hpp>

#include <glim/odometry/callbacks.hpp>
#include <glim/util/config.hpp>
#include <liorf/DcregEdgeHealthMetadataArray.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unistd.h>

namespace glim::dcreg_edge_metadata {
namespace {

double nanValue() { return std::numeric_limits<double>::quiet_NaN(); }

std::string makeSessionUuid() {
  std::array<std::uint8_t, 16> bytes{};
  std::random_device random;
  for (std::uint8_t& byte : bytes) {
    byte = static_cast<std::uint8_t>(random());
  }
  bytes[6] = static_cast<std::uint8_t>((bytes[6] & 0x0fu) | 0x40u);
  bytes[8] = static_cast<std::uint8_t>((bytes[8] & 0x3fu) | 0x80u);
  std::ostringstream stream;
  stream << std::hex << std::setfill('0');
  for (std::size_t i = 0u; i < bytes.size(); ++i) {
    if (i == 4u || i == 6u || i == 8u || i == 10u) {
      stream << '-';
    }
    stream << std::setw(2) << static_cast<unsigned>(bytes[i]);
  }
  return stream.str();
}

template <typename RosArray>
void copyDigest(const sha256::Digest128& source, RosArray* destination) {
  for (std::size_t i = 0u; i < source.size(); ++i) {
    (*destination)[i] = source[i];
  }
}

void fillNumeric(const NumericSummary& source,
                 liorf::DcregNumericSummary* destination) {
  destination->valid = source.valid;
  destination->denominator = source.denominator;
  destination->minimum = source.minimum;
  destination->median = source.median;
  destination->maximum = source.maximum;
  destination->mean = source.mean;
}

void fillUnavailableNumeric(liorf::DcregNumericSummary* destination) {
  destination->valid = false;
  destination->denominator = 0u;
  destination->minimum = nanValue();
  destination->median = nanValue();
  destination->maximum = nanValue();
  destination->mean = nanValue();
}

double ratio(std::uint32_t numerator, std::uint32_t denominator) {
  return denominator == 0u
             ? nanValue()
             : static_cast<double>(numerator) /
                   static_cast<double>(denominator);
}

}  // namespace

struct Publisher::Impl {
  Impl(ros::NodeHandle& node_, Config config_, std::uint8_t source_agent_)
      : node(node_),
        config(std::move(config_)),
        source_agent(source_agent_),
        session_uuid(makeSessionUuid()),
        health_queue(config.publication_queue_capacity),
        descriptor_queue(config.publication_queue_capacity),
        lineage_tracker(session_uuid, config.configuration_fingerprint),
        maximum_cache_records(std::max<std::size_t>(
            config.publication_queue_capacity,
            config.publication_queue_capacity *
                config.maximum_samples_per_edge)) {
    metadata_publisher = node.advertise<liorf::DcregEdgeHealthMetadataArray>(
        config.topic, 10, false);
    using std::placeholders::_1;
    health_callback_id =
        OdometryEstimationCallbacks::on_scan_dcreg_diagnostics.add(
            std::bind(&Impl::onHealth, this, _1));
    callback_registered = true;
    worker = std::thread(&Impl::workerLoop, this);
    ROS_INFO_STREAM(
        "Stage 2A passive DCReg edge metadata enabled on '" << config.topic
        << "' (schema=" << kSchemaVersion
        << ", semantics=" << kSemanticsVersion
        << ", association=i<k<=j, overflow=drop_newest). Belief mean and "
           "covariance remain unchanged.");
  }

  ~Impl() { shutdown(); }

  void onHealth(const ScanDcregDiagnostics& diagnostics) {
    try {
      const std::uint64_t sequence =
          next_health_sequence.fetch_add(1u, std::memory_order_relaxed) + 1u;
      HealthRecord record = makeHealthRecord(diagnostics, config, sequence);
      if (!health_queue.tryPush(std::move(record))) {
        dropped_health.fetch_add(1u, std::memory_order_relaxed);
        return;
      }
      health_enqueued_high_watermark.store(sequence,
                                           std::memory_order_release);
      wake.notify_one();
    } catch (const std::exception& exception) {
      dropped_health.fetch_add(1u, std::memory_order_relaxed);
      ROS_ERROR_STREAM_THROTTLE(
          5.0, "Stage 2A dropped a health record after a metadata-only "
               "producer failure: " << exception.what());
    } catch (...) {
      dropped_health.fetch_add(1u, std::memory_order_relaxed);
      ROS_ERROR_STREAM_THROTTLE(
          5.0, "Stage 2A dropped a health record after an unknown "
               "metadata-only producer failure.");
    }
  }

  bool enqueue(const liorf::pose_odom_belief_array& message,
               const std::vector<double>& pose_timestamps_sec) {
    try {
      const auto begin = std::chrono::steady_clock::now();
      auto descriptor = std::make_shared<BeliefArrayDescriptor>();
      descriptor->header_sec = message.header.stamp.sec;
      descriptor->header_nsec = message.header.stamp.nsec;
      descriptor->frame_id = message.header.frame_id;
      descriptor->session_uuid = session_uuid;
      descriptor->source_agent = source_agent;
      descriptor->publication_sequence =
          next_publication_sequence.fetch_add(1u, std::memory_order_relaxed) +
          1u;
      descriptor->health_cutoff =
          health_enqueued_high_watermark.load(std::memory_order_acquire);
      descriptor->dropped_health_at_cutoff =
          dropped_health.load(std::memory_order_relaxed);
      descriptor->beliefs.reserve(message.beliefs.size());
      for (std::size_t ordinal = 0u; ordinal < message.beliefs.size();
           ++ordinal) {
        const auto& source = message.beliefs[ordinal];
        BeliefDescriptor belief;
        belief.ordinal = static_cast<std::uint32_t>(ordinal);
        belief.source_agent = source.source_agent;
        belief.from_pose_index = source.from_pose_index;
        belief.to_pose_index = source.to_pose_index;
        belief.from_stamp_sec = source.from_stamp_sec;
        belief.to_stamp_sec = source.to_stamp_sec;
        belief.relax_factor = source.relax_factor;
        std::copy(source.relative_mu.begin(), source.relative_mu.end(),
                  belief.relative_mu.begin());
        std::copy(source.covariance.begin(), source.covariance.end(),
                  belief.covariance.begin());
        populateExpectedPoseKeys(&belief, pose_timestamps_sec,
                                 config.maximum_samples_per_edge);
        descriptor->beliefs.push_back(std::move(belief));
      }
      if (!descriptor_queue.tryPush(descriptor)) {
        dropped_metadata.fetch_add(1u, std::memory_order_relaxed);
        return false;
      }
      const auto finish = std::chrono::steady_clock::now();
      const double elapsed_us =
          std::chrono::duration<double, std::micro>(finish - begin).count();
      descriptor_copy_count.fetch_add(1u, std::memory_order_relaxed);
      descriptor_copy_total_us.fetch_add(
          static_cast<std::uint64_t>(std::llround(elapsed_us * 1000.0)),
          std::memory_order_relaxed);
      wake.notify_one();
      return true;
    } catch (const std::exception& exception) {
      dropped_metadata.fetch_add(1u, std::memory_order_relaxed);
      ROS_ERROR_STREAM_THROTTLE(
          5.0, "Stage 2A dropped a belief metadata descriptor after a "
               "metadata-only producer failure: " << exception.what());
      return false;
    } catch (...) {
      dropped_metadata.fetch_add(1u, std::memory_order_relaxed);
      ROS_ERROR_STREAM_THROTTLE(
          5.0, "Stage 2A dropped a belief metadata descriptor after an "
               "unknown metadata-only producer failure.");
      return false;
    }
  }

  void workerLoop() {
    try {
      while (!stop_requested.load(std::memory_order_acquire) ||
             !health_queue.empty() || !descriptor_queue.empty() ||
             !pending.empty()) {
        bool progressed = drainHealth();
        progressed = drainDescriptors() || progressed;
        progressed = finalizeReadyPending(false) || progressed;
        if (!progressed) {
          std::unique_lock<std::mutex> lock(wake_mutex);
          wake.wait_for(lock, std::chrono::milliseconds(5));
        }
        if (stop_requested.load(std::memory_order_acquire) &&
            health_queue.empty() && descriptor_queue.empty()) {
          finalizeReadyPending(true);
          break;
        }
      }
    } catch (const std::exception& exception) {
      worker_failed.store(true, std::memory_order_release);
      dropped_metadata.fetch_add(pending.size(), std::memory_order_relaxed);
      pending.clear();
      ROS_ERROR_STREAM("Stage 2A metadata worker disabled after a "
                       "metadata-only failure: " << exception.what());
    } catch (...) {
      worker_failed.store(true, std::memory_order_release);
      dropped_metadata.fetch_add(pending.size(), std::memory_order_relaxed);
      pending.clear();
      ROS_ERROR_STREAM("Stage 2A metadata worker disabled after an unknown "
                       "metadata-only failure.");
    }
  }

  bool drainHealth() {
    bool any = false;
    HealthRecord record;
    while (health_queue.tryPop(&record)) {
      any = true;
      lineage_tracker.assign(&record);
      processed_health_high_watermark =
          std::max(processed_health_high_watermark,
                   record.generation_sequence);
      health_cache[record.pose_index].push_back(std::move(record));
      ++cache_record_count;
      maximum_cache_record_count =
          std::max(maximum_cache_record_count, cache_record_count);
      enforceCacheBound();
    }
    return any;
  }

  bool drainDescriptors() {
    bool any = false;
    std::shared_ptr<const BeliefArrayDescriptor> descriptor;
    while (descriptor_queue.tryPop(&descriptor)) {
      pending.push_back(std::move(descriptor));
      maximum_pending = std::max(maximum_pending, pending.size());
      any = true;
    }
    return any;
  }

  bool finalizeReadyPending(bool shutdown) {
    bool any = false;
    auto iterator = pending.begin();
    while (iterator != pending.end()) {
      const bool ready =
          processed_health_high_watermark >= (*iterator)->health_cutoff;
      if (!ready && !shutdown) {
        ++iterator;
        continue;
      }
      publishDescriptor(**iterator, !ready && shutdown);
      iterator = pending.erase(iterator);
      any = true;
    }
    return any;
  }

  std::vector<HealthRecord> recordsFor(const BeliefDescriptor& belief) const {
    std::vector<HealthRecord> records;
    for (const ExpectedPoseKey& expected : belief.expected_pose_keys) {
      const auto found = health_cache.find(expected.pose_index);
      if (found != health_cache.end()) {
        records.insert(records.end(), found->second.begin(), found->second.end());
      }
    }
    return records;
  }

  void publishDescriptor(const BeliefArrayDescriptor& descriptor,
                         bool unresolved_at_shutdown) {
    const auto begin = std::chrono::steady_clock::now();
    liorf::DcregEdgeHealthMetadataArray message;
    message.header.stamp = ros::Time::now();
    message.header.frame_id = descriptor.frame_id;
    message.schema_version = kSchemaVersion;
    message.semantics_version = kSemanticsVersion;
    message.sender_session_uuid = descriptor.session_uuid;
    message.source_agent = descriptor.source_agent;
    message.belief_publication_sequence = descriptor.publication_sequence;
    message.belief_array_header_stamp =
        ros::Time(descriptor.header_sec, descriptor.header_nsec);
    message.belief_array_frame_id = descriptor.frame_id;
    message.source_health_schema_version = ScanDcregDiagnostics::kSchemaVersion;
    copyDigest(config.configuration_fingerprint,
               &message.configuration_fingerprint);
    message.cumulative_dropped_metadata_array_count =
        dropped_metadata.load(std::memory_order_relaxed);
    message.cumulative_dropped_health_record_count =
        dropped_health.load(std::memory_order_relaxed);
    message.cumulative_orphan_health_record_count = orphan_health;
    message.cumulative_cache_anomaly_count = cache_anomalies;
    message.entries.reserve(descriptor.beliefs.size());
    for (const BeliefDescriptor& belief : descriptor.beliefs) {
      const std::vector<HealthRecord> records = recordsFor(belief);
      EdgeSummary summary = summarizeEdge(
          belief, records, config, descriptor.health_cutoff,
          descriptor.dropped_health_at_cutoff);
      if (unresolved_at_shutdown) {
        summary.association_valid = false;
        summary.association_complete = false;
        summary.reason_mask |= kUnresolvedAtShutdown;
      }
      if (!config.publish_unavailable && !summary.absolute_valid &&
          !summary.relative_health_valid) {
        continue;
      }
      liorf::DcregEdgeHealthMetadata entry;
      fillEntry(descriptor, belief, summary, &entry);
      message.entries.push_back(std::move(entry));
    }
    metadata_publisher.publish(message);
    published_metadata.fetch_add(1u, std::memory_order_relaxed);
    pruneCache(descriptor);
    const auto finish = std::chrono::steady_clock::now();
    worker_total_us += std::chrono::duration<double, std::micro>(finish - begin).count();
  }

  void fillEntry(const BeliefArrayDescriptor& descriptor,
                 const BeliefDescriptor& belief,
                 const EdgeSummary& summary,
                 liorf::DcregEdgeHealthMetadata* entry) {
    entry->belief_ordinal = belief.ordinal;
    entry->from_pose_index = belief.from_pose_index;
    entry->to_pose_index = belief.to_pose_index;
    entry->from_stamp_sec = belief.from_stamp_sec;
    entry->to_stamp_sec = belief.to_stamp_sec;
    copyDigest(stableEdgeDigest(descriptor, belief), &entry->stable_edge_digest);
    copyDigest(beliefPayloadDigest(descriptor, belief),
               &entry->belief_payload_digest);
    entry->association_valid = summary.association_valid;
    entry->association_complete = summary.association_complete;
    entry->contiguous_pose_keys = summary.contiguous_pose_keys;
    entry->pose_index_span = summary.pose_index_span;
    entry->expected_sample_count = summary.expected_sample_count;
    entry->observed_sample_count = summary.observed_sample_count;
    entry->valid_hessian_sample_count = summary.valid_hessian_sample_count;
    entry->health_available_sample_count =
        summary.health_available_sample_count;
    entry->unavailable_sample_count = summary.unavailable_sample_count;
    entry->duplicate_sample_count = summary.duplicate_sample_count;
    entry->conflicting_duplicate_count = summary.conflicting_duplicate_count;
    entry->late_sample_count = summary.late_sample_count;
    entry->overflowed_sample_count = summary.overflowed_sample_count;
    entry->reason_mask = summary.reason_mask;
    entry->reference_ready = summary.reference_ready;
    entry->reference_consistent = summary.reference_consistent;
    entry->reference_source = static_cast<std::uint8_t>(summary.reference_source);
    copyDigest(summary.reference_lineage, &entry->reference_lineage_digest);
    entry->reference_none_count = summary.reference_source_counts[0];
    entry->reference_session_count = summary.reference_source_counts[1];
    entry->reference_offline_count = summary.reference_source_counts[2];
    entry->reference_hybrid_count = summary.reference_source_counts[3];
    entry->relative_health_valid = summary.relative_health_valid;
    entry->rotational_health_minimum = summary.rotation_minimum;
    entry->rotational_health_median = summary.rotation_median;
    entry->rotational_health_lower_quantile = summary.rotation_lower_quantile;
    entry->rotational_lower_quantile_valid =
        summary.rotation_lower_quantile_valid;
    entry->translational_health_minimum = summary.translation_minimum;
    entry->translational_health_median = summary.translation_median;
    entry->translational_health_lower_quantile =
        summary.translation_lower_quantile;
    entry->translational_lower_quantile_valid =
        summary.translation_lower_quantile_valid;
    entry->rotational_degraded_count = summary.rotation_degraded_count;
    entry->rotational_degraded_denominator = summary.relative_denominator;
    entry->rotational_degraded_fraction = ratio(
        summary.rotation_degraded_count, summary.relative_denominator);
    entry->translational_degraded_count = summary.translation_degraded_count;
    entry->translational_degraded_denominator = summary.relative_denominator;
    entry->translational_degraded_fraction = ratio(
        summary.translation_degraded_count, summary.relative_denominator);
    entry->longest_rotational_degraded_run =
        summary.longest_rotation_degraded_run;
    entry->longest_translational_degraded_run =
        summary.longest_translation_degraded_run;
    entry->worst_rotational_sample_stamp_sec =
        summary.worst_rotation_stamp_sec;
    entry->worst_translational_sample_stamp_sec =
        summary.worst_translation_stamp_sec;
    entry->absolute_degeneracy_valid = summary.absolute_valid;
    entry->rotational_absolute_degenerate_count =
        summary.rotation_absolute_count;
    entry->rotational_absolute_degenerate_denominator =
        summary.absolute_denominator;
    entry->rotational_absolute_degenerate_fraction = ratio(
        summary.rotation_absolute_count, summary.absolute_denominator);
    entry->translational_absolute_degenerate_count =
        summary.translation_absolute_count;
    entry->translational_absolute_degenerate_denominator =
        summary.absolute_denominator;
    entry->translational_absolute_degenerate_fraction = ratio(
        summary.translation_absolute_count, summary.absolute_denominator);
    entry->worst_rotational_condition_ratio =
        summary.worst_rotation_condition_ratio;
    entry->worst_translational_condition_ratio =
        summary.worst_translation_condition_ratio;
    entry->ambiguity_valid = summary.ambiguity_valid;
    entry->clustered_rotation_count = summary.rotation_clustered_count;
    entry->clustered_rotation_denominator = summary.ambiguity_denominator;
    entry->clustered_rotation_fraction = ratio(
        summary.rotation_clustered_count, summary.ambiguity_denominator);
    entry->clustered_translation_count = summary.translation_clustered_count;
    entry->clustered_translation_denominator = summary.ambiguity_denominator;
    entry->clustered_translation_fraction = ratio(
        summary.translation_clustered_count, summary.ambiguity_denominator);
    entry->low_rotation_alignment_count =
        summary.rotation_low_alignment_count;
    entry->low_rotation_alignment_denominator = summary.ambiguity_denominator;
    entry->low_rotation_alignment_fraction = ratio(
        summary.rotation_low_alignment_count, summary.ambiguity_denominator);
    entry->low_translation_alignment_count =
        summary.translation_low_alignment_count;
    entry->low_translation_alignment_denominator =
        summary.ambiguity_denominator;
    entry->low_translation_alignment_fraction = ratio(
        summary.translation_low_alignment_count, summary.ambiguity_denominator);
    entry->directions_included = false;
    if (config.include_matching_summary) {
      entry->registration_converged_count =
          summary.registration_converged_count;
      entry->registration_converged_denominator = summary.matching_denominator;
      entry->registration_converged_fraction = ratio(
          summary.registration_converged_count, summary.matching_denominator);
      entry->linear_solve_success_count = summary.linear_solve_success_count;
      entry->linear_solve_success_denominator = summary.matching_denominator;
      entry->linear_solve_success_fraction = ratio(
          summary.linear_solve_success_count, summary.matching_denominator);
      fillNumeric(summary.aggregate_initial_cost,
                  &entry->aggregate_initial_cost);
      fillNumeric(summary.aggregate_final_cost, &entry->aggregate_final_cost);
      fillNumeric(summary.aggregate_cost_reduction,
                  &entry->aggregate_cost_reduction);
    } else {
      entry->registration_converged_fraction = nanValue();
      entry->linear_solve_success_fraction = nanValue();
      fillUnavailableNumeric(&entry->aggregate_initial_cost);
      fillUnavailableNumeric(&entry->aggregate_final_cost);
      fillUnavailableNumeric(&entry->aggregate_cost_reduction);
    }
    if (config.include_support_summary) {
      fillNumeric(summary.aggregate_source_point_count,
                  &entry->aggregate_source_point_count);
      fillNumeric(summary.aggregate_inlier_count,
                  &entry->aggregate_inlier_count);
      fillNumeric(summary.aggregate_inlier_fraction,
                  &entry->aggregate_inlier_fraction);
      fillNumeric(summary.aggregate_hessian_trace,
                  &entry->aggregate_hessian_trace);
      fillNumeric(summary.aggregate_hessian_scale,
                  &entry->aggregate_hessian_scale);
      fillNumeric(summary.aggregate_hessian_rank,
                  &entry->aggregate_hessian_rank);
      fillNumeric(summary.aggregate_hessian_condition,
                  &entry->aggregate_hessian_condition);
    } else {
      fillUnavailableNumeric(&entry->aggregate_source_point_count);
      fillUnavailableNumeric(&entry->aggregate_inlier_count);
      fillUnavailableNumeric(&entry->aggregate_inlier_fraction);
      fillUnavailableNumeric(&entry->aggregate_hessian_trace);
      fillUnavailableNumeric(&entry->aggregate_hessian_scale);
      fillUnavailableNumeric(&entry->aggregate_hessian_rank);
      fillUnavailableNumeric(&entry->aggregate_hessian_condition);
    }
    entry->resolution_summaries.reserve(summary.resolutions.size());
    for (const ResolutionSummary& source : summary.resolutions) {
      liorf::DcregResolutionSupportSummary destination;
      destination.factor_index = source.factor_index;
      destination.resolution = source.resolution;
      destination.sample_count = source.sample_count;
      destination.valid_sample_count = source.valid_sample_count;
      if (config.include_support_summary) {
        fillNumeric(source.source_point_count, &destination.source_point_count);
        fillNumeric(source.inlier_count, &destination.inlier_count);
        fillNumeric(source.inlier_fraction, &destination.inlier_fraction);
        fillNumeric(source.hessian_trace, &destination.hessian_trace);
        fillNumeric(source.hessian_scale, &destination.hessian_scale);
        fillNumeric(source.hessian_rank, &destination.hessian_rank);
        fillNumeric(source.hessian_condition, &destination.hessian_condition);
      } else {
        fillUnavailableNumeric(&destination.source_point_count);
        fillUnavailableNumeric(&destination.inlier_count);
        fillUnavailableNumeric(&destination.inlier_fraction);
        fillUnavailableNumeric(&destination.hessian_trace);
        fillUnavailableNumeric(&destination.hessian_scale);
        fillUnavailableNumeric(&destination.hessian_rank);
        fillUnavailableNumeric(&destination.hessian_condition);
      }
      if (config.include_matching_summary) {
        fillNumeric(source.initial_cost, &destination.initial_cost);
        fillNumeric(source.final_cost, &destination.final_cost);
        fillNumeric(source.cost_reduction, &destination.cost_reduction);
      } else {
        fillUnavailableNumeric(&destination.initial_cost);
        fillUnavailableNumeric(&destination.final_cost);
        fillUnavailableNumeric(&destination.cost_reduction);
      }
      entry->resolution_summaries.push_back(std::move(destination));
    }
    entry->metadata_creation_stamp = ros::Time::now();
    entry->metadata_sequence =
        next_metadata_sequence.fetch_add(1u, std::memory_order_relaxed) + 1u;
    entry->cumulative_dropped_metadata_array_count =
        dropped_metadata.load(std::memory_order_relaxed);
    entry->cumulative_dropped_health_record_count =
        dropped_health.load(std::memory_order_relaxed);
    entry->source_health_schema_version = ScanDcregDiagnostics::kSchemaVersion;
  }

  void pruneCache(const BeliefArrayDescriptor& descriptor) {
    std::size_t oldest_needed = std::numeric_limits<std::size_t>::max();
    for (const BeliefDescriptor& belief : descriptor.beliefs) {
      if (!belief.expected_pose_keys.empty()) {
        oldest_needed = std::min(
            oldest_needed, belief.expected_pose_keys.front().pose_index);
      }
    }
    for (const auto& pending_descriptor : pending) {
      for (const BeliefDescriptor& belief : pending_descriptor->beliefs) {
        if (!belief.expected_pose_keys.empty()) {
          oldest_needed = std::min(
              oldest_needed, belief.expected_pose_keys.front().pose_index);
        }
      }
    }
    if (oldest_needed == std::numeric_limits<std::size_t>::max()) {
      return;
    }
    auto iterator = health_cache.begin();
    while (iterator != health_cache.end() && iterator->first < oldest_needed) {
      cache_record_count -= iterator->second.size();
      iterator = health_cache.erase(iterator);
    }
  }

  void enforceCacheBound() {
    while (cache_record_count > maximum_cache_records &&
           !health_cache.empty()) {
      cache_record_count -= health_cache.begin()->second.size();
      health_cache.erase(health_cache.begin());
      ++cache_anomalies;
    }
  }

  void shutdown() {
    bool expected = false;
    if (!shutdown_started.compare_exchange_strong(expected, true)) {
      return;
    }
    if (callback_registered) {
      OdometryEstimationCallbacks::on_scan_dcreg_diagnostics.remove(
          health_callback_id);
      callback_registered = false;
    }
    stop_requested.store(true, std::memory_order_release);
    wake.notify_one();
    if (worker.joinable()) {
      worker.join();
    }
    metadata_publisher.shutdown();
    const std::uint64_t copy_count =
        descriptor_copy_count.load(std::memory_order_relaxed);
    const double mean_descriptor_copy_us =
        copy_count == 0u
            ? 0.0
            : static_cast<double>(descriptor_copy_total_us.load(
                  std::memory_order_relaxed)) /
                  (1000.0 * static_cast<double>(copy_count));
    const std::uint64_t published =
        published_metadata.load(std::memory_order_relaxed);
    const double mean_worker_us =
        published == 0u ? 0.0
                        : worker_total_us / static_cast<double>(published);
    ROS_INFO_STREAM(
        "Stage 2A metadata stopped: published="
        << published
        << ", dropped_arrays="
        << dropped_metadata.load(std::memory_order_relaxed)
        << ", dropped_health="
        << dropped_health.load(std::memory_order_relaxed)
        << ", max_health_queue=" << health_queue.maximumDepth()
        << ", max_descriptor_queue=" << descriptor_queue.maximumDepth()
        << ", max_pending=" << maximum_pending
        << ", max_cache_records=" << maximum_cache_record_count
        << ", cache_anomalies=" << cache_anomalies
        << ", orphan_health=" << orphan_health
        << ", worker_failed="
        << (worker_failed.load(std::memory_order_relaxed) ? "true" : "false")
        << ", mean_descriptor_copy_us=" << mean_descriptor_copy_us
        << ", mean_worker_us_per_array=" << mean_worker_us
        << ", producer_waits=0.");
  }

  ros::NodeHandle node;
  Config config;
  std::uint8_t source_agent = 0u;
  std::string session_uuid;
  ros::Publisher metadata_publisher;
  int health_callback_id = -1;
  bool callback_registered = false;
  std::thread worker;
  BoundedSpscQueue<HealthRecord> health_queue;
  BoundedSpscQueue<std::shared_ptr<const BeliefArrayDescriptor>> descriptor_queue;
  ReferenceLineageTracker lineage_tracker;
  const std::size_t maximum_cache_records;
  std::map<std::size_t, std::vector<HealthRecord>> health_cache;
  std::size_t cache_record_count = 0u;
  std::size_t maximum_cache_record_count = 0u;
  std::deque<std::shared_ptr<const BeliefArrayDescriptor>> pending;
  std::size_t maximum_pending = 0u;
  std::uint64_t processed_health_high_watermark = 0u;
  std::uint64_t orphan_health = 0u;
  std::uint64_t cache_anomalies = 0u;
  double worker_total_us = 0.0;
  std::mutex wake_mutex;
  std::condition_variable wake;
  std::atomic<bool> stop_requested{false};
  std::atomic<bool> shutdown_started{false};
  std::atomic<bool> worker_failed{false};
  std::atomic<std::uint64_t> next_health_sequence{0u};
  std::atomic<std::uint64_t> health_enqueued_high_watermark{0u};
  std::atomic<std::uint64_t> next_publication_sequence{0u};
  std::atomic<std::uint64_t> next_metadata_sequence{0u};
  std::atomic<std::uint64_t> dropped_health{0u};
  std::atomic<std::uint64_t> dropped_metadata{0u};
  std::atomic<std::uint64_t> published_metadata{0u};
  std::atomic<std::uint64_t> descriptor_copy_count{0u};
  std::atomic<std::uint64_t> descriptor_copy_total_us{0u};
};

Publisher::Publisher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Publisher::~Publisher() { shutdown(); }

std::unique_ptr<Publisher> Publisher::create(ros::NodeHandle& node,
                                             std::uint8_t source_agent) {
  Config config;
  bool section_present = false;
  bool stage1_log_only = false;
  std::string error;
  const std::string path = GlobalConfig::get_config_path("config_odometry");
  if (!loadConfig(path, &config, &section_present, &stage1_log_only, &error)) {
    ROS_ERROR_STREAM("Invalid Stage 2A configuration; disabling only edge "
                     "metadata: " << error);
    return nullptr;
  }
  if (!section_present || !config.enabled) {
    return nullptr;
  }
  if (!stage1_log_only) {
    ROS_WARN_STREAM("dcreg_edge_metadata.enabled=true requires frozen Stage 1 "
                    "dcreg_health.mode=log_only; Stage 2A self-disabled and "
                    "did not enable Stage 1.");
    return nullptr;
  }
  try {
    return std::unique_ptr<Publisher>(
        new Publisher(std::make_unique<Impl>(node, std::move(config),
                                             source_agent)));
  } catch (const std::exception& exception) {
    ROS_ERROR_STREAM("Stage 2A failed to create its optional metadata-only "
                     "resources and was disabled: " << exception.what());
  } catch (...) {
    ROS_ERROR_STREAM("Stage 2A failed to create its optional metadata-only "
                     "resources and was disabled.");
  }
  return nullptr;
}

bool Publisher::enqueueBeliefArray(
    const liorf::pose_odom_belief_array& message,
    const std::vector<double>& pose_timestamps_sec) {
  return impl_ && impl_->enqueue(message, pose_timestamps_sec);
}

void Publisher::shutdown() {
  if (impl_) {
    impl_->shutdown();
  }
}

std::uint64_t Publisher::droppedMetadataArrays() const {
  return impl_ ? impl_->dropped_metadata.load(std::memory_order_relaxed) : 0u;
}

std::uint64_t Publisher::droppedHealthRecords() const {
  return impl_ ? impl_->dropped_health.load(std::memory_order_relaxed) : 0u;
}

}  // namespace glim::dcreg_edge_metadata
