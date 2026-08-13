#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <glim/odometry/scan_dcreg_diagnostics.hpp>
#include <glim_ros/sha256.hpp>
#include <liorf/pose_odom_belief_array.h>
#include <ros/ros.h>

namespace glim::dcreg_edge_metadata {

constexpr std::uint32_t kSchemaVersion = 1u;
constexpr std::uint32_t kSemanticsVersion = 1u;

enum Reason : std::uint32_t {
  kReasonNone = 0u,
  kNoExpectedSamples = 1u << 0u,
  kNoObservedSamples = 1u << 1u,
  kOnlyInvalidSamples = 1u << 2u,
  kTimestampMismatch = 1u << 3u,
  kNonMonotonicTimestamps = 1u << 4u,
  kConflictingDuplicate = 1u << 5u,
  kSampleLimitExceeded = 1u << 6u,
  kMissingReference = 1u << 7u,
  kInconsistentReferenceLineage = 1u << 8u,
  kHealthQueueOverflow = 1u << 9u,
  kCacheAnomaly = 1u << 10u,
  kUnresolvedAtShutdown = 1u << 11u,
  kDigestMismatch = 1u << 12u,
};

enum class ReferenceSource : std::uint8_t {
  None = 0u,
  Session = 1u,
  Offline = 2u,
  HybridOffline = 3u,
  HybridSessionAdapted = 4u,
  MixedCompatible = 5u,
};

struct Config {
  bool enabled = false;
  std::string topic = "/glim/cbs/dcreg_edge_health_metadata";
  double pose_timestamp_tolerance_sec = 1.0e-6;
  std::size_t minimum_valid_samples = 1u;
  std::size_t maximum_samples_per_edge = 64u;
  double lower_quantile = 0.10;
  std::size_t minimum_samples_for_lower_quantile = 10u;
  bool publish_unavailable = true;
  bool include_absolute_degeneracy = true;
  bool include_relative_health = true;
  bool include_support_summary = true;
  bool include_matching_summary = true;
  std::size_t publication_queue_capacity = 256u;
  std::string overflow_policy = "drop_newest";
  double minimum_axis_alignment_confidence = 0.70;
  sha256::Digest128 configuration_fingerprint{};
};

struct NumericSummary {
  bool valid = false;
  std::uint32_t denominator = 0u;
  double minimum = 0.0;
  double median = 0.0;
  double maximum = 0.0;
  double mean = 0.0;
};

struct ResolutionRecord {
  int factor_index = -1;
  double resolution = 0.0;
  bool valid = false;
  double source_point_count = 0.0;
  double inlier_count = 0.0;
  double inlier_fraction = 0.0;
  double initial_cost = 0.0;
  double final_cost = 0.0;
  double cost_reduction = 0.0;
  double hessian_trace = 0.0;
  double hessian_scale = 0.0;
  double hessian_rank = 0.0;
  double hessian_condition = 0.0;
};

struct HealthRecord {
  std::uint64_t generation_sequence = 0u;
  std::uint32_t schema_version = 0u;
  std::size_t pose_index = 0u;
  double stamp_sec = 0.0;
  bool valid = false;
  bool factorization_ok = false;
  bool reference_ready = false;
  bool health_available = false;
  bool registration_converged = false;
  bool linear_solve_success = false;
  bool baseline_update_accepted = false;
  ReferenceSource reference_source = ReferenceSource::None;
  sha256::Digest128 reference_lineage{};
  bool reference_lineage_valid = false;
  std::array<double, 3> rotation_reference_ratios{};
  std::array<double, 3> translation_reference_ratios{};

  double rotation_health = 0.0;
  double translation_health = 0.0;
  bool rotation_relative_degraded = false;
  bool translation_relative_degraded = false;
  bool rotation_absolute_degenerate = false;
  bool translation_absolute_degenerate = false;
  bool rotation_clustered = false;
  bool translation_clustered = false;
  bool rotation_low_alignment = false;
  bool translation_low_alignment = false;
  double worst_rotation_condition_ratio = 0.0;
  double worst_translation_condition_ratio = 0.0;

  double aggregate_source_point_count = 0.0;
  double aggregate_inlier_count = 0.0;
  double aggregate_inlier_fraction = 0.0;
  double aggregate_initial_cost = 0.0;
  double aggregate_final_cost = 0.0;
  double aggregate_cost_reduction = 0.0;
  double aggregate_hessian_trace = 0.0;
  double aggregate_hessian_scale = 0.0;
  double aggregate_hessian_rank = 0.0;
  double aggregate_hessian_condition = 0.0;
  std::vector<ResolutionRecord> resolutions;
  sha256::Digest128 payload_digest{};
};

struct ExpectedPoseKey {
  std::size_t pose_index = 0u;
  double stamp_sec = 0.0;
};

struct BeliefDescriptor {
  std::uint32_t ordinal = 0u;
  std::uint8_t source_agent = 0u;
  std::uint32_t from_pose_index = 0u;
  std::uint32_t to_pose_index = 0u;
  double from_stamp_sec = 0.0;
  double to_stamp_sec = 0.0;
  std::array<double, 6> relative_mu{};
  std::array<double, 36> covariance{};
  double relax_factor = 0.0;
  std::vector<ExpectedPoseKey> expected_pose_keys;
  std::uint32_t expected_sample_count = 0u;
  bool contiguous_pose_keys = false;
  bool expected_list_complete = true;
};

struct BeliefArrayDescriptor {
  std::uint32_t header_sec = 0u;
  std::uint32_t header_nsec = 0u;
  std::string frame_id;
  std::string session_uuid;
  std::uint8_t source_agent = 0u;
  std::uint64_t publication_sequence = 0u;
  std::uint64_t health_cutoff = 0u;
  std::uint64_t dropped_health_at_cutoff = 0u;
  std::vector<BeliefDescriptor> beliefs;
};

struct ResolutionSummary {
  int factor_index = -1;
  double resolution = 0.0;
  std::uint32_t sample_count = 0u;
  std::uint32_t valid_sample_count = 0u;
  NumericSummary source_point_count;
  NumericSummary inlier_count;
  NumericSummary inlier_fraction;
  NumericSummary initial_cost;
  NumericSummary final_cost;
  NumericSummary cost_reduction;
  NumericSummary hessian_trace;
  NumericSummary hessian_scale;
  NumericSummary hessian_rank;
  NumericSummary hessian_condition;
};

struct EdgeSummary {
  bool association_valid = false;
  bool association_complete = false;
  bool contiguous_pose_keys = false;
  std::uint32_t pose_index_span = 0u;
  std::uint32_t expected_sample_count = 0u;
  std::uint32_t observed_sample_count = 0u;
  std::uint32_t valid_hessian_sample_count = 0u;
  std::uint32_t health_available_sample_count = 0u;
  std::uint32_t unavailable_sample_count = 0u;
  std::uint32_t duplicate_sample_count = 0u;
  std::uint32_t conflicting_duplicate_count = 0u;
  std::uint32_t late_sample_count = 0u;
  std::uint32_t overflowed_sample_count = 0u;
  std::uint32_t reason_mask = kReasonNone;

  bool reference_ready = false;
  bool reference_consistent = false;
  ReferenceSource reference_source = ReferenceSource::None;
  sha256::Digest128 reference_lineage{};
  std::array<std::uint32_t, 4> reference_source_counts{};

  bool relative_health_valid = false;
  double rotation_minimum = 0.0;
  double rotation_median = 0.0;
  double rotation_lower_quantile = 0.0;
  bool rotation_lower_quantile_valid = false;
  double translation_minimum = 0.0;
  double translation_median = 0.0;
  double translation_lower_quantile = 0.0;
  bool translation_lower_quantile_valid = false;
  std::uint32_t rotation_degraded_count = 0u;
  std::uint32_t translation_degraded_count = 0u;
  std::uint32_t relative_denominator = 0u;
  std::uint32_t longest_rotation_degraded_run = 0u;
  std::uint32_t longest_translation_degraded_run = 0u;
  double worst_rotation_stamp_sec = 0.0;
  double worst_translation_stamp_sec = 0.0;

  bool absolute_valid = false;
  std::uint32_t rotation_absolute_count = 0u;
  std::uint32_t translation_absolute_count = 0u;
  std::uint32_t absolute_denominator = 0u;
  double worst_rotation_condition_ratio = 0.0;
  double worst_translation_condition_ratio = 0.0;

  bool ambiguity_valid = false;
  std::uint32_t rotation_clustered_count = 0u;
  std::uint32_t translation_clustered_count = 0u;
  std::uint32_t rotation_low_alignment_count = 0u;
  std::uint32_t translation_low_alignment_count = 0u;
  std::uint32_t ambiguity_denominator = 0u;

  std::uint32_t registration_converged_count = 0u;
  std::uint32_t linear_solve_success_count = 0u;
  std::uint32_t matching_denominator = 0u;
  NumericSummary aggregate_source_point_count;
  NumericSummary aggregate_inlier_count;
  NumericSummary aggregate_inlier_fraction;
  NumericSummary aggregate_initial_cost;
  NumericSummary aggregate_final_cost;
  NumericSummary aggregate_cost_reduction;
  NumericSummary aggregate_hessian_trace;
  NumericSummary aggregate_hessian_scale;
  NumericSummary aggregate_hessian_rank;
  NumericSummary aggregate_hessian_condition;
  std::vector<ResolutionSummary> resolutions;
};

HealthRecord makeHealthRecord(const ScanDcregDiagnostics& diagnostics,
                              const Config& config,
                              std::uint64_t generation_sequence);
NumericSummary summarizeFinite(std::vector<double> values);
EdgeSummary summarizeEdge(const BeliefDescriptor& belief,
                          const std::vector<HealthRecord>& records,
                          const Config& config,
                          std::uint64_t cutoff,
                          std::uint64_t dropped_health_at_cutoff);

std::vector<std::uint8_t> canonicalBeliefPayload(
    const BeliefArrayDescriptor& array,
    const BeliefDescriptor& belief);
sha256::Digest128 stableEdgeDigest(const BeliefArrayDescriptor& array,
                                   const BeliefDescriptor& belief);
sha256::Digest128 beliefPayloadDigest(const BeliefArrayDescriptor& array,
                                      const BeliefDescriptor& belief);
void populateExpectedPoseKeys(BeliefDescriptor* belief,
                              const std::vector<double>& pose_timestamps_sec,
                              std::size_t maximum_samples_per_edge);

bool loadConfig(const std::string& odometry_config_path,
                Config* config,
                bool* section_present,
                bool* stage1_log_only,
                std::string* error);

class ReferenceLineageTracker {
 public:
  ReferenceLineageTracker(std::string session_uuid,
                          sha256::Digest128 configuration_fingerprint);
  void assign(HealthRecord* record);

 private:
  static int sourceFamily(ReferenceSource source);
  static bool compatibleTransition(int previous, int current);

  std::string session_uuid_;
  sha256::Digest128 configuration_fingerprint_{};
  bool active_ = false;
  int active_family_ = 0;
  std::uint64_t generation_ = 0u;
  sha256::Digest128 active_digest_{};
};

class Publisher {
 public:
  static std::unique_ptr<Publisher> create(ros::NodeHandle& node,
                                           std::uint8_t source_agent);
  ~Publisher();

  Publisher(const Publisher&) = delete;
  Publisher& operator=(const Publisher&) = delete;

  bool enqueueBeliefArray(const liorf::pose_odom_belief_array& message,
                          const std::vector<double>& pose_timestamps_sec);
  void shutdown();
  std::uint64_t droppedMetadataArrays() const;
  std::uint64_t droppedHealthRecords() const;

 private:
  struct Impl;
  explicit Publisher(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace glim::dcreg_edge_metadata
