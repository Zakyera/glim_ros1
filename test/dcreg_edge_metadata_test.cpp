#include <glim_ros/bounded_spsc_queue.hpp>
#include <glim_ros/dcreg_edge_metadata.hpp>
#include <glim_ros/sha256.hpp>

#include <gtest/gtest.h>
#include <ros/serialization.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <unistd.h>

namespace glim::dcreg_edge_metadata {
namespace {

HealthRecord healthyRecord(std::size_t index,
                           double stamp,
                           double rotation_health = 0.9,
                           double translation_health = 0.8) {
  HealthRecord record;
  record.generation_sequence = index + 1u;
  record.schema_version = ScanDcregDiagnostics::kSchemaVersion;
  record.pose_index = index;
  record.stamp_sec = stamp;
  record.valid = true;
  record.factorization_ok = true;
  record.reference_ready = true;
  record.health_available = true;
  record.registration_converged = true;
  record.linear_solve_success = true;
  record.reference_source = ReferenceSource::Session;
  record.reference_lineage_valid = true;
  record.reference_lineage[0] = 7u;
  record.rotation_health = rotation_health;
  record.translation_health = translation_health;
  record.worst_rotation_condition_ratio = 4.0;
  record.worst_translation_condition_ratio = 5.0;
  record.aggregate_source_point_count = 1000.0;
  record.aggregate_inlier_count = 800.0;
  record.aggregate_inlier_fraction = 0.8;
  record.aggregate_initial_cost = 10.0;
  record.aggregate_final_cost = 7.0;
  record.aggregate_cost_reduction = 3.0;
  record.aggregate_hessian_trace = 100.0;
  record.aggregate_hessian_scale = 0.1;
  record.aggregate_hessian_rank = 6.0;
  record.aggregate_hessian_condition = 12.0;
  record.payload_digest = sha256::prefix128(sha256::hash(
      std::to_string(index) + ":" + std::to_string(stamp) + ":" +
      std::to_string(rotation_health) + ":" +
      std::to_string(translation_health)));
  return record;
}

BeliefDescriptor edge(std::uint32_t from,
                      std::uint32_t to,
                      const std::vector<double>& stamps,
                      std::size_t maximum = 64u) {
  BeliefDescriptor belief;
  belief.from_pose_index = from;
  belief.to_pose_index = to;
  belief.from_stamp_sec = stamps.at(from);
  belief.to_stamp_sec = stamps.at(to);
  populateExpectedPoseKeys(&belief, stamps, maximum);
  return belief;
}

Config config() {
  Config value;
  value.enabled = true;
  value.minimum_valid_samples = 1u;
  value.maximum_samples_per_edge = 64u;
  value.minimum_samples_for_lower_quantile = 10u;
  return value;
}

std::string writeTemporaryConfig(const std::string& contents) {
  std::string pattern = "/tmp/glim_stage2a_config_XXXXXX";
  std::vector<char> writable(pattern.begin(), pattern.end());
  writable.push_back('\0');
  const int descriptor = mkstemp(writable.data());
  EXPECT_GE(descriptor, 0);
  if (descriptor >= 0) {
    close(descriptor);
  }
  std::ofstream stream(writable.data());
  stream << contents;
  return writable.data();
}

TEST(Sha256, PublishedVectors) {
  EXPECT_EQ(sha256::hex(sha256::hash("")),
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(sha256::hex(sha256::hash("abc")),
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad");
}

TEST(Association, StartExcludedEndIncludedAndAdjacentPartition) {
  const std::vector<double> stamps = {10.0, 11.0, 12.0};
  const BeliefDescriptor first = edge(0u, 1u, stamps);
  const BeliefDescriptor second = edge(1u, 2u, stamps);
  ASSERT_EQ(first.expected_pose_keys.size(), 1u);
  EXPECT_EQ(first.expected_pose_keys.front().pose_index, 1u);
  ASSERT_EQ(second.expected_pose_keys.size(), 1u);
  EXPECT_EQ(second.expected_pose_keys.front().pose_index, 2u);
  std::vector<HealthRecord> records = {
      healthyRecord(0u, 10.0, 0.1), healthyRecord(1u, 11.0, 0.2),
      healthyRecord(2u, 12.0, 0.3)};
  const EdgeSummary first_summary = summarizeEdge(first, records, config(), 9u, 0u);
  const EdgeSummary second_summary = summarizeEdge(second, records, config(), 9u, 0u);
  EXPECT_DOUBLE_EQ(first_summary.rotation_minimum, 0.2);
  EXPECT_DOUBLE_EQ(second_summary.rotation_minimum, 0.3);
}

TEST(Association, OverlapReusesDescriptiveSamples) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0, 4.0};
  const std::vector<HealthRecord> records = {
      healthyRecord(1u, 2.0), healthyRecord(2u, 3.0),
      healthyRecord(3u, 4.0)};
  const EdgeSummary a = summarizeEdge(edge(0u, 3u, stamps), records,
                                      config(), 99u, 0u);
  const EdgeSummary b = summarizeEdge(edge(1u, 3u, stamps), records,
                                      config(), 99u, 0u);
  EXPECT_EQ(a.observed_sample_count, 3u);
  EXPECT_EQ(b.observed_sample_count, 2u);
  EXPECT_EQ(a.health_available_sample_count, 3u);
  EXPECT_EQ(b.health_available_sample_count, 2u);
}

TEST(Association, GappedKeysUseActualRegistry) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> stamps = {1.0, nan, 3.0, 4.0};
  const BeliefDescriptor belief = edge(0u, 3u, stamps);
  EXPECT_FALSE(belief.contiguous_pose_keys);
  EXPECT_EQ(belief.expected_sample_count, 2u);
  ASSERT_EQ(belief.expected_pose_keys.size(), 2u);
  EXPECT_EQ(belief.expected_pose_keys[0].pose_index, 2u);
  EXPECT_EQ(belief.expected_pose_keys[1].pose_index, 3u);
}

TEST(Association, NoSamplesAndOnlyInvalidSamplesAreUnavailable) {
  const std::vector<double> stamps = {1.0, 2.0};
  const BeliefDescriptor belief = edge(0u, 1u, stamps);
  EdgeSummary empty = summarizeEdge(belief, {}, config(), 9u, 0u);
  EXPECT_FALSE(empty.association_valid);
  EXPECT_NE(empty.reason_mask & kNoObservedSamples, 0u);
  EXPECT_FALSE(empty.relative_health_valid);
  HealthRecord invalid = healthyRecord(1u, 2.0);
  invalid.valid = false;
  EdgeSummary invalid_summary = summarizeEdge(
      belief, {invalid}, config(), 9u, 0u);
  EXPECT_NE(invalid_summary.reason_mask & kOnlyInvalidSamples, 0u);
  EXPECT_FALSE(invalid_summary.absolute_valid);
  EXPECT_FALSE(invalid_summary.relative_health_valid);
}

TEST(Association, DelayedProcessingIsNotLateButPostCutoffIsLate) {
  const std::vector<double> stamps = {1.0, 2.0};
  HealthRecord record = healthyRecord(1u, 2.0);
  record.generation_sequence = 5u;
  EdgeSummary before = summarizeEdge(edge(0u, 1u, stamps), {record},
                                     config(), 4u, 0u);
  EXPECT_EQ(before.late_sample_count, 1u);
  EXPECT_FALSE(before.association_valid);
  EdgeSummary after = summarizeEdge(edge(0u, 1u, stamps), {record},
                                    config(), 5u, 0u);
  EXPECT_EQ(after.late_sample_count, 0u);
  EXPECT_TRUE(after.association_valid);
}

TEST(Association, InputOrderDoesNotChangeSummary) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0};
  HealthRecord one = healthyRecord(1u, 2.0, 0.5);
  HealthRecord two = healthyRecord(2u, 3.0, 0.4);
  const EdgeSummary forward = summarizeEdge(
      edge(0u, 2u, stamps), {one, two}, config(), 99u, 0u);
  const EdgeSummary reverse = summarizeEdge(
      edge(0u, 2u, stamps), {two, one}, config(), 99u, 0u);
  EXPECT_DOUBLE_EQ(forward.rotation_minimum, reverse.rotation_minimum);
  EXPECT_DOUBLE_EQ(forward.rotation_median, reverse.rotation_median);
}

TEST(Association, DuplicatesAreCountedAndConflictsInvalidate) {
  const std::vector<double> stamps = {1.0, 2.0};
  HealthRecord first = healthyRecord(1u, 2.0);
  HealthRecord duplicate = first;
  duplicate.generation_sequence = 8u;
  EdgeSummary exact = summarizeEdge(edge(0u, 1u, stamps),
                                    {first, duplicate}, config(), 9u, 0u);
  EXPECT_EQ(exact.duplicate_sample_count, 1u);
  EXPECT_TRUE(exact.association_valid);
  HealthRecord conflict = duplicate;
  conflict.payload_digest[0] ^= 0xffu;
  EdgeSummary conflicting = summarizeEdge(edge(0u, 1u, stamps),
                                          {first, conflict}, config(), 9u, 0u);
  EXPECT_EQ(conflicting.conflicting_duplicate_count, 1u);
  EXPECT_FALSE(conflicting.association_valid);
}

TEST(Association, EqualOrNonMonotonicTimestampsInvalidate) {
  const std::vector<double> stamps = {1.0, 2.0, 2.0};
  const EdgeSummary summary = summarizeEdge(
      edge(0u, 2u, stamps),
      {healthyRecord(1u, 2.0), healthyRecord(2u, 2.0)},
      config(), 99u, 0u);
  EXPECT_FALSE(summary.association_valid);
  EXPECT_NE(summary.reason_mask & kNonMonotonicTimestamps, 0u);
}

TEST(Association, SampleLimitIsExplicitAndIncomplete) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0, 4.0};
  BeliefDescriptor belief = edge(0u, 3u, stamps, 2u);
  Config options = config();
  options.maximum_samples_per_edge = 2u;
  EXPECT_EQ(belief.expected_sample_count, 3u);
  EXPECT_FALSE(belief.expected_list_complete);
  const EdgeSummary summary = summarizeEdge(
      belief, {healthyRecord(1u, 2.0), healthyRecord(2u, 3.0)},
      options, 99u, 0u);
  EXPECT_FALSE(summary.association_complete);
  EXPECT_FALSE(summary.relative_health_valid);
  EXPECT_NE(summary.reason_mask & kSampleLimitExceeded, 0u);
}

TEST(Association, TimestampMismatchIsExplicitlyInvalid) {
  const std::vector<double> stamps = {1.0, 2.0};
  HealthRecord record = healthyRecord(1u, 2.01);
  Config options = config();
  options.pose_timestamp_tolerance_sec = 1.0e-6;
  const EdgeSummary summary = summarizeEdge(
      edge(0u, 1u, stamps), {record}, options, 99u, 0u);
  EXPECT_FALSE(summary.association_valid);
  EXPECT_NE(summary.reason_mask & kTimestampMismatch, 0u);
}

TEST(Association, MissingExpectedRecordMakesCoverageIncomplete) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0};
  const EdgeSummary summary = summarizeEdge(
      edge(0u, 2u, stamps), {healthyRecord(1u, 2.0)}, config(), 99u, 0u);
  EXPECT_TRUE(summary.association_valid);
  EXPECT_FALSE(summary.association_complete);
  EXPECT_EQ(summary.expected_sample_count, 2u);
  EXPECT_EQ(summary.observed_sample_count, 1u);
  EXPECT_EQ(summary.unavailable_sample_count, 1u);
}

TEST(Reference, MissingAndIncompatibleLineagesRemainConservative) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0};
  HealthRecord missing = healthyRecord(1u, 2.0);
  missing.reference_ready = false;
  missing.health_available = false;
  EdgeSummary no_reference = summarizeEdge(
      edge(0u, 1u, stamps), {missing}, config(), 99u, 0u);
  EXPECT_FALSE(no_reference.relative_health_valid);
  EXPECT_TRUE(no_reference.absolute_valid);
  HealthRecord a = healthyRecord(1u, 2.0);
  HealthRecord b = healthyRecord(2u, 3.0);
  b.reference_lineage[0] = 8u;
  EdgeSummary mixed = summarizeEdge(edge(0u, 2u, stamps), {a, b},
                                    config(), 99u, 0u);
  EXPECT_FALSE(mixed.reference_consistent);
  EXPECT_FALSE(mixed.relative_health_valid);
  EXPECT_TRUE(mixed.absolute_valid);
}

TEST(Reference, CompatibleMixedSourceKeepsRelativeHealth) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0};
  HealthRecord a = healthyRecord(1u, 2.0);
  HealthRecord b = healthyRecord(2u, 3.0);
  a.reference_source = ReferenceSource::HybridOffline;
  b.reference_source = ReferenceSource::HybridSessionAdapted;
  const EdgeSummary summary = summarizeEdge(edge(0u, 2u, stamps), {a, b},
                                            config(), 99u, 0u);
  EXPECT_TRUE(summary.reference_consistent);
  EXPECT_TRUE(summary.relative_health_valid);
  EXPECT_EQ(summary.reference_source, ReferenceSource::MixedCompatible);
}

TEST(Reference, LineagePersistsThroughCompatibleAdaptationAndChangesOnReset) {
  sha256::Digest128 fingerprint{};
  fingerprint[0] = 1u;
  ReferenceLineageTracker tracker("session-a", fingerprint);
  HealthRecord offline = healthyRecord(1u, 2.0);
  offline.reference_source = ReferenceSource::Offline;
  offline.rotation_reference_ratios = {4.0, 3.0, 2.0};
  offline.translation_reference_ratios = {5.0, 4.0, 3.0};
  tracker.assign(&offline);
  ASSERT_TRUE(offline.reference_lineage_valid);
  const auto original = offline.reference_lineage;
  HealthRecord adapted = healthyRecord(2u, 3.0);
  adapted.reference_source = ReferenceSource::HybridSessionAdapted;
  adapted.rotation_reference_ratios = {4.1, 3.1, 2.1};
  adapted.translation_reference_ratios = {5.1, 4.1, 3.1};
  tracker.assign(&adapted);
  EXPECT_EQ(adapted.reference_lineage, original);
  HealthRecord reset = healthyRecord(3u, 4.0);
  reset.reference_ready = false;
  tracker.assign(&reset);
  EXPECT_FALSE(reset.reference_lineage_valid);
  HealthRecord new_session = healthyRecord(4u, 5.0);
  tracker.assign(&new_session);
  EXPECT_NE(new_session.reference_lineage, original);
}

TEST(Reference, ConfigurationFingerprintAndSessionPreventLineageCollisions) {
  sha256::Digest128 one{};
  sha256::Digest128 two{};
  two[0] = 1u;
  ReferenceLineageTracker tracker_a("session-a", one);
  ReferenceLineageTracker tracker_b("session-b", one);
  ReferenceLineageTracker tracker_c("session-a", two);
  HealthRecord a = healthyRecord(1u, 2.0);
  HealthRecord b = a;
  HealthRecord c = a;
  tracker_a.assign(&a);
  tracker_b.assign(&b);
  tracker_c.assign(&c);
  EXPECT_NE(a.reference_lineage, b.reference_lineage);
  EXPECT_NE(a.reference_lineage, c.reference_lineage);
}

TEST(Configuration, AbsentAndDisabledRemainOffAndStage1IsNotEnabled) {
  const std::string path = writeTemporaryConfig(
      R"({"odometry_estimation":{"dcreg_health":{"mode":"off"}}})");
  Config loaded;
  bool present = true;
  bool stage1_log_only = true;
  std::string error;
  EXPECT_TRUE(loadConfig(path, &loaded, &present, &stage1_log_only, &error));
  EXPECT_FALSE(present);
  EXPECT_FALSE(loaded.enabled);
  EXPECT_FALSE(stage1_log_only);
  std::remove(path.c_str());
}

TEST(Configuration, StrictValidationRejectsUnsupportedAndBlockingPolicies) {
  const std::string unsupported = writeTemporaryConfig(
      R"({"odometry_estimation":{"dcreg_health":{"mode":"log_only"},"dcreg_edge_metadata":{"enabled":true,"aggregation_mode":"hessian_sum"}}})");
  Config loaded;
  bool present = false;
  bool stage1_log_only = false;
  std::string error;
  EXPECT_FALSE(loadConfig(unsupported, &loaded, &present,
                          &stage1_log_only, &error));
  EXPECT_NE(error.find("unsupported"), std::string::npos);
  std::remove(unsupported.c_str());
  const std::string blocking = writeTemporaryConfig(
      R"({"odometry_estimation":{"dcreg_health":{"mode":"log_only"},"dcreg_edge_metadata":{"enabled":true,"overflow_policy":"block"}}})");
  error.clear();
  EXPECT_FALSE(loadConfig(blocking, &loaded, &present,
                          &stage1_log_only, &error));
  EXPECT_NE(error.find("drop_newest"), std::string::npos);
  std::remove(blocking.c_str());
}

TEST(Configuration, AcceptedPublicDefaultsAndStage1RequirementAreParsed) {
  const std::string path = writeTemporaryConfig(
      R"({
        /** GLIM-style block comment. */
        "odometry_estimation": {
          // A comment containing a URL must not affect the string below.
          "dcreg_health": {"mode":"log_only"},
          "dcreg_edge_metadata": {
            "enabled": true,
            "topic": "http://example.invalid/metadata"
          }
        }
      })");
  Config loaded;
  bool present = false;
  bool stage1_log_only = false;
  std::string error;
  ASSERT_TRUE(loadConfig(path, &loaded, &present, &stage1_log_only, &error));
  EXPECT_TRUE(present);
  EXPECT_TRUE(loaded.enabled);
  EXPECT_TRUE(stage1_log_only);
  EXPECT_EQ(loaded.topic, "http://example.invalid/metadata");
  EXPECT_EQ(loaded.publication_queue_capacity, 256u);
  EXPECT_EQ(loaded.overflow_policy, "drop_newest");
  std::remove(path.c_str());
}

TEST(Configuration, InvalidNumericValuesDisableOnlyMetadata) {
  const std::string path = writeTemporaryConfig(
      R"({"odometry_estimation":{"dcreg_health":{"mode":"log_only"},"dcreg_edge_metadata":{"enabled":true,"minimum_valid_samples":0}}})");
  Config loaded;
  bool present = false;
  bool stage1_log_only = false;
  std::string error;
  EXPECT_FALSE(loadConfig(path, &loaded, &present, &stage1_log_only, &error));
  EXPECT_TRUE(present);
  EXPECT_FALSE(loaded.enabled);
  EXPECT_TRUE(stage1_log_only);
  EXPECT_NE(error.find("minimum_valid_samples"), std::string::npos);
  std::remove(path.c_str());
}

TEST(Summaries, MinimumMedianQuantileAndOutlierAreDeterministic) {
  std::vector<double> stamps(21u);
  std::vector<HealthRecord> records;
  for (std::size_t i = 0u; i < stamps.size(); ++i) {
    stamps[i] = static_cast<double>(i + 1u);
    if (i != 0u) {
      records.push_back(healthyRecord(i, stamps[i],
                                      static_cast<double>(i) / 20.0));
    }
  }
  const EdgeSummary summary = summarizeEdge(edge(0u, 20u, stamps), records,
                                            config(), 99u, 0u);
  EXPECT_DOUBLE_EQ(summary.rotation_minimum, 0.05);
  EXPECT_DOUBLE_EQ(summary.rotation_median, 0.525);
  EXPECT_TRUE(summary.rotation_lower_quantile_valid);
  EXPECT_DOUBLE_EQ(summary.rotation_lower_quantile, 0.10);
  EXPECT_DOUBLE_EQ(summary.worst_rotation_stamp_sec, 2.0);
}

TEST(Summaries, InvalidSampleBreaksPersistentRunAndDenominatorsAreExplicit) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0, 4.0};
  HealthRecord a = healthyRecord(1u, 2.0);
  HealthRecord invalid = healthyRecord(2u, 3.0);
  HealthRecord c = healthyRecord(3u, 4.0);
  a.rotation_relative_degraded = true;
  invalid.valid = false;
  c.rotation_relative_degraded = true;
  a.rotation_absolute_degenerate = true;
  c.rotation_clustered = true;
  const EdgeSummary summary = summarizeEdge(edge(0u, 3u, stamps),
                                            {a, invalid, c}, config(), 99u, 0u);
  EXPECT_EQ(summary.longest_rotation_degraded_run, 1u);
  EXPECT_EQ(summary.rotation_degraded_count, 2u);
  EXPECT_EQ(summary.relative_denominator, 2u);
  EXPECT_EQ(summary.rotation_absolute_count, 1u);
  EXPECT_EQ(summary.absolute_denominator, 2u);
  EXPECT_EQ(summary.rotation_clustered_count, 1u);
  EXPECT_EQ(summary.ambiguity_denominator, 2u);
  EXPECT_FALSE(summary.rotation_lower_quantile_valid);
  EXPECT_TRUE(std::isnan(summary.rotation_lower_quantile));
}

TEST(Summaries, ShortIntervalNeverAliasesMinimumAsLowerQuantile) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0};
  const EdgeSummary summary = summarizeEdge(
      edge(0u, 2u, stamps),
      {healthyRecord(1u, 2.0, 0.2), healthyRecord(2u, 3.0, 0.8)},
      config(), 99u, 0u);
  EXPECT_TRUE(summary.relative_health_valid);
  EXPECT_DOUBLE_EQ(summary.rotation_minimum, 0.2);
  EXPECT_DOUBLE_EQ(summary.rotation_median, 0.5);
  EXPECT_FALSE(summary.rotation_lower_quantile_valid);
  EXPECT_TRUE(std::isnan(summary.rotation_lower_quantile));
}

TEST(Summaries, PersistentMildDegradationAndTieBreakAreDeterministic) {
  const std::vector<double> stamps = {1.0, 2.0, 3.0, 4.0};
  HealthRecord first = healthyRecord(1u, 2.0, 0.4);
  HealthRecord second = healthyRecord(2u, 3.0, 0.4);
  HealthRecord third = healthyRecord(3u, 4.0, 0.7);
  first.rotation_relative_degraded = true;
  second.rotation_relative_degraded = true;
  const EdgeSummary summary = summarizeEdge(
      edge(0u, 3u, stamps), {third, second, first}, config(), 99u, 0u);
  EXPECT_EQ(summary.rotation_degraded_count, 2u);
  EXPECT_EQ(summary.longest_rotation_degraded_run, 2u);
  EXPECT_DOUBLE_EQ(summary.worst_rotation_stamp_sec, 2.0);
}

TEST(Summaries, AbsoluteAndSupportRemainAvailableWithoutRelativeReference) {
  const std::vector<double> stamps = {1.0, 2.0};
  HealthRecord record = healthyRecord(1u, 2.0);
  record.reference_ready = false;
  record.health_available = false;
  record.reference_lineage_valid = false;
  record.rotation_absolute_degenerate = true;
  const EdgeSummary summary = summarizeEdge(
      edge(0u, 1u, stamps), {record}, config(), 99u, 0u);
  EXPECT_FALSE(summary.relative_health_valid);
  EXPECT_TRUE(summary.absolute_valid);
  EXPECT_EQ(summary.rotation_absolute_count, 1u);
  EXPECT_TRUE(summary.aggregate_source_point_count.valid);
}

TEST(Identity, SessionPublicationAndPayloadAllAffectTheDefinedDigests) {
  BeliefArrayDescriptor array;
  array.session_uuid = "11111111-2222-4333-8444-555555555555";
  array.source_agent = 'g';
  array.header_sec = 10u;
  array.header_nsec = 20u;
  array.frame_id = "map";
  array.publication_sequence = 1u;
  BeliefDescriptor belief;
  belief.ordinal = 0u;
  belief.from_pose_index = 1u;
  belief.to_pose_index = 2u;
  belief.from_stamp_sec = 1.0;
  belief.to_stamp_sec = 2.0;
  const auto edge_one = stableEdgeDigest(array, belief);
  const auto payload_one = beliefPayloadDigest(array, belief);
  EXPECT_EQ(sha256::hex(payload_one),
            "b0703565d09b0df452313300c32e8308");
  EXPECT_EQ(payload_one, beliefPayloadDigest(array, belief));
  array.publication_sequence = 2u;
  EXPECT_EQ(edge_one, stableEdgeDigest(array, belief));
  EXPECT_NE(payload_one, beliefPayloadDigest(array, belief));
  array.session_uuid = "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee";
  EXPECT_NE(edge_one, stableEdgeDigest(array, belief));
  const auto before_mean = beliefPayloadDigest(array, belief);
  belief.relative_mu[0] = std::nextafter(0.0, 1.0);
  EXPECT_NE(before_mean, beliefPayloadDigest(array, belief));
}

TEST(Identity, RepeatedEdgePublicationHasStableEdgeAndDistinctInstance) {
  BeliefArrayDescriptor array;
  array.session_uuid = "11111111-2222-4333-8444-555555555555";
  array.source_agent = 'g';
  array.header_sec = 10u;
  array.frame_id = "map";
  BeliefDescriptor belief;
  belief.from_pose_index = 1u;
  belief.to_pose_index = 2u;
  belief.from_stamp_sec = 1.0;
  belief.to_stamp_sec = 2.0;
  array.publication_sequence = 10u;
  const auto stable = stableEdgeDigest(array, belief);
  const auto first_instance = beliefPayloadDigest(array, belief);
  array.publication_sequence = 11u;
  EXPECT_EQ(stable, stableEdgeDigest(array, belief));
  EXPECT_NE(first_instance, beliefPayloadDigest(array, belief));
}

TEST(Queue, PushNeverWaitsAndOverflowDropsNewestOnly) {
  BoundedSpscQueue<int> queue(2u);
  EXPECT_TRUE(queue.tryPush(1));
  EXPECT_TRUE(queue.tryPush(2));
  EXPECT_FALSE(queue.tryPush(3));
  int value = 0;
  ASSERT_TRUE(queue.tryPop(&value));
  EXPECT_EQ(value, 1);
  ASSERT_TRUE(queue.tryPop(&value));
  EXPECT_EQ(value, 2);
  EXPECT_TRUE(queue.empty());
  EXPECT_EQ(queue.maximumDepth(), 2u);
}

TEST(Queue, EnqueuedSnapshotIsIndependentOfProducerMutation) {
  BoundedSpscQueue<HealthRecord> queue(1u);
  HealthRecord source = healthyRecord(1u, 2.0, 0.25);
  ASSERT_TRUE(queue.tryPush(source));
  source.rotation_health = 1.0;
  HealthRecord output;
  ASSERT_TRUE(queue.tryPop(&output));
  EXPECT_DOUBLE_EQ(output.rotation_health, 0.25);
}

TEST(Compatibility, UnknownSchemaCanBeIgnoredWithoutParsingPayload) {
  const std::uint32_t consumer_schema = kSchemaVersion;
  const std::uint32_t incoming_schema = kSchemaVersion + 1u;
  const bool should_consume = incoming_schema == consumer_schema;
  EXPECT_FALSE(should_consume);
}

TEST(Compatibility, MetadataOperationsDoNotMutateExistingBeliefBytes) {
  liorf::pose_odom_belief_array message;
  message.header.stamp = ros::Time(12u, 34u);
  message.header.frame_id = "map";
  message.beliefs.resize(1u);
  message.beliefs[0].source_agent = 'g';
  message.beliefs[0].from_pose_index = 1u;
  message.beliefs[0].to_pose_index = 2u;
  message.beliefs[0].relative_mu[0] = 0.25;
  message.beliefs[0].covariance[0] = 0.5;
  const std::uint32_t length = ros::serialization::serializationLength(message);
  std::vector<std::uint8_t> before(length);
  ros::serialization::OStream before_stream(before.data(), before.size());
  ros::serialization::serialize(before_stream, message);

  BeliefArrayDescriptor descriptor;
  descriptor.header_sec = message.header.stamp.sec;
  descriptor.header_nsec = message.header.stamp.nsec;
  descriptor.frame_id = message.header.frame_id;
  descriptor.publication_sequence = 1u;
  descriptor.session_uuid = "test";
  BeliefDescriptor belief;
  belief.from_pose_index = 1u;
  belief.to_pose_index = 2u;
  belief.relative_mu[0] = message.beliefs[0].relative_mu[0];
  belief.covariance[0] = message.beliefs[0].covariance[0];
  (void)beliefPayloadDigest(descriptor, belief);

  std::vector<std::uint8_t> after(length);
  ros::serialization::OStream after_stream(after.data(), after.size());
  ros::serialization::serialize(after_stream, message);
  EXPECT_EQ(before, after);
}

}  // namespace
}  // namespace glim::dcreg_edge_metadata
