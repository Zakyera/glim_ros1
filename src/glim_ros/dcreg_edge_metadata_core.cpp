#include <glim_ros/dcreg_edge_metadata.hpp>

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace glim::dcreg_edge_metadata {
namespace {

double nanValue() { return std::numeric_limits<double>::quiet_NaN(); }

bool finite(double value) { return std::isfinite(value); }

template <typename T>
void appendBigEndian(std::vector<std::uint8_t>* bytes, T value) {
  static_assert(std::is_unsigned<T>::value, "unsigned integer required");
  for (int shift = static_cast<int>(sizeof(T) * 8u) - 8;
       shift >= 0;
       shift -= 8) {
    bytes->push_back(static_cast<std::uint8_t>(value >> shift));
  }
}

void appendDouble(std::vector<std::uint8_t>* bytes, double value) {
  static_assert(sizeof(double) == sizeof(std::uint64_t),
                "canonical encoding requires binary64");
  std::uint64_t bits = 0u;
  std::memcpy(&bits, &value, sizeof(bits));
  appendBigEndian(bytes, bits);
}

void appendString(std::vector<std::uint8_t>* bytes, const std::string& value) {
  appendBigEndian(bytes, static_cast<std::uint32_t>(value.size()));
  bytes->insert(bytes->end(), value.begin(), value.end());
}

template <std::size_t N>
void appendArray(std::vector<std::uint8_t>* bytes,
                 const std::array<double, N>& values) {
  for (const double value : values) {
    appendDouble(bytes, value);
  }
}

template <typename Derived>
bool anyNonzero(const Eigen::ArrayBase<Derived>& values) {
  return (values != 0).any();
}

ReferenceSource parseReferenceSource(const std::string& source,
                                     bool adapted) {
  if (source == "session") {
    return ReferenceSource::Session;
  }
  if (source == "offline") {
    return ReferenceSource::Offline;
  }
  if (source == "hybrid_offline") {
    return adapted ? ReferenceSource::HybridSessionAdapted
                   : ReferenceSource::HybridOffline;
  }
  return ReferenceSource::None;
}

std::size_t sourceCountIndex(ReferenceSource source) {
  switch (source) {
    case ReferenceSource::Session:
      return 1u;
    case ReferenceSource::Offline:
      return 2u;
    case ReferenceSource::HybridOffline:
    case ReferenceSource::HybridSessionAdapted:
      return 3u;
    case ReferenceSource::MixedCompatible:
    case ReferenceSource::None:
      return 0u;
  }
  return 0u;
}

double fraction(std::uint32_t numerator, std::uint32_t denominator) {
  return denominator == 0u
             ? nanValue()
             : static_cast<double>(numerator) /
                   static_cast<double>(denominator);
}

double medianSorted(const std::vector<double>& sorted) {
  if (sorted.empty()) {
    return nanValue();
  }
  const std::size_t middle = sorted.size() / 2u;
  return sorted.size() % 2u == 0u
             ? 0.5 * (sorted[middle - 1u] + sorted[middle])
             : sorted[middle];
}

double nearestRankLowerQuantile(std::vector<double> values, double q) {
  std::sort(values.begin(), values.end());
  const std::size_t rank = std::max<std::size_t>(
      1u, static_cast<std::size_t>(std::ceil(q * values.size())));
  return values.at(rank - 1u);
}

std::vector<std::uint8_t> canonicalHealthRecord(const HealthRecord& record) {
  std::vector<std::uint8_t> bytes;
  const std::string prefix = "GLIM_DCREG_SCAN_RECORD_V1";
  bytes.insert(bytes.end(), prefix.begin(), prefix.end());
  appendBigEndian(&bytes, static_cast<std::uint64_t>(record.pose_index));
  appendDouble(&bytes, record.stamp_sec);
  const std::array<bool, 14> flags = {
      record.valid,
      record.factorization_ok,
      record.reference_ready,
      record.health_available,
      record.registration_converged,
      record.linear_solve_success,
      record.rotation_relative_degraded,
      record.translation_relative_degraded,
      record.rotation_absolute_degenerate,
      record.translation_absolute_degenerate,
      record.rotation_clustered,
      record.translation_clustered,
      record.rotation_low_alignment,
      record.translation_low_alignment};
  for (const bool flag : flags) {
    bytes.push_back(flag ? 1u : 0u);
  }
  appendDouble(&bytes, record.rotation_health);
  appendDouble(&bytes, record.translation_health);
  appendDouble(&bytes, record.worst_rotation_condition_ratio);
  appendDouble(&bytes, record.worst_translation_condition_ratio);
  appendDouble(&bytes, record.aggregate_source_point_count);
  appendDouble(&bytes, record.aggregate_inlier_count);
  appendDouble(&bytes, record.aggregate_inlier_fraction);
  appendDouble(&bytes, record.aggregate_initial_cost);
  appendDouble(&bytes, record.aggregate_final_cost);
  appendDouble(&bytes, record.aggregate_hessian_trace);
  appendDouble(&bytes, record.aggregate_hessian_scale);
  appendDouble(&bytes, record.aggregate_hessian_rank);
  appendDouble(&bytes, record.aggregate_hessian_condition);
  appendBigEndian(&bytes, static_cast<std::uint32_t>(record.resolutions.size()));
  for (const ResolutionRecord& resolution : record.resolutions) {
    appendBigEndian(&bytes, static_cast<std::uint32_t>(resolution.factor_index));
    appendDouble(&bytes, resolution.resolution);
    bytes.push_back(resolution.valid ? 1u : 0u);
    appendDouble(&bytes, resolution.source_point_count);
    appendDouble(&bytes, resolution.inlier_count);
    appendDouble(&bytes, resolution.inlier_fraction);
    appendDouble(&bytes, resolution.initial_cost);
    appendDouble(&bytes, resolution.final_cost);
    appendDouble(&bytes, resolution.hessian_trace);
    appendDouble(&bytes, resolution.hessian_scale);
    appendDouble(&bytes, resolution.hessian_rank);
    appendDouble(&bytes, resolution.hessian_condition);
  }
  return bytes;
}

struct ResolutionAccumulator {
  ResolutionSummary summary;
  std::vector<double> source_points;
  std::vector<double> inliers;
  std::vector<double> inlier_fractions;
  std::vector<double> initial_costs;
  std::vector<double> final_costs;
  std::vector<double> cost_reductions;
  std::vector<double> traces;
  std::vector<double> scales;
  std::vector<double> ranks;
  std::vector<double> conditions;
};

// GLIM configuration files intentionally allow C/C++ comments. Keep strings
// byte-for-byte intact while removing comments before the strict Stage 2A
// property-tree parse. The original bytes are still used for the fingerprint.
std::string stripJsonComments(const std::string& input) {
  std::string output;
  output.reserve(input.size());
  bool in_string = false;
  bool escaped = false;
  bool line_comment = false;
  bool block_comment = false;
  for (std::size_t index = 0u; index < input.size(); ++index) {
    const char current = input[index];
    const char next = index + 1u < input.size() ? input[index + 1u] : '\0';
    if (line_comment) {
      if (current == '\n') {
        line_comment = false;
        output.push_back(current);
      }
      continue;
    }
    if (block_comment) {
      if (current == '*' && next == '/') {
        block_comment = false;
        ++index;
      } else if (current == '\n') {
        output.push_back(current);
      }
      continue;
    }
    if (!in_string && current == '/' && next == '/') {
      line_comment = true;
      ++index;
      continue;
    }
    if (!in_string && current == '/' && next == '*') {
      block_comment = true;
      ++index;
      continue;
    }
    output.push_back(current);
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (current == '\\') {
        escaped = true;
      } else if (current == '"') {
        in_string = false;
      }
    } else if (current == '"') {
      in_string = true;
    }
  }
  if (block_comment) {
    throw std::runtime_error("unterminated block comment");
  }
  return output;
}

}  // namespace

NumericSummary summarizeFinite(std::vector<double> values) {
  values.erase(std::remove_if(values.begin(), values.end(),
                              [](double value) { return !finite(value); }),
               values.end());
  NumericSummary result;
  if (values.empty()) {
    result.minimum = result.median = result.maximum = result.mean = nanValue();
    return result;
  }
  std::sort(values.begin(), values.end());
  result.valid = true;
  result.denominator = static_cast<std::uint32_t>(values.size());
  result.minimum = values.front();
  result.median = medianSorted(values);
  result.maximum = values.back();
  result.mean = std::accumulate(values.begin(), values.end(), 0.0) /
                static_cast<double>(values.size());
  return result;
}

HealthRecord makeHealthRecord(const ScanDcregDiagnostics& diagnostics,
                              const Config& config,
                              std::uint64_t generation_sequence) {
  HealthRecord record;
  record.generation_sequence = generation_sequence;
  record.schema_version = ScanDcregDiagnostics::kSchemaVersion;
  record.pose_index = diagnostics.frame_index;
  record.stamp_sec = diagnostics.stamp_sec;
  record.valid = diagnostics.valid;
  record.factorization_ok = diagnostics.factorization_ok;
  record.reference_ready = diagnostics.reference_ready;
  record.health_available =
      diagnostics.health_available &&
      diagnostics.rotation_health_smoothed.allFinite() &&
      diagnostics.translation_health_smoothed.allFinite();
  record.registration_converged = diagnostics.registration_converged;
  record.linear_solve_success = diagnostics.linear_solve_success;
  record.baseline_update_accepted = diagnostics.baseline_update_accepted;
  record.reference_source = parseReferenceSource(
      diagnostics.reference_source, diagnostics.baseline_update_accepted);
  for (int index = 0; index < 3; ++index) {
    record.rotation_reference_ratios[index] =
        diagnostics.rotation_reference_ratios[index];
    record.translation_reference_ratios[index] =
        diagnostics.translation_reference_ratios[index];
  }
  record.rotation_health = record.health_available
                               ? diagnostics.rotation_health_smoothed.minCoeff()
                               : nanValue();
  record.translation_health =
      record.health_available
          ? diagnostics.translation_health_smoothed.minCoeff()
          : nanValue();
  record.rotation_relative_degraded =
      anyNonzero(diagnostics.relative_rotation_degraded_mask);
  record.translation_relative_degraded =
      anyNonzero(diagnostics.relative_translation_degraded_mask);
  record.rotation_absolute_degenerate = anyNonzero(
      diagnostics.aggregate_schur.absolute_rotation_degenerate_mask);
  record.translation_absolute_degenerate = anyNonzero(
      diagnostics.aggregate_schur.absolute_translation_degenerate_mask);
  record.rotation_clustered = anyNonzero(
      diagnostics.aggregate_schur.rotation_spectral_cluster_flags);
  record.translation_clustered = anyNonzero(
      diagnostics.aggregate_schur.translation_spectral_cluster_flags);
  record.rotation_low_alignment =
      diagnostics.aggregate_schur.rotation_alignment_confidence.minCoeff() <
      config.minimum_axis_alignment_confidence;
  record.translation_low_alignment =
      diagnostics.aggregate_schur.translation_alignment_confidence.minCoeff() <
      config.minimum_axis_alignment_confidence;
  record.worst_rotation_condition_ratio =
      diagnostics.aggregate_schur.rotation_condition_ratios.maxCoeff();
  record.worst_translation_condition_ratio =
      diagnostics.aggregate_schur.translation_condition_ratios.maxCoeff();
  record.aggregate_source_point_count = diagnostics.source_point_count;
  record.aggregate_inlier_count = diagnostics.minimum_factor_inlier_count;
  record.aggregate_inlier_fraction =
      diagnostics.minimum_factor_inlier_fraction;
  record.aggregate_initial_cost = diagnostics.initial_cost;
  record.aggregate_final_cost = diagnostics.final_cost;
  record.aggregate_cost_reduction = diagnostics.cost_change;
  record.aggregate_hessian_trace = diagnostics.aggregate_hessian.trace;
  record.aggregate_hessian_scale =
      diagnostics.aggregate_hessian.trace_per_source_point;
  record.aggregate_hessian_rank = diagnostics.aggregate_hessian.rank;
  record.aggregate_hessian_condition = diagnostics.aggregate_hessian.condition;
  record.resolutions.reserve(diagnostics.per_factor.size());
  for (const ScanDcregFactorDiagnostics& factor : diagnostics.per_factor) {
    ResolutionRecord item;
    item.factor_index = factor.factor_index;
    item.resolution = factor.resolution;
    item.valid = factor.hessian.valid;
    item.source_point_count = factor.source_point_count;
    item.inlier_count = factor.inlier_count;
    item.inlier_fraction = factor.inlier_fraction;
    item.initial_cost = factor.initial_cost;
    item.final_cost = factor.final_cost;
    item.cost_reduction = factor.cost_change;
    item.hessian_trace = factor.hessian.trace;
    item.hessian_scale = factor.hessian.trace_per_inlier;
    item.hessian_rank = factor.hessian.rank;
    item.hessian_condition = factor.hessian.condition;
    record.resolutions.push_back(item);
  }
  record.payload_digest = sha256::prefix128(
      sha256::hash(canonicalHealthRecord(record)));
  return record;
}

std::vector<std::uint8_t> canonicalBeliefPayload(
    const BeliefArrayDescriptor& array,
    const BeliefDescriptor& belief) {
  std::vector<std::uint8_t> bytes;
  const std::string prefix = "GLIM_CBS_BELIEF_PAYLOAD_V1";
  bytes.insert(bytes.end(), prefix.begin(), prefix.end());
  appendBigEndian(&bytes, kSchemaVersion);
  appendBigEndian(&bytes, array.header_sec);
  appendBigEndian(&bytes, array.header_nsec);
  appendString(&bytes, array.frame_id);
  appendBigEndian(&bytes, static_cast<std::uint32_t>(array.source_agent));
  appendBigEndian(&bytes, belief.from_pose_index);
  appendBigEndian(&bytes, belief.to_pose_index);
  appendDouble(&bytes, belief.from_stamp_sec);
  appendDouble(&bytes, belief.to_stamp_sec);
  appendArray(&bytes, belief.relative_mu);
  appendArray(&bytes, belief.covariance);
  appendDouble(&bytes, belief.relax_factor);
  appendBigEndian(&bytes, belief.ordinal);
  appendBigEndian(&bytes, array.publication_sequence);
  return bytes;
}

sha256::Digest128 stableEdgeDigest(const BeliefArrayDescriptor& array,
                                   const BeliefDescriptor& belief) {
  std::vector<std::uint8_t> bytes;
  const std::string prefix = "GLIM_CBS_EDGE_KEY_V1";
  bytes.insert(bytes.end(), prefix.begin(), prefix.end());
  appendString(&bytes, array.session_uuid);
  appendBigEndian(&bytes, static_cast<std::uint32_t>(array.source_agent));
  appendBigEndian(&bytes, belief.from_pose_index);
  appendBigEndian(&bytes, belief.to_pose_index);
  appendDouble(&bytes, belief.from_stamp_sec);
  appendDouble(&bytes, belief.to_stamp_sec);
  return sha256::prefix128(sha256::hash(bytes));
}

sha256::Digest128 beliefPayloadDigest(const BeliefArrayDescriptor& array,
                                      const BeliefDescriptor& belief) {
  return sha256::prefix128(sha256::hash(canonicalBeliefPayload(array, belief)));
}

void populateExpectedPoseKeys(BeliefDescriptor* belief,
                              const std::vector<double>& pose_timestamps_sec,
                              std::size_t maximum_samples_per_edge) {
  belief->expected_pose_keys.clear();
  belief->expected_sample_count = 0u;
  belief->expected_list_complete = true;
  belief->contiguous_pose_keys =
      belief->to_pose_index >= belief->from_pose_index;
  if (belief->to_pose_index <= belief->from_pose_index) {
    return;
  }
  for (std::uint64_t key =
           static_cast<std::uint64_t>(belief->from_pose_index) + 1u;
       key <= belief->to_pose_index;
       ++key) {
    const bool exists = key < pose_timestamps_sec.size() &&
                        finite(pose_timestamps_sec[key]) &&
                        pose_timestamps_sec[key] > 0.0;
    if (!exists) {
      belief->contiguous_pose_keys = false;
      continue;
    }
    ++belief->expected_sample_count;
    if (belief->expected_pose_keys.size() < maximum_samples_per_edge) {
      belief->expected_pose_keys.push_back(
          {static_cast<std::size_t>(key), pose_timestamps_sec[key]});
    } else {
      belief->expected_list_complete = false;
    }
  }
}

EdgeSummary summarizeEdge(const BeliefDescriptor& belief,
                          const std::vector<HealthRecord>& all_records,
                          const Config& config,
                          std::uint64_t cutoff,
                          std::uint64_t dropped_health_at_cutoff) {
  EdgeSummary result;
  result.contiguous_pose_keys = belief.contiguous_pose_keys;
  result.expected_sample_count = belief.expected_sample_count;
  result.pose_index_span = belief.to_pose_index >= belief.from_pose_index
                               ? belief.to_pose_index - belief.from_pose_index
                               : 0u;
  if (belief.expected_sample_count == 0u) {
    result.reason_mask |= kNoExpectedSamples;
  }
  if (!belief.expected_list_complete ||
      belief.expected_sample_count > config.maximum_samples_per_edge) {
    result.reason_mask |= kSampleLimitExceeded;
    result.overflowed_sample_count =
        belief.expected_sample_count > belief.expected_pose_keys.size()
            ? belief.expected_sample_count - belief.expected_pose_keys.size()
            : 0u;
  }
  if (dropped_health_at_cutoff != 0u) {
    result.reason_mask |= kHealthQueueOverflow;
  }

  std::vector<const HealthRecord*> selected;
  selected.reserve(belief.expected_pose_keys.size());
  std::vector<const HealthRecord*> ordered_selected;
  ordered_selected.reserve(belief.expected_pose_keys.size());
  std::map<std::pair<int, std::uint64_t>, ResolutionAccumulator>
      resolution_accumulators;
  std::vector<double> aggregate_source_points;
  std::vector<double> aggregate_inliers;
  std::vector<double> aggregate_inlier_fractions;
  std::vector<double> aggregate_initial_costs;
  std::vector<double> aggregate_final_costs;
  std::vector<double> aggregate_cost_reductions;
  std::vector<double> aggregate_traces;
  std::vector<double> aggregate_scales;
  std::vector<double> aggregate_ranks;
  std::vector<double> aggregate_conditions;

  double previous_stamp = -std::numeric_limits<double>::infinity();
  for (const ExpectedPoseKey& expected : belief.expected_pose_keys) {
    ordered_selected.push_back(nullptr);
    std::vector<const HealthRecord*> candidates;
    for (const HealthRecord& record : all_records) {
      if (record.pose_index != expected.pose_index) {
        continue;
      }
      if (record.generation_sequence > cutoff) {
        ++result.late_sample_count;
        continue;
      }
      candidates.push_back(&record);
    }
    if (candidates.empty()) {
      continue;
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const HealthRecord* lhs, const HealthRecord* rhs) {
                return lhs->generation_sequence < rhs->generation_sequence;
              });
    ++result.observed_sample_count;
    const HealthRecord* chosen = candidates.front();
    bool conflict = false;
    for (std::size_t i = 1u; i < candidates.size(); ++i) {
      const bool same_stamp =
          std::memcmp(&chosen->stamp_sec, &candidates[i]->stamp_sec,
                      sizeof(double)) == 0;
      if (same_stamp && chosen->payload_digest == candidates[i]->payload_digest) {
        ++result.duplicate_sample_count;
      } else {
        ++result.conflicting_duplicate_count;
        conflict = true;
      }
    }
    if (conflict) {
      result.reason_mask |= kConflictingDuplicate;
      continue;
    }
    if (!finite(chosen->stamp_sec) ||
        std::abs(chosen->stamp_sec - expected.stamp_sec) >
            config.pose_timestamp_tolerance_sec) {
      result.reason_mask |= kTimestampMismatch;
      continue;
    }
    if (!(chosen->stamp_sec > previous_stamp)) {
      result.reason_mask |= kNonMonotonicTimestamps;
    }
    previous_stamp = chosen->stamp_sec;
    selected.push_back(chosen);
    ordered_selected.back() = chosen;

    ++result.matching_denominator;
    result.registration_converged_count += chosen->registration_converged;
    result.linear_solve_success_count += chosen->linear_solve_success;
    aggregate_source_points.push_back(chosen->aggregate_source_point_count);
    aggregate_inliers.push_back(chosen->aggregate_inlier_count);
    aggregate_inlier_fractions.push_back(chosen->aggregate_inlier_fraction);
    aggregate_initial_costs.push_back(chosen->aggregate_initial_cost);
    aggregate_final_costs.push_back(chosen->aggregate_final_cost);
    aggregate_cost_reductions.push_back(chosen->aggregate_cost_reduction);
    if (chosen->valid && chosen->factorization_ok) {
      aggregate_traces.push_back(chosen->aggregate_hessian_trace);
      aggregate_scales.push_back(chosen->aggregate_hessian_scale);
      aggregate_ranks.push_back(chosen->aggregate_hessian_rank);
      aggregate_conditions.push_back(chosen->aggregate_hessian_condition);
    }
    for (const ResolutionRecord& resolution : chosen->resolutions) {
      std::uint64_t resolution_bits = 0u;
      std::memcpy(&resolution_bits, &resolution.resolution,
                  sizeof(resolution_bits));
      auto& accumulator = resolution_accumulators[
          {resolution.factor_index, resolution_bits}];
      accumulator.summary.factor_index = resolution.factor_index;
      accumulator.summary.resolution = resolution.resolution;
      ++accumulator.summary.sample_count;
      accumulator.source_points.push_back(resolution.source_point_count);
      accumulator.inliers.push_back(resolution.inlier_count);
      accumulator.inlier_fractions.push_back(resolution.inlier_fraction);
      accumulator.initial_costs.push_back(resolution.initial_cost);
      accumulator.final_costs.push_back(resolution.final_cost);
      accumulator.cost_reductions.push_back(resolution.cost_reduction);
      if (resolution.valid) {
        ++accumulator.summary.valid_sample_count;
        accumulator.traces.push_back(resolution.hessian_trace);
        accumulator.scales.push_back(resolution.hessian_scale);
        accumulator.ranks.push_back(resolution.hessian_rank);
        accumulator.conditions.push_back(resolution.hessian_condition);
      }
    }

    const bool hessian_eligible = chosen->valid && chosen->factorization_ok;
    if (hessian_eligible) {
      ++result.valid_hessian_sample_count;
      ++result.absolute_denominator;
      ++result.ambiguity_denominator;
      result.rotation_absolute_count += chosen->rotation_absolute_degenerate;
      result.translation_absolute_count += chosen->translation_absolute_degenerate;
      result.rotation_clustered_count += chosen->rotation_clustered;
      result.translation_clustered_count += chosen->translation_clustered;
      result.rotation_low_alignment_count += chosen->rotation_low_alignment;
      result.translation_low_alignment_count += chosen->translation_low_alignment;
      result.worst_rotation_condition_ratio =
          std::max(result.worst_rotation_condition_ratio,
                   chosen->worst_rotation_condition_ratio);
      result.worst_translation_condition_ratio =
          std::max(result.worst_translation_condition_ratio,
                   chosen->worst_translation_condition_ratio);
    }
    if (chosen->reference_ready) {
      result.reference_ready = true;
    }
    ++result.reference_source_counts[sourceCountIndex(chosen->reference_source)];
    const bool relative_eligible =
        hessian_eligible && chosen->health_available &&
        chosen->reference_ready && chosen->reference_lineage_valid &&
        finite(chosen->rotation_health) && finite(chosen->translation_health);
    (void)relative_eligible;
  }

  if (result.observed_sample_count == 0u) {
    result.reason_mask |= kNoObservedSamples;
  }
  if (result.observed_sample_count != 0u &&
      result.valid_hessian_sample_count == 0u) {
    result.reason_mask |= kOnlyInvalidSamples;
  }
  result.unavailable_sample_count =
      result.expected_sample_count > result.health_available_sample_count
          ? result.expected_sample_count - result.health_available_sample_count
          : 0u;

  const std::uint32_t fatal_association_reasons =
      kNoExpectedSamples | kNoObservedSamples | kTimestampMismatch |
      kNonMonotonicTimestamps | kConflictingDuplicate | kSampleLimitExceeded;
  result.association_valid =
      (result.reason_mask & fatal_association_reasons) == 0u;
  result.association_complete =
      result.association_valid && belief.expected_list_complete &&
      result.observed_sample_count == result.expected_sample_count;

  result.aggregate_source_point_count = summarizeFinite(aggregate_source_points);
  result.aggregate_inlier_count = summarizeFinite(aggregate_inliers);
  result.aggregate_inlier_fraction = summarizeFinite(aggregate_inlier_fractions);
  result.aggregate_initial_cost = summarizeFinite(aggregate_initial_costs);
  result.aggregate_final_cost = summarizeFinite(aggregate_final_costs);
  result.aggregate_cost_reduction = summarizeFinite(aggregate_cost_reductions);
  result.aggregate_hessian_trace = summarizeFinite(aggregate_traces);
  result.aggregate_hessian_scale = summarizeFinite(aggregate_scales);
  result.aggregate_hessian_rank = summarizeFinite(aggregate_ranks);
  result.aggregate_hessian_condition = summarizeFinite(aggregate_conditions);
  for (auto& [key, accumulator] : resolution_accumulators) {
    accumulator.summary.source_point_count =
        summarizeFinite(accumulator.source_points);
    accumulator.summary.inlier_count = summarizeFinite(accumulator.inliers);
    accumulator.summary.inlier_fraction =
        summarizeFinite(accumulator.inlier_fractions);
    accumulator.summary.initial_cost = summarizeFinite(accumulator.initial_costs);
    accumulator.summary.final_cost = summarizeFinite(accumulator.final_costs);
    accumulator.summary.cost_reduction =
        summarizeFinite(accumulator.cost_reductions);
    accumulator.summary.hessian_trace = summarizeFinite(accumulator.traces);
    accumulator.summary.hessian_scale = summarizeFinite(accumulator.scales);
    accumulator.summary.hessian_rank = summarizeFinite(accumulator.ranks);
    accumulator.summary.hessian_condition =
        summarizeFinite(accumulator.conditions);
    result.resolutions.push_back(accumulator.summary);
  }

  result.absolute_valid =
      result.association_valid && config.include_absolute_degeneracy &&
      result.absolute_denominator >= config.minimum_valid_samples;
  result.ambiguity_valid =
      result.association_valid &&
      result.ambiguity_denominator >= config.minimum_valid_samples;

  std::vector<const HealthRecord*> relative_records;
  for (const HealthRecord* record : selected) {
    if (record->valid && record->factorization_ok && record->health_available &&
        record->reference_ready && record->reference_lineage_valid &&
        finite(record->rotation_health) && finite(record->translation_health)) {
      relative_records.push_back(record);
    }
  }
  result.health_available_sample_count =
      static_cast<std::uint32_t>(relative_records.size());
  result.unavailable_sample_count =
      result.expected_sample_count > result.health_available_sample_count
          ? result.expected_sample_count - result.health_available_sample_count
          : 0u;
  if (relative_records.empty()) {
    result.reason_mask |= kMissingReference;
  } else {
    result.reference_lineage = relative_records.front()->reference_lineage;
    result.reference_consistent = std::all_of(
        relative_records.begin(), relative_records.end(),
        [&](const HealthRecord* record) {
          return record->reference_lineage == result.reference_lineage;
        });
    if (!result.reference_consistent) {
      result.reason_mask |= kInconsistentReferenceLineage;
    }
  }

  if (result.reference_consistent && !relative_records.empty()) {
    result.reference_source = relative_records.front()->reference_source;
    for (const HealthRecord* record : relative_records) {
      if (record->reference_source != result.reference_source) {
        result.reference_source = ReferenceSource::MixedCompatible;
        break;
      }
    }
  }

  result.relative_health_valid =
      result.association_valid && config.include_relative_health &&
      result.reference_consistent &&
      relative_records.size() >= config.minimum_valid_samples;
  if (result.relative_health_valid) {
    std::vector<double> rotation;
    std::vector<double> translation;
    rotation.reserve(relative_records.size());
    translation.reserve(relative_records.size());
    double rotation_min = std::numeric_limits<double>::infinity();
    double translation_min = std::numeric_limits<double>::infinity();
    const HealthRecord* rotation_worst = nullptr;
    const HealthRecord* translation_worst = nullptr;
    std::uint32_t rotation_run = 0u;
    std::uint32_t translation_run = 0u;
    for (const HealthRecord* record : ordered_selected) {
      if (record == nullptr) {
        rotation_run = 0u;
        translation_run = 0u;
        continue;
      }
      const bool eligible = record->valid && record->factorization_ok &&
          record->health_available && record->reference_ready &&
          record->reference_lineage_valid &&
          record->reference_lineage == result.reference_lineage;
      if (!eligible) {
        rotation_run = 0u;
        translation_run = 0u;
        continue;
      }
      rotation.push_back(record->rotation_health);
      translation.push_back(record->translation_health);
      if (record->rotation_health < rotation_min) {
        rotation_min = record->rotation_health;
        rotation_worst = record;
      }
      if (record->translation_health < translation_min) {
        translation_min = record->translation_health;
        translation_worst = record;
      }
      result.rotation_degraded_count += record->rotation_relative_degraded;
      result.translation_degraded_count += record->translation_relative_degraded;
      rotation_run = record->rotation_relative_degraded ? rotation_run + 1u : 0u;
      translation_run = record->translation_relative_degraded
                            ? translation_run + 1u
                            : 0u;
      result.longest_rotation_degraded_run =
          std::max(result.longest_rotation_degraded_run, rotation_run);
      result.longest_translation_degraded_run =
          std::max(result.longest_translation_degraded_run, translation_run);
    }
    result.relative_denominator = static_cast<std::uint32_t>(rotation.size());
    std::vector<double> rotation_sorted = rotation;
    std::vector<double> translation_sorted = translation;
    std::sort(rotation_sorted.begin(), rotation_sorted.end());
    std::sort(translation_sorted.begin(), translation_sorted.end());
    result.rotation_minimum = rotation_sorted.front();
    result.rotation_median = medianSorted(rotation_sorted);
    result.translation_minimum = translation_sorted.front();
    result.translation_median = medianSorted(translation_sorted);
    result.worst_rotation_stamp_sec = rotation_worst->stamp_sec;
    result.worst_translation_stamp_sec = translation_worst->stamp_sec;
    const std::size_t quantile_rank = static_cast<std::size_t>(
        std::ceil(config.lower_quantile * rotation.size()));
    if (rotation.size() >= config.minimum_samples_for_lower_quantile &&
        quantile_rank > 1u) {
      result.rotation_lower_quantile =
          nearestRankLowerQuantile(rotation, config.lower_quantile);
      result.translation_lower_quantile =
          nearestRankLowerQuantile(translation, config.lower_quantile);
      result.rotation_lower_quantile_valid = true;
      result.translation_lower_quantile_valid = true;
    } else {
      result.rotation_lower_quantile = nanValue();
      result.translation_lower_quantile = nanValue();
    }
  } else {
    result.rotation_minimum = result.rotation_median =
        result.rotation_lower_quantile = nanValue();
    result.translation_minimum = result.translation_median =
        result.translation_lower_quantile = nanValue();
    result.worst_rotation_stamp_sec = nanValue();
    result.worst_translation_stamp_sec = nanValue();
  }
  if (!result.absolute_valid) {
    result.worst_rotation_condition_ratio = nanValue();
    result.worst_translation_condition_ratio = nanValue();
  }
  return result;
}

bool loadConfig(const std::string& odometry_config_path,
                Config* config,
                bool* section_present,
                bool* stage1_log_only,
                std::string* error) {
  *config = Config();
  *section_present = false;
  *stage1_log_only = false;
  try {
    std::ifstream stream(odometry_config_path);
    if (!stream) {
      *error = "failed to open odometry configuration '" +
               odometry_config_path + "'";
      return false;
    }
    std::ostringstream raw_config;
    raw_config << stream.rdbuf();
    std::istringstream input(stripJsonComments(raw_config.str()));
    boost::property_tree::ptree root;
    boost::property_tree::read_json(input, root);
    const auto odometry_optional = root.get_child_optional("odometry_estimation");
    if (!odometry_optional) {
      return true;
    }
    const auto& odometry = *odometry_optional;
    const auto stage1_optional = odometry.get_child_optional("dcreg_health");
    if (stage1_optional) {
      *stage1_log_only =
          stage1_optional->get<std::string>("mode", "off") == "log_only";
      config->minimum_axis_alignment_confidence = stage1_optional->get<double>(
          "detection.minimum_axis_alignment_confidence", 0.70);
    }
    const auto section_optional =
        odometry.get_child_optional("dcreg_edge_metadata");
    if (!section_optional) {
      return true;
    }
    *section_present = true;
    const auto& section = *section_optional;
    const std::set<std::string> supported = {
        "enabled", "topic", "pose_timestamp_tolerance_sec",
        "minimum_valid_samples", "maximum_samples_per_edge",
        "lower_quantile", "minimum_samples_for_lower_quantile",
        "publish_unavailable", "include_absolute_degeneracy",
        "include_relative_health", "include_support_summary",
        "include_matching_summary", "publication_queue_capacity",
        "overflow_policy"};
    for (const auto& item : section) {
      if (supported.count(item.first) == 0u) {
        *error = "unsupported dcreg_edge_metadata field '" + item.first + "'";
        return false;
      }
    }
    config->enabled = section.get<bool>("enabled", false);
    config->topic = section.get<std::string>("topic", config->topic);
    config->pose_timestamp_tolerance_sec = section.get<double>(
        "pose_timestamp_tolerance_sec", config->pose_timestamp_tolerance_sec);
    config->minimum_valid_samples = section.get<std::size_t>(
        "minimum_valid_samples", config->minimum_valid_samples);
    config->maximum_samples_per_edge = section.get<std::size_t>(
        "maximum_samples_per_edge", config->maximum_samples_per_edge);
    config->lower_quantile = section.get<double>(
        "lower_quantile", config->lower_quantile);
    config->minimum_samples_for_lower_quantile = section.get<std::size_t>(
        "minimum_samples_for_lower_quantile",
        config->minimum_samples_for_lower_quantile);
    config->publish_unavailable = section.get<bool>(
        "publish_unavailable", config->publish_unavailable);
    config->include_absolute_degeneracy = section.get<bool>(
        "include_absolute_degeneracy", config->include_absolute_degeneracy);
    config->include_relative_health = section.get<bool>(
        "include_relative_health", config->include_relative_health);
    config->include_support_summary = section.get<bool>(
        "include_support_summary", config->include_support_summary);
    config->include_matching_summary = section.get<bool>(
        "include_matching_summary", config->include_matching_summary);
    config->publication_queue_capacity = section.get<std::size_t>(
        "publication_queue_capacity", config->publication_queue_capacity);
    config->overflow_policy = section.get<std::string>(
        "overflow_policy", config->overflow_policy);

    if (config->minimum_valid_samples < 1u) {
      *error = "minimum_valid_samples must be >= 1";
    } else if (config->maximum_samples_per_edge <
               config->minimum_valid_samples) {
      *error = "maximum_samples_per_edge must be >= minimum_valid_samples";
    } else if (!(config->lower_quantile > 0.0 &&
                 config->lower_quantile <= 0.5)) {
      *error = "lower_quantile must satisfy 0 < q <= 0.5";
    } else if (config->minimum_samples_for_lower_quantile < 1u) {
      *error = "minimum_samples_for_lower_quantile must be >= 1";
    } else if (!finite(config->pose_timestamp_tolerance_sec) ||
               config->pose_timestamp_tolerance_sec < 0.0) {
      *error = "pose_timestamp_tolerance_sec must be finite and >= 0";
    } else if (config->publication_queue_capacity == 0u) {
      *error = "publication_queue_capacity must be > 0";
    } else if (config->maximum_samples_per_edge >
               std::numeric_limits<std::size_t>::max() /
                   config->publication_queue_capacity) {
      *error = "queue capacity times maximum samples per edge overflows size_t";
    } else if (config->overflow_policy != "drop_newest") {
      *error = "only overflow_policy=drop_newest is supported";
    } else if (config->topic.empty()) {
      *error = "topic must not be empty";
    }
    if (!error->empty()) {
      config->enabled = false;
      return false;
    }

    config->configuration_fingerprint =
        sha256::prefix128(sha256::hash(raw_config.str()));
    return true;
  } catch (const std::exception& exception) {
    *error = std::string("failed to parse dcreg_edge_metadata: ") +
             exception.what();
    config->enabled = false;
    return false;
  }
}

ReferenceLineageTracker::ReferenceLineageTracker(
    std::string session_uuid,
    sha256::Digest128 configuration_fingerprint)
    : session_uuid_(std::move(session_uuid)),
      configuration_fingerprint_(configuration_fingerprint) {}

int ReferenceLineageTracker::sourceFamily(ReferenceSource source) {
  switch (source) {
    case ReferenceSource::Session:
      return 1;
    case ReferenceSource::Offline:
      return 2;
    case ReferenceSource::HybridOffline:
    case ReferenceSource::HybridSessionAdapted:
      return 3;
    case ReferenceSource::None:
    case ReferenceSource::MixedCompatible:
      return 0;
  }
  return 0;
}

bool ReferenceLineageTracker::compatibleTransition(int previous, int current) {
  return previous == current ||
         ((previous == 2 || previous == 3) &&
          (current == 2 || current == 3));
}

void ReferenceLineageTracker::assign(HealthRecord* record) {
  if (!record->reference_ready) {
    active_ = false;
    record->reference_lineage_valid = false;
    return;
  }
  const int family = sourceFamily(record->reference_source);
  if (!active_ ||
      (family != active_family_ &&
       !compatibleTransition(active_family_, family))) {
    ++generation_;
    std::vector<std::uint8_t> bytes;
    const std::string prefix = "GLIM_DCREG_REFERENCE_LINEAGE_V1";
    bytes.insert(bytes.end(), prefix.begin(), prefix.end());
    appendString(&bytes, session_uuid_);
    bytes.insert(bytes.end(), configuration_fingerprint_.begin(),
                 configuration_fingerprint_.end());
    appendBigEndian(&bytes, generation_);
    bytes.push_back(static_cast<std::uint8_t>(family));
    for (const double value : record->rotation_reference_ratios) {
      appendDouble(&bytes, value);
    }
    for (const double value : record->translation_reference_ratios) {
      appendDouble(&bytes, value);
    }
    active_digest_ = sha256::prefix128(sha256::hash(bytes));
    active_ = true;
    active_family_ = family;
  }
  record->reference_lineage = active_digest_;
  record->reference_lineage_valid = true;
}

}  // namespace glim::dcreg_edge_metadata
