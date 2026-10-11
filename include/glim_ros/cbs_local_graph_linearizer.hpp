#pragma once

#include <gtsam/linear/GaussianFactorGraph.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam_points/config.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/cuda/nonlinear_factor_set_gpu.hpp>
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#endif

#include <exception>
#include <typeinfo>
#include <unordered_set>
#include <vector>

namespace glim {

// Synchronous, per-call preparation at EXACTLY the supplied LOCAL Values.
// Use on the source backend thread, not concurrently with factor evaluation:
// native GPU factors hold mutable, single-consumption linearization caches.
inline gtsam::GaussianFactorGraph::shared_ptr linearizeCbsLocalGraphBatched(
    const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values) {
#ifndef GTSAM_POINTS_USE_CUDA
  return factors.linearize(values);
#else
  // Duplicate pointers can share a single GPU cache. Retain the original
  // behavior for this unusual graph instead of consuming that cache twice.
  std::unordered_set<const gtsam::NonlinearFactor*> unique;
  for (const auto& factor : factors) {
    if (factor && !unique.insert(factor.get()).second) {
      return factors.linearize(values);
    }
  }

  std::vector<size_t> batched;
  for (size_t i = 0; i < factors.size(); ++i) {
    if (!factors[i]) continue;
    auto* gpu = dynamic_cast<gtsam_points::NonlinearFactorGPU*>(factors[i].get());
    if (!gpu) continue;
    // Other GPU types/subclasses may have different cache semantics. Never
    // silently switch their linearization policy to this VGICP-only path.
    if (typeid(*gpu) != typeid(gtsam_points::IntegratedVGICPFactorGPU)) {
      return factors.linearize(values);
    }
    auto* vgicp = static_cast<gtsam_points::IntegratedVGICPFactorGPU*>(gpu);
    if (vgicp->has_cached_linearization()) return factors.linearize(values);
    batched.push_back(i);
  }
  if (batched.empty()) return factors.linearize(values);

  // Invalid/missing GPU Values fail before any factor preparation.
  for (size_t i : batched) {
    for (auto key : factors[i]->keys()) (void)values.at<gtsam::Pose3>(key);
  }

  // Local object, no change to the process-wide native optimization hooks.
  gtsam_points::NonlinearFactorSetGPU hook;
  hook.clear_counts();
  for (size_t i : batched) hook.add(factors[i]);

  auto linear = gtsam::GaussianFactorGraph::shared_ptr(
      new gtsam::GaussianFactorGraph());
  linear->resize(factors.size());
  std::vector<bool> prepared(factors.size(), false);
  std::exception_ptr failure;
  try {
    hook.linearizePreservingSynchronousVGICP(values);
  } catch (...) {
    failure = std::current_exception();
  }
  // Consume ALL prepared GPU caches before a CPU factor can throw. Also drain
  // after a catchable hook/factor failure, preventing stale cached blocks from
  // leaking into a later call at different Values. CUDA fatal errors retain
  // the existing library's fail-stop behavior; they are not hidden/retried.
  for (size_t i : batched) {
    prepared[i] = true;
    try {
      (*linear)[i] = factors[i]->linearize(values);
    } catch (...) {
      if (!failure) failure = std::current_exception();
    }
    // Compatibility preparation does not create/overwrite an error cache;
    // leave any pre-existing native error cache exactly as the old path does.
  }
  if (failure) std::rethrow_exception(failure);
  for (size_t i = 0; i < factors.size(); ++i) {
    if (factors[i] && !prepared[i]) {
      (*linear)[i] = factors[i]->linearize(values);
    }
  }
  return linear;
#endif
}

}  // namespace glim
