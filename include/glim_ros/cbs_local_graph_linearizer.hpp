#pragma once

#include <gtsam/linear/GaussianFactorGraph.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam_points/optimizers/linearization_hook.hpp>

#include <exception>
#include <unordered_set>
#include <vector>

namespace glim {

// Synchronous, per-call preparation at EXACTLY the supplied LOCAL Values.
// Use on the source backend thread, not concurrently with factor evaluation:
// native GPU factors hold mutable, single-consumption linearization caches.
inline gtsam::GaussianFactorGraph::shared_ptr linearizeCbsLocalGraphBatched(
    const gtsam::NonlinearFactorGraph& factors, const gtsam::Values& values) {
  // Duplicate pointers can share a single GPU cache. Retain the original
  // behavior for this unusual graph instead of consuming that cache twice.
  std::unordered_set<const gtsam::NonlinearFactor*> unique;
  for (const auto& factor : factors) {
    if (factor && !unique.insert(factor.get()).second) {
      return factors.linearize(values);
    }
  }

  gtsam_points::LinearizationHook hook;
  std::vector<size_t> batched;
  for (size_t i = 0; i < factors.size(); ++i) {
    if (factors[i] && hook.add(factors[i])) batched.push_back(i);
  }
  if (batched.empty()) return factors.linearize(values);

  auto linear = gtsam::GaussianFactorGraph::shared_ptr(
      new gtsam::GaussianFactorGraph());
  linear->resize(factors.size());
  std::vector<bool> prepared(factors.size(), false);
  std::exception_ptr failure;
  try {
    hook.linearize(values);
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
    try {
      // The native GPU hook also prepares an error cache. Consume it at the
      // SAME Values, or a subsequent ordinary error(new_values) can return
      // this old cached number. It is not part of marginal construction.
      (void)factors[i]->error(values);
    } catch (...) {
      if (!failure) failure = std::current_exception();
    }
  }
  if (failure) std::rethrow_exception(failure);
  for (size_t i = 0; i < factors.size(); ++i) {
    if (factors[i] && !prepared[i]) {
      (*linear)[i] = factors[i]->linearize(values);
    }
  }
  return linear;
}

}  // namespace glim
