#pragma once

#include <cstddef>

namespace glim {

// Budget for optional expensive diagnostics, not for estimator work. Count
// eligible updates only; a zero budget disables sampling, never means unlimited.
class CbsDiagnosticBudget {
 public:
  void configure(bool enabled, int stride, int max_updates) {
    enabled_ = enabled;
    stride_ = stride > 0 ? static_cast<std::size_t>(stride) : 1u;
    max_updates_ = max_updates > 0 ? static_cast<std::size_t>(max_updates) : 0u;
    seen_ = samples_ = 0u;
  }

  bool shouldSample() {
    const auto update = seen_++;
    if (!enabled_ || samples_ >= max_updates_ || update % stride_ != 0u) {
      return false;
    }
    ++samples_;
    return true;
  }

  std::size_t samples() const { return samples_; }
  std::size_t seen() const { return seen_; }

 private:
  bool enabled_ = false;
  std::size_t stride_ = 20u;
  std::size_t max_updates_ = 40u;
  std::size_t seen_ = 0u;
  std::size_t samples_ = 0u;
};

}  // namespace glim
