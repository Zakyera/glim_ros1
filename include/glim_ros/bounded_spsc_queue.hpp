#pragma once

#include <atomic>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace glim {

/**
 * A preallocated single-producer/single-consumer queue. tryPush never waits;
 * a full queue rejects the newest diagnostic item.
 */
template <typename T>
class BoundedSpscQueue {
 public:
  explicit BoundedSpscQueue(std::size_t capacity)
      : slots_(capacity + 1u), capacity_(capacity + 1u) {}

  bool tryPush(T value) {
    const std::size_t write = write_.load(std::memory_order_relaxed);
    const std::size_t next = (write + 1u) % capacity_;
    if (next == read_.load(std::memory_order_acquire)) {
      return false;
    }
    slots_[write] = std::move(value);
    write_.store(next, std::memory_order_release);
    updateMaximumDepth();
    return true;
  }

  bool tryPop(T* value) {
    const std::size_t read = read_.load(std::memory_order_relaxed);
    if (read == write_.load(std::memory_order_acquire)) {
      return false;
    }
    *value = std::move(*slots_[read]);
    slots_[read].reset();
    read_.store((read + 1u) % capacity_, std::memory_order_release);
    return true;
  }

  bool empty() const {
    return read_.load(std::memory_order_acquire) ==
           write_.load(std::memory_order_acquire);
  }

  std::size_t maximumDepth() const {
    return maximum_depth_.load(std::memory_order_relaxed);
  }

 private:
  void updateMaximumDepth() {
    const std::size_t write = write_.load(std::memory_order_relaxed);
    const std::size_t read = read_.load(std::memory_order_acquire);
    const std::size_t depth =
        write >= read ? write - read : capacity_ - read + write;
    std::size_t observed = maximum_depth_.load(std::memory_order_relaxed);
    while (depth > observed &&
           !maximum_depth_.compare_exchange_weak(
               observed, depth, std::memory_order_relaxed)) {
    }
  }

  std::vector<std::optional<T>> slots_;
  const std::size_t capacity_;
  alignas(64) std::atomic<std::size_t> write_{0u};
  alignas(64) std::atomic<std::size_t> read_{0u};
  std::atomic<std::size_t> maximum_depth_{0u};
};

}  // namespace glim
