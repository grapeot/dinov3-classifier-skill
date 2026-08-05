#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace rk3588_rknn {

// Linear-percentile estimator matching NumPy percentile(..., method="linear").
// q is in [0, 100]. Values must be non-empty and finite.
inline double linear_percentile(std::vector<double> values, double q) {
  if (values.empty()) {
    throw std::invalid_argument("percentile requires a non-empty sample");
  }
  if (!(q >= 0.0 && q <= 100.0) || !std::isfinite(q)) {
    throw std::invalid_argument("percentile q must be finite and in [0, 100]");
  }
  for (double v : values) {
    if (!std::isfinite(v)) {
      throw std::invalid_argument("percentile values must be finite");
    }
  }
  std::sort(values.begin(), values.end());
  if (values.size() == 1) {
    return values[0];
  }
  const double pos = (q / 100.0) * static_cast<double>(values.size() - 1);
  const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
  const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
  if (lo == hi) {
    return values[lo];
  }
  const double w = pos - static_cast<double>(lo);
  return values[lo] * (1.0 - w) + values[hi] * w;
}

struct LatencySummary {
  double min_ms;
  double mean_ms;
  double p50_ms;
  double p95_ms;
  double p99_ms;
  double max_ms;
};

inline LatencySummary summarize_latencies_ms(const std::vector<double>& latencies_ms) {
  if (latencies_ms.empty()) {
    throw std::invalid_argument("latency summary requires a non-empty sample");
  }
  double sum = 0.0;
  double min_v = latencies_ms[0];
  double max_v = latencies_ms[0];
  for (double v : latencies_ms) {
    if (!(v > 0.0) || !std::isfinite(v)) {
      throw std::invalid_argument("latency samples must be positive and finite");
    }
    sum += v;
    min_v = std::min(min_v, v);
    max_v = std::max(max_v, v);
  }
  LatencySummary out{};
  out.min_ms = min_v;
  out.mean_ms = sum / static_cast<double>(latencies_ms.size());
  out.p50_ms = linear_percentile(latencies_ms, 50.0);
  out.p95_ms = linear_percentile(latencies_ms, 95.0);
  out.p99_ms = linear_percentile(latencies_ms, 99.0);
  out.max_ms = max_v;
  return out;
}

}  // namespace rk3588_rknn
