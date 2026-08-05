#include "benchmark_stats.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << std::endl;
    ++g_failures;
  }
}

bool nearly_equal(double a, double b, double tol = 1e-12) {
  return std::fabs(a - b) <= tol;
}

void test_single_value() {
  const double v = rk3588_rknn::linear_percentile({7.5}, 95.0);
  expect(nearly_equal(v, 7.5), "single-value percentile should return the value");
}

void test_numpy_linear_endpoints() {
  // NumPy linear: percentile([1,2,3,4], 0) == 1, 100 == 4
  expect(nearly_equal(rk3588_rknn::linear_percentile({1, 2, 3, 4}, 0.0), 1.0), "p0");
  expect(nearly_equal(rk3588_rknn::linear_percentile({1, 2, 3, 4}, 100.0), 4.0), "p100");
}

void test_numpy_linear_interpolated() {
  // pos = 0.95 * 3 = 2.85 -> 3 + 0.85*(4-3) = 3.85 for [1,2,3,4]
  expect(nearly_equal(rk3588_rknn::linear_percentile({1, 2, 3, 4}, 95.0), 3.85), "p95 four samples");
  // pos = 0.5 * 3 = 1.5 -> 2.5
  expect(nearly_equal(rk3588_rknn::linear_percentile({1, 2, 3, 4}, 50.0), 2.5), "p50 four samples");
  // unsorted input
  expect(nearly_equal(rk3588_rknn::linear_percentile({4, 1, 3, 2}, 50.0), 2.5), "unsorted p50");
}

void test_latency_summary() {
  const auto summary = rk3588_rknn::summarize_latencies_ms({1.0, 2.0, 3.0, 4.0});
  expect(nearly_equal(summary.min_ms, 1.0), "min");
  expect(nearly_equal(summary.max_ms, 4.0), "max");
  expect(nearly_equal(summary.mean_ms, 2.5), "mean");
  expect(nearly_equal(summary.p50_ms, 2.5), "summary p50");
  expect(nearly_equal(summary.p95_ms, 3.85), "summary p95");
}

void test_rejects_empty_and_nonpositive() {
  bool threw = false;
  try {
    (void)rk3588_rknn::linear_percentile({}, 50.0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "empty percentile should throw");

  threw = false;
  try {
    (void)rk3588_rknn::summarize_latencies_ms({1.0, 0.0});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "non-positive latency should throw");

  threw = false;
  try {
    (void)rk3588_rknn::linear_percentile({1.0}, 120.0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "q out of range should throw");
}

}  // namespace

int main() {
  test_single_value();
  test_numpy_linear_endpoints();
  test_numpy_linear_interpolated();
  test_latency_summary();
  test_rejects_empty_and_nonpositive();
  if (g_failures != 0) {
    std::cerr << g_failures << " failure(s)" << std::endl;
    return 1;
  }
  std::cout << "ok" << std::endl;
  return 0;
}
