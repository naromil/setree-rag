#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <ranges>
#include <string>
#include <vector>

// =============================================================================
// Helper: simple timer for benchmarking algorithms
// =============================================================================
class Timer {
  std::chrono::high_resolution_clock::time_point start_;

 public:
  Timer() : start_(std::chrono::high_resolution_clock::now()) {}

  auto elapsed() const {
    auto now = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double>(now - start_).count();
  }

  void reset() { start_ = std::chrono::high_resolution_clock::now(); }
};

std::ostream& operator<<(std::ostream& os, const Timer& t) {
  return os << std::fixed << std::setprecision(6) << t.elapsed() << "s";
}

// =============================================================================
// Your algorithms go here
// =============================================================================

// Example: demo algorithm using C++20 ranges
template <std::ranges::range R>
auto demo_algorithm(const R& input) -> std::ranges::range_value_t<R> {
  // C++20 ranges example: sum of squares
  auto squares = input | std::views::transform([](auto x) { return x * x; });
  return std::reduce(std::ranges::begin(squares), std::ranges::end(squares));
}

// =============================================================================
// Main / test harness
// =============================================================================
int main() {
  std::cout << "=== Tree-RAG: C++20 Algorithmic Playground ===\n\n";

  // Seed data — use long long to avoid overflow in demo
  std::vector<long long> data(1'000);
  std::iota(data.begin(), data.end(), 1LL);

  // Benchmark the demo algorithm
  Timer t;
  auto result = demo_algorithm(data);

  std::cout << "Demo algorithm (sum of squares of 1..1000):\n";
  std::cout << "  Result: " << result << '\n';
  std::cout << "  Time:   " << t << '\n';

  std::cout << "\nReady to implement your algorithms!\n";
  return 0;
}
