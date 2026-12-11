#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "cpu/matmul.hpp"
using namespace tinyinfer::cpu;
using Fn = void (*)(const float*, const float*, float*, int, int, int);

static double time_ms(Fn fn, const float* A, const float* B, float* C, int n, int iters) {
  fn(A, B, C, n, n, n);  // warm-up
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn(A, B, C, n, n, n);
  auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

int main() {
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> d(-1.f, 1.f);
  std::printf("%-6s %-10s %10s %10s\n", "N", "kernel", "ms", "GFLOPS");
  for (int n : {256, 512, 1024}) {
    std::vector<float> A(n * n), B(n * n), C(n * n);
    for (auto& x : A) x = d(rng);
    for (auto& x : B) x = d(rng);
    int iters = n <= 256 ? 10 : (n <= 512 ? 3 : 1);
    struct { const char* name; Fn fn; } ks[] = {
        {"naive", matmul_naive}, {"reordered", matmul_reordered}, {"tiled64", matmul_tiled<64>}};
    for (auto& k : ks) {
      double ms = time_ms(k.fn, A.data(), B.data(), C.data(), n, iters);
      double gflops = 2.0 * n * n * n / (ms * 1e6);
      std::printf("%-6d %-10s %10.2f %10.2f\n", n, k.name, ms, gflops);
    }
  }
}
