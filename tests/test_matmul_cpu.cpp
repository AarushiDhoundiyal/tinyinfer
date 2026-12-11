#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "cpu/matmul.hpp"
using namespace tinyinfer::cpu;

// Reference in double precision, so we measure our float kernels against ground truth.
static void ref(const std::vector<float>& A, const std::vector<float>& B,
                std::vector<double>& C, int M, int N, int K) {
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      double s = 0;
      for (int k = 0; k < K; ++k) s += (double)A[i * K + k] * B[k * N + j];
      C[i * N + j] = s;
    }
}

static bool check(const char* name, void (*fn)(const float*, const float*, float*, int, int, int),
                  int M, int N, int K) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> d(-1.f, 1.f);
  std::vector<float> A(M * K), B(K * N), C(M * N);
  std::vector<double> R(M * N);
  for (auto& x : A) x = d(rng);
  for (auto& x : B) x = d(rng);
  fn(A.data(), B.data(), C.data(), M, N, K);
  ref(A, B, R, M, N, K);
  double max_err = 0;
  for (int i = 0; i < M * N; ++i) {
    double err = std::fabs(C[i] - R[i]) / (1e-3 + std::fabs(R[i]));
    max_err = std::max(max_err, err);
  }
  bool ok = max_err < 1e-2;  // relative tolerance for fp32 accumulation
  std::printf("[%s] %-10s M=%d N=%d K=%d max_rel_err=%.2e\n", ok ? "PASS" : "FAIL", name, M, N, K, max_err);
  return ok;
}

int main() {
  bool ok = true;
  // Include odd sizes that are NOT multiples of the tile size to catch edge bugs.
  int shapes[][3] = {{64, 64, 64}, {100, 77, 53}, {129, 130, 131}, {1, 128, 64}};
  for (auto& s : shapes) {
    ok &= check("naive", matmul_naive, s[0], s[1], s[2]);
    ok &= check("reordered", matmul_reordered, s[0], s[1], s[2]);
    ok &= check("tiled", matmul_tiled<64>, s[0], s[1], s[2]);
  }
  return ok ? 0 : 1;
}
