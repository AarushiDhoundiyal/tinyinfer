// CPU matmul variants. All compute C[M,N] = A[M,K] * B[K,N], row-major, float32.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>

namespace tinyinfer::cpu {

// v0: textbook i-j-k. B is walked column-wise -> stride-N accesses -> cache-unfriendly.
inline void matmul_naive(const float* A, const float* B, float* C,
                         int M, int N, int K) {
  for (int i = 0; i < M; ++i)
    for (int j = 0; j < N; ++j) {
      float acc = 0.f;
      for (int k = 0; k < K; ++k) acc += A[i * K + k] * B[k * N + j];
      C[i * N + j] = acc;
    }
}

// v1: i-k-j. Inner loop walks B and C contiguously -> cache friendly, auto-vectorizes.
inline void matmul_reordered(const float* A, const float* B, float* C,
                             int M, int N, int K) {
  std::memset(C, 0, sizeof(float) * (size_t)M * N);
  for (int i = 0; i < M; ++i)
    for (int k = 0; k < K; ++k) {
      const float a = A[i * K + k];
      for (int j = 0; j < N; ++j) C[i * N + j] += a * B[k * N + j];
    }
}

// v2: cache blocking. Work on BS x BS tiles so they stay resident in L1/L2.
template <int BS = 64>
inline void matmul_tiled(const float* A, const float* B, float* C,
                         int M, int N, int K) {
  std::memset(C, 0, sizeof(float) * (size_t)M * N);
  for (int ii = 0; ii < M; ii += BS)
    for (int kk = 0; kk < K; kk += BS)
      for (int jj = 0; jj < N; jj += BS) {
        const int iM = std::min(ii + BS, M);
        const int kM = std::min(kk + BS, K);
        const int jM = std::min(jj + BS, N);
        for (int i = ii; i < iM; ++i)
          for (int k = kk; k < kM; ++k) {
            const float a = A[i * K + k];
            for (int j = jj; j < jM; ++j) C[i * N + j] += a * B[k * N + j];
          }
      }
}

}  // namespace tinyinfer::cpu
