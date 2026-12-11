// dense_offload.h - dense q4nx projections run elsewhere (the NPU) in prefill.
#pragma once
#include <cstdint>

namespace xe {

class DenseOffload {
 public:
  struct Job {
    const uint8_t* w;  // a placed matrix, q4nx [n][k]
    int n;
    float* y;  // [T][n]
  };
  virtual ~DenseOffload() = default;
  // Copy W (q4nx [n][k]) where the offload reads it. Returns the pointer the caller uses from
  // now on for every path (the copy, same bytes), or w itself if this matrix is not taken.
  virtual const uint8_t* place(const uint8_t* w, int n, int k) = 0;
  // Start Y_j[T][n_j] = X[T][k] W_j^T for jobs sharing X. false: none started (too few tokens,
  // a matrix not placed): the caller computes them. X must stay valid until wait().
  virtual bool start(const Job* jobs, int count, int k, const float* X, int T) = 0;
  virtual void wait() = 0;  // the outputs of the last start()
  // Hyper-connection low-rank pair on placed matrices (down: R x SH, up: SH x R), synchronous.
  // hc_down: Y[T][R] = X[T][SH] W^T. hc_up: Y = X[T][R] W^T as bf16 pairs, word (t, g, i) of
  // [T][SH / 2048][1024] = (Y[t][2048 g + i], Y[t][2048 g + 1024 + i]) (low, high half), valid
  // until the next hc_up. false / null: not taken (the caller computes it).
  virtual bool hc_down(const uint8_t* w, int n, int k, const float* X, int T, float* Y) { return false; }
  // hc_down with X given row by row (as it is computed, from any thread): true from
  // hc_down_begin, then hc_down_row for every t < T, then hc_down(.., X = nullptr, ..).
  virtual bool hc_down_begin(const uint8_t* w, int n, int k, int T) { return false; }
  virtual void hc_down_row(int t, const float* x) {}
  virtual const uint32_t* hc_up(const uint8_t* w, int n, int k, const float* X, int T) { return nullptr; }
  bool gemm(const uint8_t* w, int n, int k, const float* X, int T, float* Y) {
    const Job j{w, n, Y};
    if (!start(&j, 1, k, X, T)) return false;
    wait();
    return true;
  }
};

}  // namespace xe
