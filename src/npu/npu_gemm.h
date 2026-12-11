// npu_gemm.h - dense q4nx projections of prefill on the NPU (design src/kernels_npu/gemm_pf.py).
//
// One call: 1024 rows (8 columns x 4 cores x 32) x 512 tokens x 2048 k. A matrix of n rows and k
// = 2048 * KH inputs is n/1024 row groups x ceil(T/512) token groups x KH k-halves; every call's
// instruction stream is the design's, with the three buffer addresses moved to its part. The
// weights live in one buffer the CPU reads as well (place()), x is encoded to bfp16ebs8 tiles
// on the host, Y is written by the NPU row-major (k-halves into separate planes, summed here).
// The hyper-connection pair (R 256 x SH 8192 and back) is gemm_pf.py modes 1, 2 (hcd_k32_n256,
// hcu_k1_n8192): other instruction streams of the same xclbin (its cores take the mode as a
// runtime parameter), so no context switch (~2.6 ms each) between them and the projections.
#pragma once
#include <chrono>
#include <map>
#include <memory>
#include <string>

#include "../model/dense_offload.h"

namespace xe {

class NpuGemm : public DenseOffload {
 public:
  // dir: build/ffn with gp_k{KTOT}_n{N}.{xclbin,bin}; bank_bytes: room for placed weights
  // group: q4nx group of the dense weights the designs were built for (32; 64: files *_g64.bin);
  // place() keeps weights of another group on the CPU
  NpuGemm(const std::string& dir, size_t bank_bytes, int group = 32);
  ~NpuGemm() override;
  const uint8_t* place(const uint8_t* w, int n, int k) override;
  bool start(const Job* jobs, int count, int k, const float* X, int T) override;
  void wait() override;
  bool supports(int n, int k) const;
  bool hc_down(const uint8_t* w, int n, int k, const float* X, int T, float* Y) override;
  bool hc_down_begin(const uint8_t* w, int n, int k, int T) override;
  void hc_down_row(int t, const float* x) override;
  const uint32_t* hc_up(const uint8_t* w, int n, int k, const float* X, int T) override;
  bool hc_loaded() const;
  double hc_us_encode = 0, hc_us_npu = 0, hc_us_out = 0;  // the hc pair (own xclbins)
  long long hc_calls = 0;

  int min_tokens = 128;  // fewer: CPU
  double us_encode = 0, us_submit = 0, us_npu = 0, us_wait = 0, us_out = 0;  // us_npu: start .. done
  long long calls = 0, gemms = 0;
  size_t placed_bytes() const { return used_; }
  int group() const { return group_; }

  struct Impl;  // public for the .cpp's helpers

 private:
  int group_ = 32;
  std::unique_ptr<Impl> p_;
  size_t used_ = 0;
  std::chrono::steady_clock::time_point t_start_;
};

}  // namespace xe
