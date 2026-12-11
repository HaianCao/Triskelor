// igpu_gemv.h - one q4nx GEMV kept on the integrated GPU (D3D12 compute): y = W x, x and y float.
// Used for lm_head in decode: the iGPU reads the 318 MB matrix at ~72 GB/s against ~40-55 GB/s for
// the CPU (docs/performance.md). The weights are copied once into a GPU heap.
#pragma once
#include <cstdint>
#include <memory>

namespace xe {

class IgpuGemv {
 public:
  // w: q4nx blocks of W[n][k] (canonical order); n % 32 == 0, k % 256 == 0. Throws if no GPU.
  IgpuGemv(const uint8_t* w, int n, int k);
  ~IgpuGemv();
  IgpuGemv(const IgpuGemv&) = delete;
  IgpuGemv& operator=(const IgpuGemv&) = delete;
  void run(const float* x, float* y);  // blocking
  // asynchronous: rows [0, rows) of y (rows % 32 == 0); finish() waits and copies them to y
  void start(const float* x, int rows);
  void finish(float* y);
  // nv (1..kMaxVectors) vectors x [nv][k] at once: y rows [0, rows) of each, y [nv][ldy]
  static constexpr int kMaxVectors = 4;
  void start(const float* x, int nv, int rows);
  void finish(float* y, int ldy);
  const char* adapter() const;
  const uint8_t* weights() const;  // the GPU heap copy, CPU-readable (write-back cached)
  double last_gpu_us = 0;  // GPU time of the last run (timestamps)

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xe
