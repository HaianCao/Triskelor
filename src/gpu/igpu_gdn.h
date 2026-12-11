// igpu_gdn.h - the chunked gated delta rule of GdnLayer::mix_chunk (step 2: the recurrence over
// blocks of 16 tokens) on the integrated GPU (D3D12 compute, fp32; shaders in gdn_recur.hlsl).
// The workgroups of a value head keep its 128 x 128 state in registers for the whole chunk.
//
// The inputs live in GPU-visible memory the CPU (and the NPU's output copies) write directly:
// qkv() [T][conv_dim] after conv, silu and the q/k norms; gates() [2][max_t][hv]: G, the prefix
// sums of the log decays inside each block of 16 tokens (blocks start at token 0), then beta.
// out() [T][value_dim] receives the recurrence output (before the gated norm).
#pragma once
#include <cstdint>
#include <memory>

namespace xe {

class IgpuGdn {
 public:
  // hk key heads, hv value heads (hv % hk == 0), dk = dv = 128; chunks of up to max_t tokens.
  IgpuGdn(int hk, int hv, int dk, int dv, int max_t);
  ~IgpuGdn();
  IgpuGdn(const IgpuGdn&) = delete;
  IgpuGdn& operator=(const IgpuGdn&) = delete;

  int max_t() const;
  float* qkv();    // [max_t][2 hk dk + hv dv]
  float* gates();  // [2][max_t][hv], see run()
  float* out();    // [max_t][hv dv]
  // State S [hv][dk][dv] in and out (copied), T tokens (gates of token t at gates()[t*hv + h] and
  // gates()[(max_t + t)*hv + h]). Blocking.
  // nh: value heads 0..nh-1 only (S, out() of the others untouched).
  void run(int T, float* S, int nh = -1);
  // run() in parts: submit (copies S in), wait (any number of threads, blocking in the kernel, so
  // idle OpenMP workers sleep there instead of spinning and taking the SoC's power budget from the
  // GPU), finish (waits, copies S out, sets the timings).
  void submit(int T, const float* S, int nh = -1);
  void wait();
  void finish(float* S);
  double last_gpu_us = 0;
  double last_ab_us = 0;  // of which the gdn_ab kernel
  const char* adapter() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace xe
