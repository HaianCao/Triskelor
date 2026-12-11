// igpu_qsa.h - QSA attention of a prefill chunk (QsaLayer::attend_one for every query) on the
// integrated GPU (D3D12 compute, fp32 math, bf16 K/V; shader qsa_attn.hlsl).
//
// The K/V caches of the layers live in GPU-visible memory allocated here (alloc_kv): the CPU
// reads and writes them through the returned pointers as before, and the GPU reads the same
// pages (UMA, no copies). Per chunk the CPU writes q() (the prepared q | gate rows), the
// selections in sel() / cnt(), then submit / wait / finish; out() holds the attention output.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace xe {

class IgpuQsa {
 public:
  struct Impl;
  // hq query heads, hkv kv heads (hq / hkv == 8), d == 256; chunks of up to max_t queries,
  // each selecting up to smax tokens.
  // kv8: K/V caches as QsaCache q8 (int8 rows, then float scales)
  IgpuQsa(int hq, int hkv, int d, int max_t, int smax, bool kv8 = false);
  // The first hardware adapter's memory budget (bytes; 0: none). On this machine (Ryzen AI, 32 GB)
  // the NPU's buffers and the iGPU's share it: past it the iGPU device resets (docs/performance.md).
  static double shared_budget();
  ~IgpuQsa();
  IgpuQsa(const IgpuQsa&) = delete;
  IgpuQsa& operator=(const IgpuQsa&) = delete;

  // A K and a V cache of elems 16-bit values each ([hkv][max_ctx][d] bf16, or the q8 layout); returns its id.
  int alloc_kv(size_t elems, uint16_t** k, uint16_t** v);
  void free_kv(int id);  // (after a larger one replaced it; no submit of it in flight)
  int max_t() const;
  int smax() const;
  float* q();          // [max_t][hq][2][d]
  uint32_t* sel();     // [max_t][smax]
  uint32_t* cnt();     // [max_t]: tokens selected, or (1u << 31) | n for tokens 0 .. n-1
  float* out();        // [max_t][hq][d]
  // queries t0 .. T-1 over the cache kv (its max_ctx), queued behind earlier submits (up to 16
  // before finish). wait() (the latest submit; from many threads), finish() (all; GPU time of all).
  void submit(int kv, int t0, int T, int max_ctx);
  void wait();
  void finish();
  // Indexer scores (qsa_index.hlsl): the CPU fills idx_q (query rows, stride ldi) and idx_keys
  // ([groups][128]); buffers grow on request, never while submits are in flight. submit_scores:
  // scores of rows r0 .. r0+nq-1 into idx_scores(slot) [nq][gmax], query q seeing the groups
  // g < min(gmax, (base + q) / G); returns a value for wait_value (queued like submit).
  float* idx_q(size_t floats);
  float* idx_keys(size_t floats);
  float* idx_scores(int slot, size_t floats);  // slot 0 or 1
  uint64_t submit_scores(int slot, int r0, int nq, int ldi, int ihq, int gmax, int base, int G, float inv);
  void wait_value(uint64_t v);
  double last_gpu_us = 0;
  double total_gpu_us = 0;
  const char* adapter() const;
  std::string memory() const;  // the adapter's memory use and budget (diagnostics)

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace xe
