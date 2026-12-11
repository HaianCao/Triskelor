// moe.h - Qwen4 sparse MoE block (CPU path).
//
// Per token (matches tools/ref_model.py RefModel.moe and transformers' Qwen4MoeTextSparseMoeBlock):
//   p = softmax(W_router x)  (bf16 router, fp32 math)
//   top-8 experts by p (ties: lower index first), weights renormalized to sum 1
//   expert e: down_e( silu(gate_e x) * up_e x )        gate/up [512][2048], down [2048][512], q4nx
//   shared:   sigmoid(w_sg . x) * down_s( silu(gate_s x) * up_s x )
//   y = sum_e w_e expert_e(x) + shared(x)
// Expert weights come from an ExpertSource: one blob per (layer, expert) laid out like
// experts.bin of the export: gate | up | down, each q4nx in canonical block order.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

#include "../kernels_cpu/q4nx_gemv.h"

namespace xe {

struct MoeDims {
  int hidden = 2048;
  int experts = 256, topk = 8;
  int inter = 512, shared_inter = 512;
  bool norm_topk = true;
  int group = 32;  // routed experts' q4nx group: 32 (5120-byte blocks) or 64 (4608, 4.5 bits)
  size_t gate_bytes() const { return q4nx_bytes(inter, hidden, group); }
  size_t down_bytes() const { return q4nx_bytes(hidden, inter, group); }
  size_t expert_bytes() const { return 2 * gate_bytes() + down_bytes(); }  // 1,966,080 for Qwen4 (1,769,472 at 64)
};

// Where expert weights live: RAM, mmap, or the expert cache fed from NVMe.
class ExpertSource {
 public:
  virtual ~ExpertSource() = default;
  virtual const uint8_t* expert(int layer, int e) = 0;  // blob of MoeDims::expert_bytes()
  // n experts at once (pointers valid until the next call; the store may read them in parallel)
  virtual void acquire(int layer, const int* ids, int n, const uint8_t** ptrs) {
    for (int i = 0; i < n; ++i) ptrs[i] = expert(layer, ids[i]);
  }
  // experts likely needed soon (no-op unless the source reads from storage)
  // keep: reads for layers about to run (prefill), evicted only as a last resort
  virtual void prefetch_hint(int layer, const int* ids, int n, bool keep = false) {}
};

// All experts of all layers in one contiguous region (experts.bin mapped or loaded).
class FlatExperts : public ExpertSource {
 public:
  FlatExperts(const uint8_t* base, int experts_per_layer, size_t expert_bytes)
      : base_(base), epl_(experts_per_layer), eb_(expert_bytes) {}
  const uint8_t* expert(int layer, int e) override { return base_ + (size_t(layer) * epl_ + e) * eb_; }

 private:
  const uint8_t* base_;
  int epl_;
  size_t eb_;
};

// Runs some routed experts elsewhere (the NPU: src/npu/npu_experts.h), asynchronously.
// prepare(): make all n experts resident in one batch (pinned until the next prepare), starting
//   the reads of the missing ones without waiting; their addresses, and which are ready now.
// start(order, x): run experts order[0..capacity()) of the prepared batch there (waiting first
//   for any of them still being read); returns at once.
// wait_expert(i): wait for the read of prepared expert i (the CPU's missing ones).
// wait(y): the outputs of the started ones, y [capacity][hidden] (not weighted).
class ExpertOffload {
 public:
  virtual ~ExpertOffload() = default;
  virtual int capacity() const = 0;
  virtual void prepare(int layer, const int* ids, int n, const uint8_t** ptrs, bool* ready) = 0;
  virtual void start(const int* order, const float* x) = 0;
  virtual void wait_expert(int i) = 0;
  virtual void wait(float* y) = 0;
  // Several tokens in one call (speculative verify): column j runs prepared expert idx[j] on
  // xs[j] (an expert may appear twice). Only when per_column_x(). wait_prepared(i): until the
  // prepared expert i has been read.
  virtual bool per_column_x() const { return false; }
  virtual void start_cols(const int* idx, const float* const* xs) {}
  virtual void wait_prepared(int i) {}
  // Prefill on the offload: tile t runs expert tile_expert[t] on the packed rows
  // tile_row0[t] .. + tile_n[t] (inputs row_x[r]: bf16, or bfp16ebs8 blocks when
  // prefill_bfp16(), see npu/bfp16.h); outputs to out + r * hidden.
  // prefill_tm(): rows per tile (0: no prefill design).
  virtual int prefill_tm() const { return 0; }
  virtual bool prefill_bfp16() const { return false; }
  // acquired (if given) is set once the offload has taken its expert slots from the store.
  virtual void prefill(int layer, const int* tile_expert, const int* tile_row0, const int* tile_n, int ntiles,
                       const void* const* row_x, float* out, std::atomic<bool>* acquired = nullptr) {}
};

struct MoeWeights {  // views, not owned
  const uint16_t* router = nullptr;     // bf16 [experts][hidden]
  const uint8_t* sh_gate = nullptr;     // q4nx [shared_inter][hidden]
  const uint8_t* sh_up = nullptr;       // q4nx [shared_inter][hidden]
  const uint8_t* sh_down = nullptr;     // q4nx [hidden][shared_inter]
  const uint16_t* sh_gate_w = nullptr;  // bf16 [hidden] (shared_expert_gate)
};

struct MoeTiming {  // accumulated microseconds
  double router = 0, fetch = 0, gate_up = 0, down = 0, combine = 0, offload_wait = 0;
  int tokens = 0;
};

bool imatrix_on();
void imatrix_add(int layer, int E, int H, int I, const float* x, const int* row_tok, const int* off,
                 const std::vector<int>& used, const float* h);
void imatrix_save(int layers);  // XE_IMATRIX=file (see moe.cpp)

class MoeLayer {
 public:
  MoeLayer(const MoeDims& d, const MoeWeights& w, ExpertSource* src, int layer, int threads = 0);
  void decode(const float* x, float* y);
  void forward(const float* x, int T, float* y);
  // T = 2..4 tokens with an offload that takes one x per column: one call for all T.
  void forward_offload(const float* x, int T, float* y);

  // Routing of the last decoded token (for routing traces / cache statistics).
  const std::vector<int>& topk_ids() const { return ids_; }
  const std::vector<float>& topk_weights() const { return tw_; }

  bool exact_gemv = false;
  ExpertOffload* offload = nullptr;  // routed experts there (decode, and forward of T <= 8 token by token)
  // Decode: predict the next layer's experts with its router on this layer's input and
  // prefetch them (ExpertSource::prefetch_hint), while the current layer computes.
  MoeLayer* next = nullptr;
  bool prefetch_next = false;
  int prefetch_k = 8;  // prefetch the k most likely of the predicted experts
  void set_source(ExpertSource* src) { src_ = src; }
  // A long prompt starts: read every expert of this layer ahead (kept until it runs).
  void prefetch_all() {
    std::vector<int> all(d_.experts);
    for (int e = 0; e < d_.experts; ++e) all[e] = e;
    if (src_) src_->prefetch_hint(layer_, all.data(), d_.experts, true);
  }
  void rank(const float* x, int n, int* out);  // top-n experts of this layer's router on x
  long long predicted = 0, predicted_right = 0;  // prefetch accuracy: of next's experts, how many were guessed
  MoeTiming timing;

 private:
  void route(const float* x);
  void prefetch_for_next(const float* x);
  std::vector<int> guess_;  // experts predicted for this layer by the previous one
  MoeDims d_;
  MoeWeights w_;
  ExpertSource* src_;
  int layer_, threads_;
  std::vector<float> logits_, gu_, h_, down_;
  std::vector<int> ids_, order_;
  std::vector<float> tw_;
  Q8Buf xq_;
  std::vector<std::unique_ptr<Q8Buf>> hq_;  // hidden activation of each active expert, int8
};

}  // namespace xe
