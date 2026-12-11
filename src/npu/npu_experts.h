// npu_experts.h - ExpertOffload on the NPU. The experts live in an ExpertStore whose slots are
// the NPU's buffers (NpuFfn), so the CPU paths (prefill) and the NPU read the same, only copy.
#pragma once
#include <memory>
#include <string>

#include "model/expert_store.h"
#include "model/moe.h"
#include "npu/npu_ffn.h"

namespace xe {

class NpuExperts : public ExpertOffload {
 public:
  NpuExperts(const std::string& xclbin, const std::string& insts, int slots, const std::string& experts_bin,
             int layers, int experts_per_layer, int group = 32);
  int capacity() const override { return npu_->cols(); }
  void prepare(int layer, const int* ids, int n, const uint8_t** ptrs, bool* ready) override;
  void start(const int* order, const float* x) override;
  void wait_expert(int i) override;
  void wait(float* y) override;
  bool per_column_x() const override { return npu_->per_column_x(); }
  void start_cols(const int* idx, const float* const* xs) override;
  void wait_prepared(int i) override;
  int prefill_tm() const override { return npu_->pf_tm(); }
  bool prefill_bfp16() const override { return npu_->pf_bfp16(); }
  void prefill(int layer, const int* tile_expert, const int* tile_row0, const int* tile_n, int ntiles,
               const void* const* row_x, float* out, std::atomic<bool>* acquired = nullptr) override;
  double pf_us = 0;  // time in prefill()
  double pf_start_us = 0, pf_wait_us = 0, pf_copy_us = 0;  // parts of it
  long long pf_calls = 0, pf_tiles = 0;
  ExpertStore& store() { return *store_; }
  const NpuFfn& ffn() const { return *npu_; }
  NpuFfn& ffn() { return *npu_; }

  double call_us = 0;  // accumulated NPU calls (start to done)
  long long calls = 0;

 private:
  std::unique_ptr<NpuFfn> npu_;
  std::unique_ptr<ExpertStore> store_;
  int sl_[64], order_[64], ids_[64], n_ = 0, layer_ = 0, epl_ = 256, group_ = 32;
  bool ready_[64];
};

}  // namespace xe
