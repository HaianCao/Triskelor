// npu_ffn.h - run 8 MoE expert FFNs of Qwen4 on the NPU (design src/kernels_npu/expert_ffn.py).
//
// The experts live in "slots" of one host buffer (xrt::bo) shared with the NPU, each slot one
// expert blob as in experts.bin (gate | up | down, q4nx). The compiled instruction stream reads
// expert j of a call at w + j * expert_bytes; before each call the host rewrites those
// DDR-patch offsets to slot_j * expert_bytes, so any 8 slots run without recompiling.
// Output: the expert outputs y_j [2048] f32 (not weighted).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace xe {

class NpuFfn {
 public:
  static constexpr int kMaxCols = 8, kHidden = 2048;
  static constexpr size_t kExpertBytes = 1966080;  // group 32
  static size_t expert_bytes_for(int group) { return group == 64 ? 1769472 : kExpertBytes; }

  // slots: expert slots to allocate in the shared buffer; group: the experts' q4nx group (32:
  // 5120-byte blocks, 64: 4608-byte blocks; the design must be built for the same, --group)
  NpuFfn(const std::string& xclbin, const std::string& insts, int slots, int group = 32);
  size_t expert_bytes() const { return eb_; }
  ~NpuFfn();
  NpuFfn(const NpuFfn&) = delete;
  NpuFfn& operator=(const NpuFfn&) = delete;

  int slots() const { return slots_; }
  int cols() const { return cols_; }  // experts per call (columns of the design)
  uint8_t* slot(int s);  // host view of a slot (write an expert blob here)
  void flush(int s);     // make a slot written on the host visible to the NPU

  // Start the cols() experts in slots[0..cols) on x [2048] (f32, sent as bf16). Returns at once.
  void start(const int* slots, const float* x);
  // Designs built with xper = 1: column j gets its own xs[j].
  void start(const int* slots, const float* const* xs);
  bool per_column_x() const { return xper_; }
  // Wait for the call started last; y [cols()][2048].
  void wait(float* y);
  double last_call_us = 0;  // start() to the end of wait()'s NPU wait

  // Prefill design: C experts x TM tokens per call, from the same slots. Two buffer sets
  // (b = 0, 1) so the host fills one while the NPU runs the other.
  //   version 1: src/kernels_npu/expert_pf.py --cols C --tm TM, rows bf16 [2048]
  //   version 2: src/kernels_npu/expert_pf2.py --cols C (TM 64), rows bfp16ebs8 (256 blocks of
  //              9 bytes, bfp16.h), each readable 16 bytes past its end
  void load_prefill(const std::string& xclbin, const std::string& insts, int tm, int version = 1);
  int pf_cols() const { return pf_cols_; }
  int pf_tm() const { return pf_tm_; }
  bool pf_bfp16() const { return pf_version_ == 2; }
  // column j: the expert in slots[j] on rows[j][i], i < n[j] <= pf_tm()
  void pf_start(int b, const int* slots, const void* const* const* rows, const int* n);
  void pf_wait(int b);
  const float* pf_y(int b, int j) const;  // [pf_tm()][2048] after pf_wait(b) (version 1)
  const uint16_t* pf_y16(int b, int j) const;  // bf16 [pf_tm()][2048] (version 2)
  // accumulated: prep (patch, syncs, run.start), start->done, CPU between start and wait,
  // inside run.wait, output (sync + gather)
  double t_prep_us = 0, t_run_us = 0, t_cpu_us = 0, t_waitcall_us = 0, t_out_us = 0;
  long long n_calls = 0;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
  int slots_, cols_ = 0;
  size_t eb_ = kExpertBytes, xw_ = 1280, hstage_ = 10 * 1024, ocol_ = 14 * 1024;
  bool xper_ = false;
  int pf_cols_ = 0, pf_tm_ = 0, pf_version_ = 0;
};

}  // namespace xe
