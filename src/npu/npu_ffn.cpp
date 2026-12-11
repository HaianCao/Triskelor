// npu_ffn.cpp - see npu_ffn.h.
#include "npu_ffn.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace xe {

namespace {
constexpr int kRows = 4;
constexpr size_t kOCore = 2 * NpuFfn::kHidden / kRows;  // 1024
// x element = one q4nx block (1280 words, 1152 at group 64); the h stage holds as many 128-word
// pieces as an element (10, 9 at group 64) at stride kOCore: xw_, hstage_, ocol_ in NpuFfn
constexpr uint32_t kOpDdrPatch = 129;
constexpr size_t kMaxBoBytes = (size_t(4) << 30) - (size_t(64) << 10);  // XRT on Windows: < 4 GB - 64 KB per bo
constexpr int kBankArg[3] = {0, 3, 4};  // buffer args the firmware translates: 0..4 (1: x, 2: o)

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
}  // namespace

struct NpuFfn::Impl {
  xrt::device dev{0u};
  xrt::xclbin xclbin;
  xrt::hw_context ctx;
  xrt::kernel kernel;
  xrt::bo bo_i, bo_x, bo_o;
  std::vector<xrt::bo> banks;  // weight buffers: buffer args 0, 3, 4 (one bo is < 4 GB)
  int per_bank = 0;
  xrt::run run;
  std::vector<uint32_t> insts;
  struct Patch {
    size_t word;     // index of arg_plus (low word) in insts; arg index at word - 2
    uint64_t inner;  // offset inside the expert
    int col;
  };
  std::vector<Patch> patches;
  std::chrono::steady_clock::time_point t0, t1;
  struct Pf {  // prefill design
    xrt::xclbin xclbin;
    xrt::hw_context ctx;
    xrt::kernel kernel;
    xrt::bo bo_i[2], bo_x[2], bo_o[2];
    xrt::run run[2];
    std::vector<uint32_t> insts;
    std::vector<Patch> patches;
    size_t xw = 0, x_col = 0, h_stage = 0, o_col = 0;
  } pf;
};

namespace {
// DDR patches of argument 0 (the weights) in a TXN stream: {word of arg_plus, offset in the expert, column}
template <class P>
std::vector<P> weight_patches(const std::vector<uint32_t>& w, size_t expert_bytes, bool* xper = nullptr) {
  std::vector<P> out;
  size_t i = 4;
  for (uint32_t op = 0; op < w[2]; ++op) {
    const uint32_t opc = w[i];
    const size_t size_word = opc == 0 ? 5 : (opc == 3 || opc == 4 || opc == 7) ? 6 : opc == 1 ? 3 : 1;
    const size_t n = w[i + size_word] / 4;
    if (xper && opc == kOpDdrPatch && w[i + 8] == 1 && (w[i + 10] | w[i + 11]) != 0) *xper = true;
    if (opc == kOpDdrPatch && w[i + 8] == 0) {
      const uint64_t plus = w[i + 10] | (uint64_t(w[i + 11]) << 32);
      out.push_back({i + 10, plus % expert_bytes, int(plus / expert_bytes)});
    }
    if (n == 0) throw std::runtime_error("NpuFfn: bad TXN op");
    i += n;
  }
  return out;
}

std::vector<uint32_t> read_insts(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("NpuFfn: cannot open " + path);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  std::vector<uint32_t> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), v.size() * 4);
  return v;
}
}  // namespace

void NpuFfn::load_prefill(const std::string& xclbin, const std::string& insts, int tm, int version) {
  auto& p = *p_;
  auto& q = p.pf;
  q.insts = read_insts(insts);
  q.patches = weight_patches<Impl::Patch>(q.insts, eb_);
  const size_t per_col = version == 2 ? 9 : 3;  // weight fills per column
  pf_cols_ = int(q.patches.size() / per_col);
  if (pf_cols_ < 1 || pf_cols_ > kMaxCols || q.patches.size() != per_col * pf_cols_)
    throw std::runtime_error("NpuFfn: unexpected weight patches in the prefill design");
  if (version == 2 && tm != 64) throw std::runtime_error("NpuFfn: prefill design 2 has 64 tokens per call");
  pf_tm_ = tm;
  pf_version_ = version;
  if (version == 2) {  // expert_pf2.py: x [kb 8][sub 4][kt 32][mi 2][8 rows] blocks, o: h stage, y
    q.x_col = 8 * 4 * 32 * 2 * 8 * 9 / 4;
    q.h_stage = 16 * 1024;
  } else {
    q.xw = size_t(tm) * 64;
    q.x_col = 16 * q.xw;
    q.h_stage = 4 * q.xw;
  }
  q.o_col = q.h_stage + size_t(tm) * kHidden / (version == 2 ? 2 : 1);  // version 2: y in bf16
  q.xclbin = xrt::xclbin(xclbin);
  p.dev.register_xclbin(q.xclbin);
  q.ctx = xrt::hw_context(p.dev, q.xclbin.get_uuid());
  q.kernel = xrt::kernel(q.ctx, "MLIR_AIE");
  for (int b = 0; b < 2; ++b) {
    q.bo_i[b] = xrt::bo(p.dev, q.insts.size() * 4, XCL_BO_FLAGS_CACHEABLE, q.kernel.group_id(1));
    q.bo_x[b] = xrt::bo(p.dev, pf_cols_ * q.x_col * 4 + 64, XRT_BO_FLAGS_HOST_ONLY, q.kernel.group_id(4));
    q.bo_o[b] = xrt::bo(p.dev, pf_cols_ * q.o_col * 4, XRT_BO_FLAGS_HOST_ONLY, q.kernel.group_id(5));
    q.run[b] = xrt::run(q.kernel);
    q.run[b].set_arg(0, 3u);
    q.run[b].set_arg(1, q.bo_i[b]);
    q.run[b].set_arg(2, uint32_t(q.insts.size()));
    q.run[b].set_arg(3, p.banks[0]);
    q.run[b].set_arg(4, q.bo_x[b]);
    q.run[b].set_arg(5, q.bo_o[b]);
    for (int k = 1; k < 3; ++k) q.run[b].set_arg(kBankArg[k] + 3, p.banks[std::min<size_t>(k, p.banks.size() - 1)]);
  }
}

void NpuFfn::pf_start(int b, const int* slots, const void* const* const* rows, const int* n) {
  auto& p = *p_;
  auto& q = p.pf;
  uint32_t* ins = q.bo_i[b].map<uint32_t*>();
  std::memcpy(ins, q.insts.data(), q.insts.size() * 4);
  for (const auto& pt : q.patches) {
    const int s = slots[pt.col];
    const uint64_t plus = uint64_t(s % p.per_bank) * eb_ + pt.inner;
    ins[pt.word - 2] = uint32_t(kBankArg[s / p.per_bank]);
    ins[pt.word] = uint32_t(plus);
    ins[pt.word + 1] = uint32_t(plus >> 32);
  }
  q.bo_i[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  if (pf_version_ == 2) {
    // x of column j: tiles (kb 8, sub 4, kt 32, mi 2) of 8 rows' blocks (block kb * 32 + kt of
    // token 16 sub + 8 mi + m). Written in increasing order with 16-byte copies of 9-byte
    // blocks: each overwrites 7 bytes that the next copy writes again.
    alignas(16) static const uint8_t zero[2048 / 8 * 9 + 16] = {};
    uint8_t* xb = q.bo_x[b].map<uint8_t*>();
    for (int j = 0; j < pf_cols_; ++j) {
      uint8_t* d = xb + size_t(j) * q.x_col * 4;
      const uint8_t* src[64];
      for (int m = 0; m < 64; ++m) src[m] = m < n[j] ? static_cast<const uint8_t*>(rows[j][m]) : zero;
      for (int kb = 0; kb < 8; ++kb)
        for (int s = 0; s < 4; ++s)
          for (int kt = 0; kt < 32; ++kt) {
            const size_t so = size_t(kb * 32 + kt) * 9;
            for (int m = 0; m < 16; ++m, d += 9)
              _mm_storeu_si128(reinterpret_cast<__m128i*>(d), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src[s * 16 + m] + so)));
          }
    }
    q.bo_x[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
    q.run[b].start();
    return;
  }
  // x of column j: [slice 16 (k 128)][mi][kt 16][8 rows][8 k], bf16; rows past n[j] are zero
  uint16_t* xb = q.bo_x[b].map<uint16_t*>();
  const int MI = pf_tm_ / 8;
  for (int j = 0; j < pf_cols_; ++j) {
    uint16_t* xc = xb + size_t(j) * 16 * q.xw * 2;
    for (int m = 0; m < pf_tm_; ++m) {
      const int mi = m / 8, r = m % 8;
      const uint16_t* src = m < n[j] ? static_cast<const uint16_t*>(rows[j][m]) : nullptr;
      for (int k8 = 0; k8 < kHidden / 8; ++k8) {  // 8 consecutive k: one tile row
        const int slice = k8 / 16, kt = k8 % 16;
        uint16_t* d = xc + (((size_t(slice) * MI + mi) * 16 + kt) * 64 + r * 8);
        if (src)
          std::memcpy(d, src + k8 * 8, 16);
        else
          std::memset(d, 0, 16);
      }
    }
  }
  q.bo_x[b].sync(XCL_BO_SYNC_BO_TO_DEVICE);
  q.run[b].start();
}

void NpuFfn::pf_wait(int b) {
  auto& q = p_->pf;
  if (q.run[b].wait(std::chrono::milliseconds(10000)) != ERT_CMD_STATE_COMPLETED)
    throw std::runtime_error("NpuFfn: prefill call failed or timed out");
  q.bo_o[b].sync(XCL_BO_SYNC_BO_FROM_DEVICE);
}

const float* NpuFfn::pf_y(int b, int j) const {
  auto& q = p_->pf;  // the non-const map(): the const overload is not exported by every XRT build
  return q.bo_o[b].map<float*>() + j * q.o_col + q.h_stage;
}

const uint16_t* NpuFfn::pf_y16(int b, int j) const {
  auto& q = p_->pf;
  return reinterpret_cast<const uint16_t*>(q.bo_o[b].map<uint32_t*>() + j * q.o_col + q.h_stage);
}

NpuFfn::NpuFfn(const std::string& xclbin, const std::string& insts, int slots, int group)
    : p_(new Impl), slots_(slots), eb_(expert_bytes_for(group)) {
  auto& p = *p_;
  xw_ = group == 64 ? 1152 : 1280;
  hstage_ = xw_ / 128 * kOCore;
  ocol_ = hstage_ + kRows * kOCore;
  std::ifstream f(insts, std::ios::binary);
  if (!f) throw std::runtime_error("NpuFfn: cannot open " + insts);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  p.insts.resize(raw.size() / 4);
  std::memcpy(p.insts.data(), raw.data(), p.insts.size() * 4);

  // Walk the TXN ops (header 4 words) and collect the DDR patches of argument 0 (the weights).
  const auto& w = p.insts;
  size_t i = 4;
  for (uint32_t op = 0; op < w[2]; ++op) {
    const uint32_t opc = w[i];
    const size_t size_word = opc == 0 ? 5 : (opc == 3 || opc == 4 || opc == 7) ? 6 : opc == 1 ? 3 : 1;
    const size_t n = w[i + size_word] / 4;
    if (opc == kOpDdrPatch && w[i + 8] == 1 && (w[i + 10] | w[i + 11]) != 0) xper_ = true;  // x at j * kXWords
    if (opc == kOpDdrPatch && w[i + 8] == 0) {
      const uint64_t plus = w[i + 10] | (uint64_t(w[i + 11]) << 32);
      p.patches.push_back({i + 10, plus % eb_, int(plus / eb_)});
    }
    if (n == 0) throw std::runtime_error("NpuFfn: bad TXN op");
    i += n;
  }
  cols_ = int(p.patches.size() / 3);
  if (cols_ < 1 || cols_ > kMaxCols || p.patches.size() != size_t(3 * cols_))
    throw std::runtime_error("NpuFfn: unexpected weight patches");

  p.xclbin = xrt::xclbin(xclbin);
  p.dev.register_xclbin(p.xclbin);
  p.ctx = xrt::hw_context(p.dev, p.xclbin.get_uuid());
  p.kernel = xrt::kernel(p.ctx, "MLIR_AIE");
  p.bo_i = xrt::bo(p.dev, p.insts.size() * 4, XCL_BO_FLAGS_CACHEABLE, p.kernel.group_id(1));
  p.per_bank = int(kMaxBoBytes / eb_);
  const int nbanks = (slots + p.per_bank - 1) / p.per_bank;
  if (nbanks > 3) throw std::runtime_error("NpuFfn: at most 3 weight buffers (" + std::to_string(3 * p.per_bank) + " slots)");
  for (int b = 0; b < nbanks; ++b) {
    const int n = std::min(p.per_bank, slots - b * p.per_bank);
    p.banks.emplace_back(p.dev, size_t(n) * eb_, XRT_BO_FLAGS_HOST_ONLY, p.kernel.group_id(kBankArg[b] + 3));
  }
  const size_t x_bytes = (xper_ ? cols_ : 1) * xw_ * 4;
  p.bo_x = xrt::bo(p.dev, x_bytes, XRT_BO_FLAGS_HOST_ONLY, p.kernel.group_id(4));
  p.bo_o = xrt::bo(p.dev, cols_ * ocol_ * 4, XRT_BO_FLAGS_HOST_ONLY, p.kernel.group_id(5));
  std::memset(p.bo_x.map<void*>(), 0, x_bytes);
  p.run = xrt::run(p.kernel);
  p.run.set_arg(0, 3u);
  p.run.set_arg(1, p.bo_i);
  p.run.set_arg(2, uint32_t(p.insts.size()));
  p.run.set_arg(3, p.banks[0]);
  p.run.set_arg(4, p.bo_x);
  p.run.set_arg(5, p.bo_o);
  for (int b = 1; b < 3; ++b) p.run.set_arg(kBankArg[b] + 3, p.banks[std::min<size_t>(b, p.banks.size() - 1)]);
}

NpuFfn::~NpuFfn() = default;

uint8_t* NpuFfn::slot(int s) {
  auto& p = *p_;
  return p.banks[s / p.per_bank].map<uint8_t*>() + size_t(s % p.per_bank) * eb_;
}

void NpuFfn::flush(int s) {
  auto& p = *p_;
  p.banks[s / p.per_bank].sync(XCL_BO_SYNC_BO_TO_DEVICE, eb_, size_t(s % p.per_bank) * eb_);
}

void NpuFfn::start(const int* slots, const float* x) {
  const float* xs[kMaxCols];
  for (int j = 0; j < kMaxCols; ++j) xs[j] = x;
  start(slots, xs);
}

void NpuFfn::start(const int* slots, const float* const* xs) {
  auto& p = *p_;
  p.t0 = std::chrono::steady_clock::now();
  for (const auto& q : p.patches) {
    const int s = slots[q.col];
    const uint64_t plus = uint64_t(s % p.per_bank) * eb_ + q.inner;
    p.insts[q.word - 2] = uint32_t(kBankArg[s / p.per_bank]);
    p.insts[q.word] = uint32_t(plus);
    p.insts[q.word + 1] = uint32_t(plus >> 32);
  }
  std::memcpy(p.bo_i.map<void*>(), p.insts.data(), p.insts.size() * 4);
  p.bo_i.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  auto* xb = p.bo_x.map<uint16_t*>();
  for (int j = 0; j < (xper_ ? cols_ : 1); ++j) {
    uint16_t* d = xb + size_t(j) * xw_ * 2;
    if (j > 0 && xs[j] == xs[j - 1])
      std::memcpy(d, d - xw_ * 2, kHidden * 2);
    else
      for (int i = 0; i < kHidden; ++i) d[i] = to_bf16(xs[j][i]);
    if (!xper_)
      for (int c = 1; c < cols_; ++c)
        if (xs[c] != xs[0]) throw std::runtime_error("NpuFfn: this design has one x for all columns");
  }
  p.bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  p.run.start();
  p.t1 = std::chrono::steady_clock::now();
  t_prep_us += std::chrono::duration<double, std::micro>(p.t1 - p.t0).count();
}

void NpuFfn::wait(float* y) {
  auto& p = *p_;
  const auto tw = std::chrono::steady_clock::now();
  t_cpu_us += std::chrono::duration<double, std::micro>(tw - p.t1).count();
  if (p.run.wait(std::chrono::milliseconds(10000)) != ERT_CMD_STATE_COMPLETED)
    throw std::runtime_error("NpuFfn: NPU call failed or timed out");
  const auto tr = std::chrono::steady_clock::now();
  last_call_us = std::chrono::duration<double, std::micro>(tr - p.t0).count();
  t_run_us += std::chrono::duration<double, std::micro>(tr - p.t1).count();
  t_waitcall_us += std::chrono::duration<double, std::micro>(tr - tw).count();
  p.bo_o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  const float* o = p.bo_o.map<const float*>();
  // core p, element b holds 32 partial sums of m-tile 2b + p/2; cores 2q and 2q+1 add up
  for (int j = 0; j < cols_; ++j) {
    const float* oc = o + j * ocol_ + hstage_;
    float* yj = y + size_t(j) * kHidden;
    for (int b = 0; b < 32; ++b)
      for (int q = 0; q < 2; ++q) {
        const float* a = oc + (2 * q) * kOCore + b * 32;
        const float* c = oc + (2 * q + 1) * kOCore + b * 32;
        float* d = yj + (2 * b + q) * 32;
        for (int i = 0; i < 32; ++i) d[i] = a[i] + c[i];
      }
  }
  t_out_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tr).count();
  ++n_calls;
}

}  // namespace xe
