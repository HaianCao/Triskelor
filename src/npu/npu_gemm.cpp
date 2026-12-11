// npu_gemm.cpp - see npu_gemm.h.
#include "npu_gemm.h"
#include "bfp16.h"
#include "kernels_cpu/q4nx_gemv.h"

#include <windows.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

namespace xe {

namespace {
constexpr uint32_t kOpDdrPatch = 129;
constexpr int kRows = 1024, kTok = 512, kKHalf = 2048;  // one call
constexpr int kTT = 128, kNT = 4, kKB = 8, kSubs = kTT / 16;
constexpr size_t kBlockBytes = 5120;
constexpr size_t kXElem = 16 * 256 * 9 / 8;                          // bytes of one x element
constexpr size_t kXCall = size_t(kNT) * kKB * kSubs * kXElem;        // x bytes of one call
using clk = std::chrono::steady_clock;
double us_since(clk::time_point t) { return std::chrono::duration<double, std::micro>(clk::now() - t).count(); }

std::vector<uint32_t> read_words(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("NpuGemm: cannot open " + path);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  std::vector<uint32_t> v(raw.size() / 4);
  std::memcpy(v.data(), raw.data(), v.size() * 4);
  return v;
}

}  // namespace

struct NpuGemm::Impl {
  struct Patch {
    size_t word;  // arg_plus (low word) in the instruction stream
    uint32_t arg;
    uint64_t plus;
  };
  struct Variant {
    std::vector<uint32_t> insts;
    std::vector<Patch> patches;
  };
  struct Placed {
    size_t offset;
    int n, k;
  };
  struct Slot {
    xrt::bo ins;
    xrt::run run;
  };
  xrt::device dev{0u};
  xrt::xclbin xclbin;
  xrt::hw_context ctx;
  xrt::kernel kernel;
  xrt::bo bank, bo_x, bo_o;
  size_t x_cap = 0, o_cap = 0;
  bool bank_dirty = false;
  std::map<std::pair<int, int>, Variant> variants;  // (k-blocks of a row, n)
  std::map<const uint8_t*, Placed> placed;
  std::vector<Slot> slots;
  size_t ins_words = 0;
  struct Pending {
    DenseOffload::Job job;
    size_t o_off;  // floats into bo_o
    int KH;
  };
  std::vector<Pending> pending;
  int ncalls = 0, T = 0, Tpad = 0;
  size_t o_bytes = 0;
  struct Fam {  // the hc pair: one mode of the xclbin each, own buffers
    Variant var;
    xrt::kernel kernel;
    xrt::bo bo_x, bo_o;
    size_t x_cap = 0, o_cap = 0;
    std::vector<Slot> slots;
    bool ok = false;
  };
  Fam hcd, hcu;
  int hcd_T = -1;  // rows given by hc_down_row for this T
  uint8_t* hcd_xb = nullptr;
};

namespace {
NpuGemm::Impl::Variant load_variant(const std::string& path) {
  NpuGemm::Impl::Variant v;
  v.insts = read_words(path);
  const auto& w = v.insts;
  size_t i = 4;
  for (uint32_t op = 0; op < w[2]; ++op) {
    const uint32_t opc = w[i];
    const size_t size_word = opc == 0 ? 5 : (opc == 3 || opc == 4 || opc == 7) ? 6 : opc == 1 ? 3 : 1;
    const size_t nw = w[i + size_word] / 4;
    if (opc == kOpDdrPatch) v.patches.push_back({i + 10, w[i + 8], w[i + 10] | (uint64_t(w[i + 11]) << 32)});
    if (nw == 0) throw std::runtime_error("NpuGemm: bad TXN op");
    i += nw;
  }
  return v;
}

// One call per token group of 512; arg bases: w, x tg * x_call, o tg * o_call. Waits.
void run_fam(xrt::device& dev, NpuGemm::Impl::Fam& f, xrt::bo& bank, size_t woff, int TG, size_t x_call,
             size_t o_call) {
  while (int(f.slots.size()) < TG) {
    NpuGemm::Impl::Slot s;
    s.ins = xrt::bo(dev, f.var.insts.size() * 4, XCL_BO_FLAGS_CACHEABLE, f.kernel.group_id(1));
    s.run = xrt::run(f.kernel);
    f.slots.push_back(std::move(s));
  }
  for (int tg = 0; tg < TG; ++tg) {
    auto& s = f.slots[tg];
    uint32_t* ins = s.ins.map<uint32_t*>();
    std::memcpy(ins, f.var.insts.data(), f.var.insts.size() * 4);
    const uint64_t base[3] = {woff, tg * x_call, tg * o_call};
    for (const auto& pt : f.var.patches) {
      const uint64_t v = pt.plus + base[pt.arg];
      ins[pt.word] = uint32_t(v);
      ins[pt.word + 1] = uint32_t(v >> 32);
    }
    s.ins.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    s.run.set_arg(0, 3u);
    s.run.set_arg(1, s.ins);
    s.run.set_arg(2, uint32_t(f.var.insts.size()));
    s.run.set_arg(3, bank);
    s.run.set_arg(4, f.bo_x);
    s.run.set_arg(5, f.bo_o);
    s.run.start();
  }
  for (int tg = 0; tg < TG; ++tg)
    if (f.slots[tg].run.wait(std::chrono::milliseconds(10000)) != ERT_CMD_STATE_COMPLETED)
      throw std::runtime_error("NpuGemm: hc call failed or timed out");
}
}  // namespace

NpuGemm::NpuGemm(const std::string& dir, size_t bank_bytes, int group) : p_(new Impl), group_(group) {
  auto& p = *p_;
  const std::string suf = group == 64 ? "_g64" : "";
  std::string xclbin;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    const std::string name = e.path().filename().string();
    int kt, n;
    if (e.path().extension() != ".bin" || std::sscanf(name.c_str(), "gp_k%d_n%d", &kt, &n) != 2) continue;
    if (name != "gp_k" + std::to_string(kt) + "_n" + std::to_string(n) + suf + ".bin") continue;
    Impl::Variant v = load_variant(e.path().string());
    p.ins_words = std::max(p.ins_words, v.insts.size());
    p.variants[{kt, n}] = std::move(v);
    if (xclbin.empty()) xclbin = (e.path().parent_path() / (e.path().stem().string() + ".xclbin")).string();
  }
  if (p.variants.empty()) throw std::runtime_error("NpuGemm: no gp_k*_n*.bin in " + dir);
  {  // the vector encoder against the scalar one
    uint32_t r = 12345;
    for (int it = 0; it < 200000; ++it) {
      float v[8];
      for (float& f : v) {
        r = r * 1664525u + 1013904223u;
        const int ex = int(r >> 27) - 16;  // wide range of magnitudes in one block
        r = r * 1664525u + 1013904223u;
        f = std::ldexp(float(int32_t(r) >> 8), ex - 23);
        if ((r & 63) == 0) f = 0.f;
      }
      uint8_t a[9], b[9];
      encode8(v, a);
      encode8_ref(v, b);
      if (std::memcmp(a, b, 9)) throw std::runtime_error("NpuGemm: bfp16 encoder mismatch");
    }
  }
  // the variants differ only in their instruction streams (same cores, same fifos): one xclbin
  p.xclbin = xrt::xclbin(xclbin);
  p.dev.register_xclbin(p.xclbin);
  p.ctx = xrt::hw_context(p.dev, p.xclbin.get_uuid());
  p.kernel = xrt::kernel(p.ctx, "MLIR_AIE");
  p.bank = xrt::bo(p.dev, bank_bytes, XRT_BO_FLAGS_HOST_ONLY, p.kernel.group_id(3));
  if (!std::getenv("XE_NO_NPU_HC"))
    for (auto [f, name] : {std::pair{&p.hcd, "hcd_k32_n256"}, std::pair{&p.hcu, "hcu_k1_n8192"}}) {
      const std::string base = dir + "/" + name + suf;
      if (!std::filesystem::exists(base + ".bin")) continue;
      f->var = load_variant(base + ".bin");
      f->kernel = p.kernel;
      f->ok = true;
      p.ins_words = std::max(p.ins_words, f->var.insts.size());
    }
}

bool NpuGemm::hc_loaded() const { return p_->hcd.ok && p_->hcu.ok; }

// hcd: x [tg][q 4][ti][kb 8][sub][kt 32][mi 2][m 8], k = q*2048 + kb*256 + kt*8; o f32 [tg][q][512][256]
namespace {
constexpr size_t kHcdXCall = 4 * kXCall, kHcdOCall = size_t(4) * kTok * 256 * 4;
}

bool NpuGemm::hc_down_begin(const uint8_t* w, int n, int k, int T) {
  auto& p = *p_;
  p.hcd_T = -1;
  if (!p.hcd.ok || n != 256 || k != 8192 || T < min_tokens || !p.placed.count(w)) return false;
  auto& f = p.hcd;
  const int TG = (T + kTok - 1) / kTok;
  if (TG * kHcdXCall > f.x_cap)
    f.bo_x = xrt::bo(p.dev, TG * kHcdXCall, XRT_BO_FLAGS_HOST_ONLY, f.kernel.group_id(4)), f.x_cap = TG * kHcdXCall;
  if (TG * kHcdOCall > f.o_cap)
    f.bo_o = xrt::bo(p.dev, TG * kHcdOCall, XRT_BO_FLAGS_HOST_ONLY, f.kernel.group_id(5)), f.o_cap = TG * kHcdOCall;
  p.hcd_xb = f.bo_x.map<uint8_t*>();
  static const float zero[8192] = {};
  for (int t = T; t < TG * kTok; ++t) hc_down_row(t, zero);
  p.hcd_T = T;
  return true;
}

void NpuGemm::hc_down_row(int t, const float* x) {
  uint8_t* xb = p_->hcd_xb;
  const int tg = t / kTok, ti = t % kTok / kTT, sub = t % kTT / 16, mi = t % 16 / 8, m = t % 8;
  for (int q = 0; q < 4; ++q)
    for (int kb = 0; kb < kKB; ++kb) {
      const int e = (((tg * 4 + q) * kNT + ti) * kKB + kb) * kSubs + sub;
      uint8_t* o = xb + size_t(e) * kXElem + size_t(mi * 8 + m) * 9;
      const float* r = x + q * kKHalf + kb * 256;
      for (int kt = 0; kt < 32; ++kt) encode8(r + kt * 8, o + kt * 16 * 9);
    }
}

bool NpuGemm::hc_down(const uint8_t* w, int n, int k, const float* X, int T, float* Y) {
  auto& p = *p_;
  if (!X && p.hcd_T != T) return false;
  if (X && !hc_down_begin(w, n, k, T)) return false;
  p.hcd_T = -1;
  const auto it = p.placed.find(w);
  if (p.bank_dirty) p.bank.sync(XCL_BO_SYNC_BO_TO_DEVICE), p.bank_dirty = false;
  auto& f = p.hcd;
  const int TG = (T + kTok - 1) / kTok;
  const size_t x_call = kHcdXCall, o_call = kHcdOCall;
  auto t0 = clk::now();
  uint8_t* xb = f.bo_x.map<uint8_t*>();
  const int nel = X ? TG * 4 * kNT * kKB * kSubs : 0;
#pragma omp parallel for schedule(static)
  for (int e = 0; e < nel; ++e) {
    int r = e;
    const int sub = r % kSubs; r /= kSubs;
    const int kb = r % kKB; r /= kKB;
    const int ti = r % kNT; r /= kNT;
    const int q = r % 4; const int tg = r / 4;
    uint8_t* o = xb + size_t(e) * kXElem;
    const float zero[8] = {};
    for (int kt = 0; kt < 32; ++kt)
      for (int mi = 0; mi < 2; ++mi)
        for (int m = 0; m < 8; ++m, o += 9) {
          const int tok = tg * kTok + ti * kTT + sub * 16 + mi * 8 + m;
          encode8(tok < T ? X + size_t(tok) * k + q * kKHalf + kb * 256 + kt * 8 : zero, o);
        }
  }
  f.bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE, TG * x_call, 0);
  hc_us_encode += us_since(t0);
  t0 = clk::now();
  run_fam(p.dev, f, p.bank, it->second.offset, TG, x_call, o_call);
  hc_us_npu += us_since(t0);
  t0 = clk::now();
  f.bo_o.sync(XCL_BO_SYNC_BO_FROM_DEVICE, TG * o_call, 0);
  const float* ob = f.bo_o.map<float*>();
#pragma omp parallel for schedule(static)
  for (int t = 0; t < T; ++t) {
    const float* a = ob + (size_t(t / kTok) * 4 * kTok + t % kTok) * 256;
    const size_t pl = size_t(kTok) * 256;
    float* y = Y + size_t(t) * 256;
    for (int i = 0; i < 256; ++i) y[i] = (a[i] + a[pl + i]) + (a[2 * pl + i] + a[3 * pl + i]);
  }
  hc_us_out += us_since(t0);
  hc_calls += TG;
  return true;
}

// hcu: x [tg][ti][sub][kt 32][mi 2][m 8] (k = kt*8); o bf16 pairs [tg][512][4][1024] = [Tpad][4][1024]
const uint32_t* NpuGemm::hc_up(const uint8_t* w, int n, int k, const float* X, int T) {
  auto& p = *p_;
  if (!p.hcu.ok || n != 8192 || k != 256 || T < min_tokens) return nullptr;  // the pair layout: groups of 2048
  const auto it = p.placed.find(w);
  if (it == p.placed.end()) return nullptr;
  if (p.bank_dirty) p.bank.sync(XCL_BO_SYNC_BO_TO_DEVICE), p.bank_dirty = false;
  auto& f = p.hcu;
  const int TG = (T + kTok - 1) / kTok;
  const size_t x_call = kXCall / kKB, o_call = size_t(kTok) * 8192 * 2;
  if (TG * x_call > f.x_cap) f.bo_x = xrt::bo(p.dev, TG * x_call, XRT_BO_FLAGS_HOST_ONLY, f.kernel.group_id(4)), f.x_cap = TG * x_call;
  if (TG * o_call > f.o_cap) f.bo_o = xrt::bo(p.dev, TG * o_call, XRT_BO_FLAGS_HOST_ONLY, f.kernel.group_id(5)), f.o_cap = TG * o_call;
  auto t0 = clk::now();
  uint8_t* xb = f.bo_x.map<uint8_t*>();
  const int nel = TG * kNT * kSubs;
#pragma omp parallel for schedule(static)
  for (int e = 0; e < nel; ++e) {
    const int sub = e % kSubs, ti = e / kSubs % kNT, tg = e / kSubs / kNT;
    uint8_t* o = xb + size_t(e) * kXElem;
    const float zero[8] = {};
    for (int kt = 0; kt < 32; ++kt)
      for (int mi = 0; mi < 2; ++mi)
        for (int m = 0; m < 8; ++m, o += 9) {
          const int tok = tg * kTok + ti * kTT + sub * 16 + mi * 8 + m;
          encode8(tok < T ? X + size_t(tok) * k + kt * 8 : zero, o);
        }
  }
  f.bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE, TG * x_call, 0);
  hc_us_encode += us_since(t0);
  t0 = clk::now();
  run_fam(p.dev, f, p.bank, it->second.offset, TG, x_call, o_call);
  hc_us_npu += us_since(t0);
  t0 = clk::now();
  f.bo_o.sync(XCL_BO_SYNC_BO_FROM_DEVICE, size_t(T) * 8192 * 2, 0);
  hc_us_out += us_since(t0);
  hc_calls += TG;
  return f.bo_o.map<const uint32_t*>();
}

NpuGemm::~NpuGemm() = default;

bool NpuGemm::supports(int n, int k) const {
  if ((n == 256 && k == 8192 && p_->hcd.ok) || (n == 8192 && k == 256 && p_->hcu.ok)) return true;
  return n % kRows == 0 && k % kKHalf == 0 && k / kKHalf <= 2 && p_->variants.count({k / 256, n});
}

const uint8_t* NpuGemm::place(const uint8_t* w, int n, int k) {
  auto& p = *p_;
  if (!supports(n, k) || q4nx_group(w) != group_) return w;
  const size_t bytes = q4nx_bytes(n, k, group_);
  const size_t off = (used_ + 4095) & ~size_t(4095);
  if (off + bytes > p.bank.size()) return w;  // no room: stays on the CPU
  uint8_t* dst = p.bank.map<uint8_t*>() + off;
  std::memcpy(dst, w, bytes);
  // the source (a mapped file) is not read again: take its pages out of the working set
  ::VirtualUnlock(const_cast<uint8_t*>(w), bytes);
  used_ = off + bytes;
  p.placed[dst] = {off, n, k};
  if (group_ != 32) q4nx_register(dst, bytes, group_);
  p.bank_dirty = true;
  return dst;
}

bool NpuGemm::start(const Job* jobs, int count, int k, const float* X, int T) {
  auto& p = *p_;
  if (T < min_tokens || count < 1 || !p.pending.empty()) return false;
  for (int j = 0; j < count; ++j) {
    const auto it = p.placed.find(jobs[j].w);
    if (it == p.placed.end() || it->second.n != jobs[j].n || it->second.k != k) return false;
    if (!p.variants.count({k / 256, jobs[j].n})) return false;  // the hc pair: hc_down / hc_up
  }
  if (p.bank_dirty) {
    p.bank.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    p.bank_dirty = false;
  }
  const int KH = k / kKHalf, TG = (T + kTok - 1) / kTok, Tpad = TG * kTok;
  size_t o_floats = 0;
  for (int j = 0; j < count; ++j) o_floats += size_t(KH) * Tpad * jobs[j].n;
  const size_t x_bytes = size_t(KH) * TG * kXCall, o_bytes = o_floats * 4;
  if (x_bytes > p.x_cap) p.bo_x = xrt::bo(p.dev, x_bytes, XRT_BO_FLAGS_HOST_ONLY, p.kernel.group_id(4)), p.x_cap = x_bytes;
  if (o_bytes > p.o_cap) p.bo_o = xrt::bo(p.dev, o_bytes, XRT_BO_FLAGS_HOST_ONLY, p.kernel.group_id(5)), p.o_cap = o_bytes;

  // x: [kh][tg][ti][kb][sub][kt 32][mi 2][m 8] blocks of 8 k; token tg*512 + ti*128 + sub*16 + mi*8 + m
  // (kernel q4nx_gp.cc: the two token tiles of a kt adjacent, read as one stream)
  auto t0 = clk::now();
  uint8_t* xb = p.bo_x.map<uint8_t*>();
  const int nel = KH * TG * kNT * kKB * kSubs;
#pragma omp parallel for schedule(static)
  for (int e = 0; e < nel; ++e) {
    int r = e;
    const int sub = r % kSubs; r /= kSubs;
    const int kb = r % kKB; r /= kKB;
    const int ti = r % kNT; r /= kNT;
    const int tg = r % TG; const int kh = r / TG;
    uint8_t* o = xb + size_t(e) * kXElem;
    const float zero[8] = {};
    for (int kt = 0; kt < 32; ++kt)
      for (int mi = 0; mi < 2; ++mi)
        for (int m = 0; m < 8; ++m, o += 9) {
          const int tok = tg * kTok + ti * kTT + sub * 16 + mi * 8 + m;
          const int kk = kh * kKHalf + kb * 256 + kt * 8;
          encode8(tok < T ? X + size_t(tok) * k + kk : zero, o);
        }
  }
  p.bo_x.sync(XCL_BO_SYNC_BO_TO_DEVICE, x_bytes, 0);
  us_encode += us_since(t0);

  t0 = clk::now();
  int c = 0;
  size_t o_off = 0;
  for (int j = 0; j < count; ++j) {
    const int n = jobs[j].n, RG = n / kRows;
    const auto& var = p.variants.at({k / 256, n});
    const size_t woff = p.placed.at(jobs[j].w).offset;
    while (int(p.slots.size()) < c + KH * TG * RG) {
      Impl::Slot s;
      s.ins = xrt::bo(p.dev, p.ins_words * 4, XCL_BO_FLAGS_CACHEABLE, p.kernel.group_id(1));
      s.run = xrt::run(p.kernel);
      p.slots.push_back(std::move(s));
    }
    for (int kh = 0; kh < KH; ++kh)
      for (int tg = 0; tg < TG; ++tg)
        for (int rg = 0; rg < RG; ++rg, ++c) {
          auto& s = p.slots[c];
          uint32_t* ins = s.ins.map<uint32_t*>();
          std::memcpy(ins, var.insts.data(), var.insts.size() * 4);
          const uint64_t base[3] = {
              woff + (size_t(rg) * 32 * (k / 256) + size_t(kh) * kKB) * q4nx_block_bytes(group_),
              (size_t(kh) * TG + tg) * kXCall,
              (o_off + size_t(kh) * Tpad * n + size_t(tg) * kTok * n + size_t(rg) * kRows) * 4,
          };
          for (const auto& pt : var.patches) {
            const uint64_t v = pt.plus + base[pt.arg];
            ins[pt.word] = uint32_t(v);
            ins[pt.word + 1] = uint32_t(v >> 32);
          }
          s.ins.sync(XCL_BO_SYNC_BO_TO_DEVICE);
          s.run.set_arg(0, 3u);
          s.run.set_arg(1, s.ins);
          s.run.set_arg(2, uint32_t(var.insts.size()));
          s.run.set_arg(3, p.bank);
          s.run.set_arg(4, p.bo_x);
          s.run.set_arg(5, p.bo_o);
          s.run.start();
        }
    p.pending.push_back({jobs[j], o_off, KH});
    o_off += size_t(KH) * Tpad * n;
  }
  p.ncalls = c, p.T = T, p.Tpad = Tpad, p.o_bytes = o_bytes;
  t_start_ = clk::now();
  us_submit += us_since(t0);
  return true;
}

void NpuGemm::wait() {
  auto& p = *p_;
  if (p.pending.empty()) return;
  auto t0 = clk::now();
  for (int i = 0; i < p.ncalls; ++i)
    if (p.slots[i].run.wait(std::chrono::milliseconds(10000)) != ERT_CMD_STATE_COMPLETED)
      throw std::runtime_error("NpuGemm: NPU call failed or timed out");
  us_wait += us_since(t0);
  us_npu += us_since(t_start_);
  t0 = clk::now();
  p.bo_o.sync(XCL_BO_SYNC_BO_FROM_DEVICE, p.o_bytes, 0);
  const float* o = p.bo_o.map<float*>();
  for (const auto& pd : p.pending) {
    const int n = pd.job.n;
    const float* a0 = o + pd.o_off;
    const size_t plane = size_t(p.Tpad) * n;
#pragma omp parallel for schedule(static)
    for (int t = 0; t < p.T; ++t) {
      const float* a = a0 + size_t(t) * n;
      float* y = pd.job.y + size_t(t) * n;
      if (pd.KH == 1) {
        std::memcpy(y, a, size_t(n) * 4);
      } else {
        const float* b = a + plane;
        for (int i = 0; i < n; ++i) y[i] = a[i] + b[i];
      }
    }
  }
  us_out += us_since(t0);
  calls += p.ncalls;
  gemms += int(p.pending.size());
  p.pending.clear();
}

}  // namespace xe
