#include "runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <windows.h>

#include "gpu/igpu_gemv.h"
#include "gpu/igpu_qsa.h"
#include "model/expert_store.h"
#ifdef XE_HAVE_NPU
#include "npu/npu_experts.h"
#include "npu/npu_gemm.h"
#endif

namespace xe {

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
bool env_set(const char* name) { return std::getenv(name) != nullptr; }

constexpr int kExpertsPerLayer = 256;
constexpr int kMaxSlotFreq = 4;     // GCLOCK: frequently used experts stay longer
constexpr int kDefaultPins = 4000;  // experts never evicted
constexpr int kStreamingSlots = 512;  // slots left unpinned for the layers being read

#ifdef XE_HAVE_NPU
// Expert slots that fit next to a context of max_ctx tokens. Two limits:
//  - the NPU takes 3 weight buffers of under 4 GB each (NpuFfn);
//  - NPU buffers and iGPU buffers (K/V caches, indexer) share the iGPU's memory budget. Past it
//    the iGPU device resets and the output is garbage (docs/performance.md, "Memory").
// The budget terms are measured: 1.3 GB for the NPU's other buffers and a margin, 0.5 GB plus
// 11.9 KB per context token on the iGPU, 0.2 GB for the iGPU lm_head.
int max_expert_slots(const AppOptions& o, size_t expert_bytes) {
  const size_t buffer = (size_t(4) << 30) - (size_t(64) << 10);
  int slots = 3 * int(buffer / expert_bytes);
  const double budget = env_set("XE_NO_IGPU") ? 0 : IgpuQsa::shared_budget();
  if (budget > 0) {
    const bool igpu_lm_head = !env_set("XE_NO_IGPU") && !o.model.exact && !o.model.mtp;
    const double igpu = 0.5e9 + 11.9e3 * double(o.model.max_ctx) + (igpu_lm_head ? 0.2e9 : 0);
    slots = std::max(1000, std::min(slots, int((budget - 1.3e9 - igpu) / double(expert_bytes))));
  }
  return slots;
}
#endif

}  // namespace

// Members are destroyed in reverse order: the devices go before the model that points to them.
struct Runtime::Impl {
  Qwen4Model model;
  ExpertStore* store = nullptr;  // the NPU's expert cache; null: experts read from the mapped file
#ifdef XE_HAVE_NPU
  std::unique_ptr<NpuExperts> npu;
  std::unique_ptr<NpuGemm> npu_gemm;
#endif
  std::unique_ptr<IgpuGemv> igpu_lm_head;

  Impl(const AppOptions& o) : model(o.model_dir, o.model) {}

  void start_npu(const AppOptions& o);
  void start_igpu(const AppOptions& o);
  void pin_experts(const AppOptions& o);
};

void Runtime::Impl::start_npu(const AppOptions& o) {
#ifdef XE_HAVE_NPU
  namespace fs = std::filesystem;
  const size_t expert_bytes = model.expert_bytes();
  const int group = model.expert_group();
  // designs built for q4nx groups of 64 carry the suffix _g64
  const std::string suffix = group == 64 ? "_g64" : "";
  const std::string dir = o.npu_dir + "/";

  // decode: ffnx<N> (one input per column, a verify pass in one call) if built, else ffn<N>
  std::string base = dir + "ffnx" + std::to_string(o.npu_cols) + suffix;
  if (!fs::exists(base + ".xclbin") || env_set("XE_NPU_ONE_X")) base = dir + "ffn" + std::to_string(o.npu_cols) + suffix;

  const int fit = max_expert_slots(o, expert_bytes);
  int slots = o.npu_slots > 0 ? o.npu_slots : fit;
  if (slots > fit) {
    std::printf("--npu-slots %d: %d fit next to a context of %d tokens\n", slots, fit, o.model.max_ctx);
    slots = fit;
  }
  npu = std::make_unique<NpuExperts>(base + ".xclbin", base + ".bin", slots, o.model_dir + "/experts.bin", model.layers(),
                                     kExpertsPerLayer, group);
  std::printf("NPU design: %s (%s)\n", base.c_str(), npu->per_column_x() ? "x per column" : "one x");

  // MoE prefill: ep8 (expert_pf2.py, 64 tokens a call), else pf8 (expert_pf.py, 32 tokens)
  if (!env_set("XE_NO_NPU_PREFILL")) {
    const std::string ep = dir + "ep8" + suffix, pf = dir + "pf8" + suffix;
    if (fs::exists(ep + ".xclbin") && !env_set("XE_PF1"))
      npu->ffn().load_prefill(ep + ".xclbin", ep + ".bin", 64, 2);
    else if (fs::exists(pf + ".xclbin"))
      npu->ffn().load_prefill(pf + ".xclbin", pf + ".bin", 32, 1);
    if (npu->ffn().pf_tm())
      std::printf("NPU prefill design: %s (%d experts x %d tokens)\n", npu->ffn().pf_bfp16() ? ep.c_str() : pf.c_str(),
                  npu->ffn().pf_cols(), npu->ffn().pf_tm());
  }
  model.set_offload(npu.get());

  // dense GDN / QSA projections of prefill (gemm_pf.py)
  const std::string dense_suffix = model.dense_group() == 64 ? "_g64" : "";
  if (fs::exists(dir + "gp_k8_n8192" + dense_suffix + ".bin") && !env_set("XE_NO_NPU_GEMM")) {
    npu_gemm = std::make_unique<NpuGemm>(o.npu_dir, model.dense_bytes(), model.dense_group());
    model.set_dense_offload(npu_gemm.get());
    std::printf("NPU dense projections: %.0f MB of weights\n", npu_gemm->placed_bytes() / 1e6);
  }

  store = &npu->store();
  std::printf("expert store: %d slots (%.1f GB), NPU\n", slots, slots * double(expert_bytes) / 1e9);
  model.set_expert_source(store);
  store->set_max_freq(kMaxSlotFreq);
#else
  if (!o.npu_dir.empty()) throw std::runtime_error("built without XRT: --npu is unavailable");
#endif
}

void Runtime::Impl::start_igpu(const AppOptions& o) {
  if (env_set("XE_NO_IGPU") || o.model.exact) return;
  // lm_head of decode and of the last prompt position
  try {
    const auto t0 = Clock::now();
    igpu_lm_head = std::make_unique<IgpuGemv>(model.lm_head_weights(), model.vocab(), model.hidden());
    // the mapped copy is no longer read: drop its pages from the working set
    const size_t bytes = size_t(model.vocab()) / 32 * (model.hidden() / 256) * 5120;
    VirtualUnlock(const_cast<uint8_t*>(model.lm_head_weights()), bytes);
    model.set_lm_head_gpu(igpu_lm_head.get());
    std::printf("lm_head on the iGPU (%s), set up in %.2f s\n", igpu_lm_head->adapter(), seconds_since(t0));
  } catch (const std::exception& e) {
    std::printf("iGPU lm_head unavailable (%s): CPU\n", e.what());
  }
  // GDN recurrence of prompt chunks
  if (!env_set("XE_NO_IGPU_GDN")) {
    try {
      if (const char* adapter = model.enable_gdn_gpu()) std::printf("GDN chunk recurrence on the iGPU (%s)\n", adapter);
    } catch (const std::exception& e) {
      std::printf("iGPU GDN unavailable (%s): CPU\n", e.what());
    }
  }
  // QSA attention of prompt chunks; the K/V caches move to iGPU-visible memory
  if (!env_set("XE_NO_IGPU_QSA")) {
    try {
      if (const char* adapter = model.enable_qsa_gpu())
        std::printf("QSA prefill attention on the iGPU (%s)%s\n", adapter,
                    env_set("XE_GPU_MEM") ? model.qsa_gpu()->memory().c_str() : "");
    } catch (const std::exception& e) {
      std::printf("iGPU QSA unavailable (%s): CPU\n", e.what());
    }
  }
}

// "Sticky" experts: the most used ones (int32 keys layer * 256 + expert, most used first, from
// XE_PIN or <npu dir>/experts_pin.i32) are loaded at start and never evicted.
void Runtime::Impl::pin_experts(const AppOptions& o) {
  std::string file = std::getenv("XE_PIN") ? std::getenv("XE_PIN")
                     : o.npu_dir.empty()   ? ""
                                           : o.npu_dir + "/experts_pin.i32";
  if (!store || file.empty() || file == "none" || !std::filesystem::exists(file)) return;

  std::ifstream f(file, std::ios::binary);
  const std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  std::vector<int32_t> keys(raw.size() / 4);
  std::memcpy(keys.data(), raw.data(), keys.size() * 4);

  int n = std::min<int>(int(keys.size()), std::getenv("XE_PIN_N") ? std::atoi(std::getenv("XE_PIN_N")) : kDefaultPins);
  n = std::min(n, store->slots() - kStreamingSlots);
  store->set_sticky(keys.data(), n);
  std::printf("sticky experts: %d of %s\n", n, file.c_str());
  if (!env_set("XE_NO_PRELOAD")) {
    const auto t0 = Clock::now();
    store->preload_sticky();
    std::printf("preloaded in %.1f s\n", seconds_since(t0));
  }
}

Runtime::Runtime(const AppOptions& o) {
  const auto t0 = Clock::now();
  p_ = std::make_unique<Impl>(o);
  std::printf("loaded %s: %d layers, vocab %d, %.1f s\n", o.model_dir.c_str(), p_->model.layers(), p_->model.vocab(),
              seconds_since(t0));
  if (!o.npu_dir.empty()) p_->start_npu(o);
  p_->model.set_prefetch(o.prefetch, o.prefetch_k);
  p_->start_igpu(o);
  p_->pin_experts(o);
}

Runtime::~Runtime() {
  const ExpertStore* s = p_->store;
  if (!s || !(s->stats.hits + s->stats.misses)) return;
  const auto& t = s->stats;
  std::printf("expert store: hits %lld misses %lld (hit rate %.1f%%), read %.2f GB, waited %.0f ms; prefetched %lld, "
              "used %lld (%lld late)\n",
              t.hits, t.misses, 100.0 * t.hits / (t.hits + t.misses), t.bytes / 1e9, t.wait_us / 1e3, t.prefetched,
              t.pf_hits, t.pf_late);
}

Qwen4Model& Runtime::model() { return p_->model; }

}  // namespace xe
