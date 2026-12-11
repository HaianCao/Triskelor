// npu_experts.cpp - see npu_experts.h.
#include "npu/npu_experts.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "kernels_cpu/q4nx_gemv.h"

#include <windows.h>

namespace xe {

NpuExperts::NpuExperts(const std::string& xclbin, const std::string& insts, int slots, const std::string& experts_bin,
                       int layers, int experts_per_layer, int group)
    : npu_(std::make_unique<NpuFfn>(xclbin, insts, slots, group)), group_(group) {
  ExpertStore::Slots s;
  s.count = slots;
  NpuFfn* n = npu_.get();
  s.ptr = [n](int i) { return n->slot(i); };
  s.flush = [n](int i) { n->flush(i); };
  store_ = std::make_unique<ExpertStore>(experts_bin, layers, experts_per_layer, npu_->expert_bytes(), std::move(s));
  epl_ = experts_per_layer;
}

void NpuExperts::prepare(int layer, const int* ids, int n, const uint8_t** ptrs, bool* ready) {
  if (n < npu_->cols() || n > 64) throw std::runtime_error("NpuExperts: fewer experts than NPU columns");
  n_ = n, layer_ = layer;
  for (int i = 0; i < n; ++i) ids_[i] = ids[i];
  store_->acquire_nowait(layer, ids, n, sl_, ptrs, ready_);  // one batch: the CPU's cannot evict the NPU's
  for (int i = 0; i < n; ++i) ready[i] = ready_[i], order_[i] = i;
}

void NpuExperts::start(const int* order, const float* x) {
  int sl[64];
  for (int i = 0; i < n_; ++i) order_[i] = order[i];
  for (int j = 0; j < npu_->cols(); ++j) {
    sl[j] = sl_[order_[j]];
    if (!ready_[order_[j]]) store_->wait_slot(sl[j]);
  }
  npu_->start(sl, x);
}

void NpuExperts::start_cols(const int* idx, const float* const* xs) {
  int sl[NpuFfn::kMaxCols];
  for (int j = 0; j < npu_->cols(); ++j) {
    sl[j] = sl_[idx[j]];
    if (!ready_[idx[j]]) store_->wait_slot(sl[j]);
  }
  npu_->start(sl, xs);
}

void NpuExperts::wait_prepared(int i) { store_->wait_slot(sl_[i]); }

void NpuExperts::prefill(int layer, const int* tile_expert, const int* tile_row0, const int* tile_n, int ntiles,
                         const void* const* row_x, float* out, std::atomic<bool>* acquired) {
  const auto t0 = std::chrono::steady_clock::now();
  const int C = npu_->pf_cols(), H = NpuFfn::kHidden;
  // slots of the tiles' experts (resident: the caller acquired them)
  std::vector<int> ids, slot_of(epl_, -1);
  for (int t = 0; t < ntiles; ++t)
    if (slot_of[tile_expert[t]] == -1) slot_of[tile_expert[t]] = -2, ids.push_back(tile_expert[t]);
  std::vector<int> sl(ids.size());
  std::vector<const uint8_t*> ptrs(ids.size());
  store_->acquire(layer, ids.data(), int(ids.size()), sl.data(), ptrs.data());
  if (acquired) acquired->store(true);
  for (size_t i = 0; i < ids.size(); ++i) slot_of[ids[i]] = sl[i];
  const int nb = (ntiles + C - 1) / C;
  int batch_t0[2] = {0, 0};
  for (int c = 0; c <= nb; ++c) {
    if (c < nb) {  // fill and start batch c while batch c-1 runs
      int slots[NpuFfn::kMaxCols], n[NpuFfn::kMaxCols];
      const void* const* rows[NpuFfn::kMaxCols];
      const int first = c * C;
      for (int j = 0; j < C; ++j) {
        const int t = std::min(first + j, ntiles - 1);
        slots[j] = slot_of[tile_expert[t]];
        n[j] = first + j < ntiles ? tile_n[t] : 0;
        rows[j] = row_x + tile_row0[t];
      }
      batch_t0[c % 2] = first;
      const auto ts = std::chrono::steady_clock::now();
      npu_->pf_start(c % 2, slots, rows, n);
      pf_start_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count();
      ++pf_calls;
    }
    if (c >= 1) {
      const int b = (c - 1) % 2, first = batch_t0[b];
      const auto tw = std::chrono::steady_clock::now();
      npu_->pf_wait(b);
      const auto tc = std::chrono::steady_clock::now();
      pf_wait_us += std::chrono::duration<double, std::micro>(tc - tw).count();
      for (int j = 0; j < C && first + j < ntiles; ++j) {
        const int t = first + j;
        float* o = out + size_t(tile_row0[t]) * H;
        if (npu_->pf_bfp16()) {  // bf16 -> f32
          const uint16_t* y = npu_->pf_y16(b, j);
          const size_t n = size_t(tile_n[t]) * H;
          for (size_t i = 0; i < n; i += 16)
            _mm512_storeu_ps(o + i, _mm512_castsi512_ps(_mm512_slli_epi32(
                                        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i))), 16)));
        } else {
          std::memcpy(o, npu_->pf_y(b, j), size_t(tile_n[t]) * H * 4);
        }
      }
      pf_copy_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tc).count();
    }
  }
  pf_tiles += ntiles;
  pf_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void NpuExperts::wait_expert(int i) {
  store_->wait_slot(sl_[order_[i]]);
}

void NpuExperts::wait(float* y) {
  npu_->wait(y);
  call_us += npu_->last_call_us;
  ++calls;
}

}  // namespace xe
