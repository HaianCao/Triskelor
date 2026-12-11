// moe.cpp - see moe.h.
//
// Decode runs the 8 routed experts and the shared expert (9 "slots") together: one parallel
// region for all gate/up GEMVs (9 x 2 x 16 output blocks), then one for all down GEMVs
// (9 x 64 output blocks), so threads never wait on a single small matrix.
#include "moe.h"

#include "../kernels_cpu/vmath.h"

#include "npu/bfp16.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

namespace xe {

namespace {
using clk = std::chrono::steady_clock;
double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
// h[i] = silu(g[i]) * u[i], vectorized. Every path (decode, verify, prefill) uses this one, so a
// token's expert output does not depend on how many tokens are in the call.
inline void silu_mul(const float* g, const float* u, int n, float* o) {
  int i = 0;
  for (; i + 16 <= n; i += 16) _mm512_storeu_ps(o + i, _mm512_mul_ps(silu512(_mm512_loadu_ps(g + i)), _mm512_loadu_ps(u + i)));
  for (; i < n; ++i) o[i] = silu(g[i]) * u[i];
}
// h[r][i] = silu(gu[r][i]) * gu[r][n + i] for rows of gu [rows][2n], in parallel
void silu_mul_rows(const float* gu, int rows, int n, float* h, int threads) {
#pragma omp parallel for num_threads(threads) schedule(static)
  for (int r = 0; r < rows; ++r) silu_mul(gu + size_t(r) * 2 * n, gu + size_t(r) * 2 * n + n, n, h + size_t(r) * n);
}
constexpr int kGateUpChunk = 4;  // output blocks per work item (gate/up: K = 2048, 8 k-blocks each)
constexpr int kDownChunk = 8;    // (down: K = 512, 2 k-blocks each)

// One long-lived helper thread. Windows cancels a thread's pending overlapped reads when the
// thread exits, so reads issued off the main thread must come from a thread that stays.
class Helper {
 public:
  Helper() : t_([this] { loop(); }) {}
  ~Helper() {
    {
      std::lock_guard<std::mutex> l(m_);
      stop_ = true;
    }
    cv_.notify_all();
    t_.join();
  }
  std::future<void> post(std::function<void()> f) {
    std::packaged_task<void()> task(std::move(f));
    auto fut = task.get_future();
    {
      std::lock_guard<std::mutex> l(m_);
      q_.push_back(std::move(task));
    }
    cv_.notify_one();
    return fut;
  }

 private:
  void loop() {
    for (;;) {
      std::packaged_task<void()> task;
      {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return stop_ || !q_.empty(); });
        if (q_.empty()) return;
        task = std::move(q_.front());
        q_.pop_front();
      }
      task();
    }
  }
  std::mutex m_;
  std::condition_variable cv_;
  std::deque<std::packaged_task<void()>> q_;
  bool stop_ = false;
  std::thread t_;
};
Helper& helper() {
  static Helper h;
  return h;
}
}  // namespace

MoeLayer::MoeLayer(const MoeDims& d, const MoeWeights& w, ExpertSource* src, int layer, int threads)
    : d_(d),
      w_(w),
      src_(src),
      layer_(layer),
      threads_(threads > 0 ? threads : omp_get_max_threads()),
      logits_(d.experts),
      ids_(d.topk),
      order_(d.experts),
      tw_(d.topk),
      xq_(d.hidden) {
  const int slots = d.topk + 1, imax = std::max(d.inter, d.shared_inter);
  gu_.resize(size_t(slots) * 2 * imax);
  h_.resize(size_t(slots) * imax);
  down_.resize(size_t(slots) * d.hidden);
  for (int s = 0; s < slots; ++s) hq_.push_back(std::make_unique<Q8Buf>(imax));
}

void MoeLayer::route(const float* x) {
  const int E = d_.experts, K = d_.topk;
  const int rchunk = 32;
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int r = 0; r < E; r += rchunk)
    bf16_gemv(w_.router + size_t(r) * d_.hidden, std::min(rchunk, E - r), d_.hidden, x, logits_.data() + r);
  const float mx = *std::max_element(logits_.begin(), logits_.end());
  float sum = 0.f;
  for (int e = 0; e < E; ++e) sum += (logits_[e] = std::exp(logits_[e] - mx));
  for (int e = 0; e < E; ++e) logits_[e] /= sum;  // probabilities
  std::iota(order_.begin(), order_.end(), 0);
  std::partial_sort(order_.begin(), order_.begin() + K, order_.end(), [&](int a, int b) {
    return logits_[a] > logits_[b] || (logits_[a] == logits_[b] && a < b);
  });
  float s = 0.f;
  for (int i = 0; i < K; ++i) ids_[i] = order_[i], tw_[i] = logits_[order_[i]], s += tw_[i];
  if (d_.norm_topk)
    for (int i = 0; i < K; ++i) tw_[i] /= s;
}

void MoeLayer::rank(const float* x, int n, int* out) {
  const int E = d_.experts, rchunk = 32;
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int r = 0; r < E; r += rchunk)
    bf16_gemv(w_.router + size_t(r) * d_.hidden, std::min(rchunk, E - r), d_.hidden, x, logits_.data() + r);
  std::iota(order_.begin(), order_.end(), 0);
  std::partial_sort(order_.begin(), order_.begin() + n, order_.end(), [&](int a, int b) {
    return logits_[a] > logits_[b] || (logits_[a] == logits_[b] && a < b);
  });
  std::copy(order_.begin(), order_.begin() + n, out);
}

void MoeLayer::prefetch_for_next(const float* x) {
  if (!prefetch_next || !next) return;
  auto t0 = clk::now();
  // the next layer's router on this layer's input; more than top-K: read its k best
  if (prefetch_k > d_.topk) {
    next->guess_.resize(prefetch_k);
    next->rank(x, prefetch_k, next->guess_.data());
  } else {
    next->route(x);
    next->guess_ = next->ids_;
  }
  src_->prefetch_hint(next->layer_, next->guess_.data(), std::min(prefetch_k, int(next->guess_.size())));
  timing.fetch += us_since(t0);
}

// Prefill read-ahead and the split of an expert's rows between the NPU and the CPU
// (measured choices, docs/performance.md).
constexpr double kReadAllPairs = 4.0;  // read all of the next layer's experts when T * topk >= this * experts
constexpr int kGuessTopK = 6;          // else the union of its router's top-k per token
constexpr int kCpuRows = 20;           // an expert's last rows run on the CPU when at most this many

void MoeLayer::decode(const float* x, float* y) {
  const int H = d_.hidden, K = d_.topk, slots = K + 1;
  const int imax = std::max(d_.inter, d_.shared_inter);

  auto t0 = clk::now();
  route(x);
  if (!guess_.empty()) {
    for (int a : ids_)
      for (int b : guess_) predicted_right += a == b;
    predicted += K;
    guess_.clear();
  }
  float shared_w = 0.f;
  for (int i = 0; i < H; ++i) shared_w += bf16_to_f32(w_.sh_gate_w[i]) * x[i];
  shared_w = 1.f / (1.f + std::exp(-shared_w));
  timing.router += us_since(t0);
  // offload: experts [0, s0) run there, the rest and the shared expert (slot K) on the CPU.
  // prepare() pins all 8 and starts reading the missing ones without waiting; the resident
  // ones are moved to the front (the NPU's share), and the CPU computes its resident ones and
  // the shared expert before it waits for the missing ones.
  const bool off = offload && !exact_gemv;
  const uint8_t* blobs[16] = {};
  bool ready[16];
  int s0 = 0;
  std::vector<int> cpu_now, cpu_later;  // CPU slots: ready now, after their reads
  if (off) {
    int idx[16];
    offload->prepare(layer_, ids_.data(), K, blobs, ready);
    std::iota(idx, idx + K, 0);
    std::stable_partition(idx, idx + K, [&](int i) { return ready[i]; });
    int ids2[16];
    float tw2[16];
    const uint8_t* b2[16];
    bool r2[16];
    for (int i = 0; i < K; ++i) ids2[i] = ids_[idx[i]], tw2[i] = tw_[idx[i]], b2[i] = blobs[idx[i]], r2[i] = ready[idx[i]];
    for (int i = 0; i < K; ++i) ids_[i] = ids2[i], tw_[i] = tw2[i], blobs[i] = b2[i], ready[i] = r2[i];
    s0 = std::min(offload->capacity(), K);
    offload->start(idx, x);  // waits only for those of its share that are still being read
    prefetch_for_next(x);  // right after routing: the reads get the longest lead
    for (int i = s0; i < K; ++i) (ready[i] ? cpu_now : cpu_later).push_back(i);
  } else {
    src_->acquire(layer_, ids_.data(), K, blobs);
    for (int i = 0; i < K; ++i) cpu_now.push_back(i);
  }
  cpu_now.push_back(K);  // shared

  t0 = clk::now();
  const uint8_t* gate[16];
  const uint8_t* up[16];
  const uint8_t* down[16];
  int inter[16], grp[16];
  float wgt[16];
  for (int s = 0; s < K; ++s) {
    const uint8_t* blob = blobs[s];
    gate[s] = blob, up[s] = blob + d_.gate_bytes(), down[s] = blob + 2 * d_.gate_bytes();
    inter[s] = d_.inter, wgt[s] = tw_[s], grp[s] = d_.group;
  }
  if (!off) prefetch_for_next(x);
  gate[K] = w_.sh_gate, up[K] = w_.sh_up, down[K] = w_.sh_down, inter[K] = d_.shared_inter, wgt[K] = shared_w, grp[K] = 0;
  timing.fetch += us_since(t0);

  if (exact_gemv) {
    t0 = clk::now();
    for (int s = 0; s < slots; ++s) {
      q4nx_gemv_ref(gate[s], inter[s], H, x, gu_.data() + size_t(s) * 2 * imax, grp[s]);
      q4nx_gemv_ref(up[s], inter[s], H, x, gu_.data() + size_t(s) * 2 * imax + imax, grp[s]);
      float* h = h_.data() + size_t(s) * imax;
      const float* g = gu_.data() + size_t(s) * 2 * imax;
      for (int i = 0; i < inter[s]; ++i) h[i] = silu(g[i]) * g[imax + i];
      q4nx_gemv_ref(down[s], H, inter[s], h, down_.data() + size_t(s) * H, grp[s]);
    }
    timing.gate_up += us_since(t0);
  } else {
    quantize_q8(x, xq_.vec());
    // phase 0: the CPU's ready experts and the shared one; phase 1: its missing ones, after
    // their reads (the next layer's prefetch is issued in between)
    for (int phase = 0; phase < 2; ++phase) {
      const std::vector<int>& list = phase ? cpu_later : cpu_now;
      if (phase == 1) {
        if (list.empty()) continue;
        t0 = clk::now();
        for (int s : list) offload->wait_expert(s);
        timing.offload_wait += us_since(t0);
      }
      if (list.empty()) continue;
      auto t1 = clk::now();
      const int n = int(list.size());
      const int per = imax / kQ4M / kGateUpChunk;  // work items per matrix (inter = imax here)
      const int items = n * 2 * per;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 2)
      for (int it = 0; it < items; ++it) {
        const int s = list[it / (2 * per)], m = (it / per) % 2, c = it % per;
        const int nb0 = c * kGateUpChunk, nb1 = std::min(inter[s] / kQ4M, nb0 + kGateUpChunk);
        if (nb0 < nb1)
          q4nx_gemv_blocks(m ? up[s] : gate[s], H, xq_.vec(), gu_.data() + size_t(s) * 2 * imax + m * imax, nb0, nb1,
                           grp[s]);
      }
      for (int s : list) {
        const float* g = gu_.data() + size_t(s) * 2 * imax;
        float* h = h_.data() + size_t(s) * imax;
        silu_mul(g, g + imax, inter[s], h);
        Q8Vec& q = hq_[s]->vec();
        q.k = inter[s];
        quantize_q8(h, q);
      }
      timing.gate_up += us_since(t1);
      t1 = clk::now();
      const int perd = H / kQ4M / kDownChunk;
      const int itemsd = n * perd;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 2)
      for (int it = 0; it < itemsd; ++it) {
        const int s = list[it / perd], c = it % perd;
        q4nx_gemv_blocks(down[s], inter[s], hq_[s]->vec(), down_.data() + size_t(s) * H, c * kDownChunk, (c + 1) * kDownChunk,
                         grp[s]);
      }
      timing.down += us_since(t1);
    }
  }
  if (off) {
    t0 = clk::now();
    offload->wait(down_.data());
    timing.offload_wait += us_since(t0);
  }

  // weighted sum
  t0 = clk::now();
  for (int i = 0; i < H; ++i) {
    float acc = 0.f;
    for (int s = 0; s < slots; ++s) acc += wgt[s] * down_[size_t(s) * H + i];
    y[i] = acc;
  }
  timing.combine += us_since(t0);
  timing.tokens++;
}

// Speculative verify (T = 2..4 tokens): the union of the tokens' experts is prepared once, the
// NPU gets cols (expert, token) pairs in one call (resident experts used by a single token
// first: an expert used by several tokens is cheaper on the CPU, which reads its weights once
// for all of them), the CPU the rest grouped by expert, plus the shared expert for all T.
void MoeLayer::forward_offload(const float* x, int T, float* y) {
  const int H = d_.hidden, K = d_.topk, I = d_.inter, Is = d_.shared_inter;
  auto t0 = clk::now();
  guess_.clear();  // prediction statistics: decode only
  int ids[4 * 16], pu[4 * 16];  // per pair (t * K + s): expert id, index in the union
  float tw[4 * 16], sw[4];
  int U[64], nu = 0;
  for (int t = 0; t < T; ++t) {
    const float* xt = x + size_t(t) * H;
    route(xt);
    for (int s = 0; s < K; ++s) {
      const int p = t * K + s, e = ids_[s];
      ids[p] = e, tw[p] = tw_[s];
      int u = 0;
      while (u < nu && U[u] != e) ++u;
      if (u == nu) U[nu++] = e;
      pu[p] = u;
    }
    float g = 0.f;
    for (int i = 0; i < H; ++i) g += bf16_to_f32(w_.sh_gate_w[i]) * xt[i];
    sw[t] = 1.f / (1.f + std::exp(-g));
  }
  int users[64] = {};
  for (int p = 0; p < T * K; ++p) users[pu[p]]++;
  timing.router += us_since(t0);

  t0 = clk::now();
  const uint8_t* blobs[64];
  bool ready[64];
  offload->prepare(layer_, U, nu, blobs, ready);
  // NPU pairs: resident first, then single-user first
  const int P = T * K, cols = std::min(offload->capacity(), P);
  int pord[64];
  std::iota(pord, pord + P, 0);
  std::stable_sort(pord, pord + P, [&](int a, int b) {
    const int ka = (ready[pu[a]] ? 0 : 2) + (users[pu[a]] > 1), kb = (ready[pu[b]] ? 0 : 2) + (users[pu[b]] > 1);
    return ka < kb;
  });
  bool on_npu[64] = {};
  int idx[8];
  const float* xs[8];
  for (int j = 0; j < cols; ++j) {
    const int p = pord[j];
    on_npu[p] = true, idx[j] = pu[p], xs[j] = x + size_t(p / K) * H;
  }
  offload->start_cols(idx, xs);
  // CPU rows grouped by expert; phase 0 the resident experts, phase 1 the ones being read
  std::vector<int> row_pair(P), list[2], off[2];
  int nrows = 0, r0[2] = {0, 0};
  for (int ph = 0; ph < 2; ++ph) {
    r0[ph] = nrows;
    for (int u = 0; u < nu; ++u) {
      if (ready[u] != (ph == 0)) continue;
      const int start = nrows;
      for (int p = 0; p < P; ++p)
        if (pu[p] == u && !on_npu[p]) row_pair[nrows++] = p;
      if (nrows > start) list[ph].push_back(u), off[ph].push_back(start);
    }
    off[ph].push_back(nrows);
  }
  timing.fetch += us_since(t0);

  std::vector<float> dn(size_t(std::max(nrows, 1)) * H);
  Q8Mat xq(T, H);
  xq.quantize(x, T, H, threads_);
  std::vector<float> sd(size_t(T) * H);
  for (int ph = 0; ph < 2; ++ph) {
    if (ph == 1) {
      // while the NPU and the reads still run (the last token's guess only: the drafts' too took
      // SSD time from the reads needed now, 19 -> 16 tok/s)
      prefetch_for_next(x + size_t(T - 1) * H);
      t0 = clk::now();
      for (int u : list[1]) offload->wait_prepared(u);
      timing.offload_wait += us_since(t0);
    }
    if (ph == 0) {  // shared expert over all T tokens
      t0 = clk::now();
      std::vector<float> sgu(size_t(T) * 2 * Is), sh(size_t(T) * Is);
      q4nx_gemm(w_.sh_gate, Is, H, xq, 0, T, sgu.data(), 2 * Is, threads_);
      q4nx_gemm(w_.sh_up, Is, H, xq, 0, T, sgu.data() + Is, 2 * Is, threads_);
      silu_mul_rows(sgu.data(), T, Is, sh.data(), threads_);
      Q8Mat shq(T, Is);
      shq.quantize(sh.data(), T, Is, threads_);
      q4nx_gemm(w_.sh_down, H, Is, shq, 0, T, sd.data(), H, threads_);
      timing.down += us_since(t0);
    }
    const int nl = int(list[ph].size()), rows = off[ph].back() - r0[ph];
    if (nl == 0) continue;
    t0 = clk::now();
    Q8Mat xp(rows, H);
    for (int r = 0; r < rows; ++r) xp.copy_row(r, xq, row_pair[r0[ph] + r] / K);
    std::vector<float> gu(size_t(rows) * 2 * I), hb(size_t(rows) * I);
    const int per_gu = (I / kQ4M + kGateUpChunk - 1) / kGateUpChunk;
    const int n_gu = nl * 2 * per_gu;
    const std::vector<int>& L = list[ph];
    const std::vector<int>& O = off[ph];
    const int base = r0[ph];
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
    for (int it = 0; it < n_gu; ++it) {
      const int k = it / (2 * per_gu), m = (it / per_gu) % 2, c = it % per_gu;
      const int nb0 = c * kGateUpChunk, nb1 = std::min(I / kQ4M, nb0 + kGateUpChunk);
      const uint8_t* w = blobs[L[k]] + (m ? d_.gate_bytes() : 0);
      q4nx_gemm_blocks(w, H, xp, O[k] - base, O[k + 1] - O[k], gu.data() + size_t(O[k] - base) * 2 * I + m * I, 2 * I, nb0, nb1, d_.group);
    }
    silu_mul_rows(gu.data(), rows, I, hb.data(), threads_);
    timing.gate_up += us_since(t0);
    t0 = clk::now();
    Q8Mat hq(rows, I);
    hq.quantize(hb.data(), rows, I, threads_);
    const int per_dn = (H / kQ4M) / kDownChunk;
    const int n_dn = nl * per_dn;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
    for (int it = 0; it < n_dn; ++it) {
      const int k = it / per_dn, c = it % per_dn;
      q4nx_gemm_blocks(blobs[L[k]] + 2 * d_.gate_bytes(), I, hq, O[k] - base, O[k + 1] - O[k], dn.data() + size_t(O[k]) * H, H,
                       c * kDownChunk, (c + 1) * kDownChunk, d_.group);
    }
    timing.down += us_since(t0);
  }
  t0 = clk::now();
  offload->wait(down_.data());  // [cols][H]
  timing.offload_wait += us_since(t0);

  // y[t] = its slots in routing order + shared
  t0 = clk::now();
  const float* src[64];
  for (int j = 0; j < cols; ++j) src[pord[j]] = down_.data() + size_t(j) * H;
  for (int r = 0; r < nrows; ++r) src[row_pair[r]] = dn.data() + size_t(r) * H;
  for (int t = 0; t < T; ++t) {
    float* yt = y + size_t(t) * H;
    for (int i = 0; i < H; ++i) {
      float acc = 0.f;
      for (int s = 0; s < K; ++s) acc += tw[t * K + s] * src[t * K + s][i];
      yt[i] = acc + sw[t] * sd[size_t(t) * H + i];
    }
  }
  timing.combine += us_since(t0);
  timing.tokens += T;
}

// imatrix (XE_IMATRIX=file): per (layer, expert) sum of x^2 over the tokens routed to it, for the
// gate/up input (hidden) and the down input (inter), plus the token count. CPU prefill path only.
static std::vector<double> imx_sum;
static std::vector<long long> imx_cnt;
static int imx_E = 0, imx_H = 0, imx_I = 0;
bool imatrix_on() {
  static const bool on = std::getenv("XE_IMATRIX") != nullptr;
  return on;
}
void imatrix_add(int layer, int E, int H, int I, const float* x, const int* row_tok, const int* off,
                 const std::vector<int>& used, const float* h) {
  if (imx_sum.empty()) {
    imx_E = E, imx_H = H, imx_I = I;
    imx_sum.assign(size_t(64) * E * (H + I), 0.0);
    imx_cnt.assign(size_t(64) * E, 0);
  }
#pragma omp parallel for schedule(dynamic, 1)
  for (int u = 0; u < int(used.size()); ++u) {
    const int e = used[u];
    double* sx = imx_sum.data() + (size_t(layer) * E + e) * (H + I);
    double* sh = sx + H;
    for (int r = off[e]; r < off[e + 1]; ++r) {
      const float* xt = x + size_t(row_tok[r]) * H;
      for (int i = 0; i < H; ++i) sx[i] += double(xt[i]) * xt[i];
      const float* hr = h + size_t(r) * I;
      for (int i = 0; i < I; ++i) sh[i] += double(hr[i]) * hr[i];
    }
    imx_cnt[size_t(layer) * E + e] += off[e + 1] - off[e];
  }
}
void imatrix_save(int layers) {
  const char* path = std::getenv("XE_IMATRIX");
  if (!path || imx_sum.empty()) return;
  // file: int32 layers, E, H, I; int64 count[L][E]; float32 mean x^2 [L][E][H + I]
  FILE* f = std::fopen(path, "wb");
  if (!f) return;
  const int32_t hdr[4] = {layers, imx_E, imx_H, imx_I};
  std::fwrite(hdr, 4, 4, f);
  std::fwrite(imx_cnt.data(), 8, size_t(layers) * imx_E, f);
  std::vector<float> m(imx_H + imx_I);
  for (int l = 0; l < layers; ++l)
    for (int e = 0; e < imx_E; ++e) {
      const long long c = imx_cnt[size_t(l) * imx_E + e];
      const double* s = imx_sum.data() + (size_t(l) * imx_E + e) * (imx_H + imx_I);
      for (int i = 0; i < imx_H + imx_I; ++i) m[i] = c ? float(s[i] / c) : 0.f;
      std::fwrite(m.data(), 4, m.size(), f);
    }
  std::fclose(f);
  std::fprintf(stderr, "imatrix written: %s\n", path);
}

void MoeLayer::forward(const float* x, int T, float* y) {
  if (offload && !exact_gemv && T >= 2 && T <= 4 && d_.topk <= 16 && offload->per_column_x()) {
    forward_offload(x, T, y);
    return;
  }
  if (T == 1 || exact_gemv || (offload && T <= 8)) {
    for (int t = 0; t < T; ++t) decode(x + size_t(t) * d_.hidden, y + size_t(t) * d_.hidden);
    return;
  }
  // Chunk: route every token, group the (token, slot) pairs by expert, and run each used
  // expert once as a GEMM over its tokens (each expert's weights are read once per chunk).
  const int H = d_.hidden, K = d_.topk, E = d_.experts, I = d_.inter, Is = d_.shared_inter;
  auto t0 = clk::now();
  std::vector<int> ids(size_t(T) * K);
  std::vector<float> tw(size_t(T) * K), sw(T);
  // route the tokens in parallel (the same sums as route()'s bf16_gemv, 4 tokens at a time)
  std::vector<float> rlog(size_t(T) * E);
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
  for (int it = 0; it < (T + 3) / 4 * ((E + 63) / 64); ++it) {
    const int t0 = it / ((E + 63) / 64) * 4, r0 = it % ((E + 63) / 64) * 64;
    bf16_gemm(w_.router + size_t(r0) * H, std::min(64, E - r0), H, x + size_t(t0) * H, H, std::min(4, T - t0),
              rlog.data() + size_t(t0) * E + r0, E);
  }
#pragma omp parallel num_threads(threads_)
  {
    std::vector<float> lg(E);
    std::vector<int> ord(E);
#pragma omp for schedule(static)
    for (int t = 0; t < T; ++t) {
      const float* xt = x + size_t(t) * H;
      std::copy_n(rlog.data() + size_t(t) * E, E, lg.data());
      const float mx = *std::max_element(lg.begin(), lg.end());
      float sum = 0.f;
      for (int e = 0; e < E; ++e) sum += (lg[e] = std::exp(lg[e] - mx));
      for (int e = 0; e < E; ++e) lg[e] /= sum;
      std::iota(ord.begin(), ord.end(), 0);
      std::partial_sort(ord.begin(), ord.begin() + K, ord.end(),
                        [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
      float s = 0.f;
      for (int i = 0; i < K; ++i) ids[size_t(t) * K + i] = ord[i], tw[size_t(t) * K + i] = lg[ord[i]], s += lg[ord[i]];
      if (d_.norm_topk)
        for (int i = 0; i < K; ++i) tw[size_t(t) * K + i] /= s;
      float g = 0.f;
      for (int i = 0; i < H; ++i) g += bf16_to_f32(w_.sh_gate_w[i]) * xt[i];
      sw[t] = 1.f / (1.f + std::exp(-g));
    }
  }
  // group by expert: rows [off[e], off[e+1]) of the packed matrices belong to expert e
  std::vector<int> off(E + 1, 0), row_tok(size_t(T) * K), fill(E, 0);
  std::vector<float> row_w(size_t(T) * K);
  for (int i = 0; i < T * K; ++i) off[ids[i] + 1]++;
  for (int e = 0; e < E; ++e) off[e + 1] += off[e];
  for (int i = 0; i < T * K; ++i) {
    const int e = ids[i], r = off[e] + fill[e]++;
    row_tok[r] = i / K, row_w[r] = tw[i];
  }
  std::vector<int> used;
  for (int e = 0; e < E; ++e)
    if (off[e + 1] > off[e]) used.push_back(e);
  timing.router += us_since(t0);

  t0 = clk::now();
  const int total = T * K;
  Q8Mat xq(T, H), xp(total, H);
  xq.quantize(x, T, H, threads_);
  if (!(offload && T >= 64 && offload->prefill_tm() > 0))  // (the offload's prefill packs its own rows)
    for (int r = 0; r < total; ++r) xp.copy_row(r, xq, row_tok[r]);
  std::vector<const uint8_t*> blob(E, nullptr), got(used.size());
  src_->acquire(layer_, used.data(), int(used.size()), got.data());
  for (size_t i = 0; i < used.size(); ++i) blob[used[i]] = got[i];
  // Long prompt: the next layer will use nearly every expert (P(unused) ~ exp(-T K / E)), so
  // read all of them while this layer computes.
  // (~10 ms of issuing reads: with the offload's prefill they are issued by a thread of their
  // own once the offload thread has its slots, see below)
  const int tm = offload && T >= 64 ? offload->prefill_tm() : 0;
  const bool hint_next = next && T * K >= kReadAllPairs * E;
  std::vector<int> all(E);
  std::iota(all.begin(), all.end(), 0);
  if (hint_next && !tm) src_->prefetch_hint(next->layer_, all.data(), E);
  // Shorter prompt: the next layer uses only part of the experts. Its router on this layer's input
  // guesses them (top guess_k per token, their union) and only those are read ahead.
  if (next && !hint_next) {
    std::vector<char> in(E, 0);
#pragma omp parallel num_threads(threads_)
    {
      std::vector<float> lg(E);
      std::vector<int> ord(E);
      std::vector<char> mine(E, 0);
#pragma omp for schedule(static)
      for (int t = 0; t < T; ++t) {
        const float* xt = x + size_t(t) * H;
        for (int r = 0; r < E; r += 32) bf16_gemv(next->w_.router + size_t(r) * H, std::min(32, E - r), H, xt, lg.data() + r);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + kGuessTopK, ord.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        for (int i = 0; i < kGuessTopK; ++i) mine[ord[i]] = 1;
      }
#pragma omp critical
      for (int e = 0; e < E; ++e) in[e] |= mine[e];
    }
    std::vector<int> guess;
    for (int e = 0; e < E; ++e)
      if (in[e]) guess.push_back(e);
    src_->prefetch_hint(next->layer_, guess.data(), int(guess.size()));
  }
  timing.fetch += us_since(t0);

  // gate/up: items (used expert, matrix, chunk of output blocks)
  t0 = clk::now();
  std::vector<float> dn(size_t(total) * H);
  // Long prompt with a prefill design on the offload: the routed experts run there (tiles of
  // up to tm rows of one expert), in a thread of their own, while the CPU does the shared expert.
  std::thread npu_thread;
  std::future<void> hint_done;
  std::atomic<bool> acquired{false};
  std::vector<uint16_t> xb16;
  std::vector<uint8_t> xbfp;
  std::vector<const void*> row_x;
  std::vector<int> tile_e, tile_r0, tile_n, seg_e, seg_r0, seg_n;
  if (tm > 0) {
    row_x.resize(total);
    if (offload->prefill_bfp16()) {  // each token encoded once (+16 bytes: rows are read in 16-byte pieces)
      const size_t rb = size_t(H) / 8 * 9;
      xbfp.resize(size_t(T) * rb + 16);
#pragma omp parallel for num_threads(threads_) schedule(static)
      for (int t = 0; t < T; ++t) encode_row(x + size_t(t) * H, H, xbfp.data() + size_t(t) * rb);
      for (int r = 0; r < total; ++r) row_x[r] = xbfp.data() + size_t(row_tok[r]) * rb;
    } else {
      xb16.resize(size_t(T) * H);
#pragma omp parallel for num_threads(threads_) schedule(static)
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < H; ++i) {
          uint32_t u;
          std::memcpy(&u, x + size_t(t) * H + i, 4);
          xb16[size_t(t) * H + i] = uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
        }
      for (int r = 0; r < total; ++r) row_x[r] = xb16.data() + size_t(row_tok[r]) * H;
    }
    // full tiles on the offload; an expert's last few rows (<= kCpuRows) on the CPU after the
    // shared expert: an offload tile costs the same for 1 row as for tm, the CPU's cost is
    // mostly reading the weights once
    for (int e : used) {
      const int n = off[e + 1] - off[e], full = n / tm * tm, rem = n - full;
      for (int r0 = off[e]; r0 < off[e] + full; r0 += tm) tile_e.push_back(e), tile_r0.push_back(r0), tile_n.push_back(tm);
      if (rem == 0) continue;
      if (rem <= kCpuRows)
        seg_e.push_back(e), seg_r0.push_back(off[e] + full), seg_n.push_back(rem);
      else
        tile_e.push_back(e), tile_r0.push_back(off[e] + full), tile_n.push_back(rem);
    }
    npu_thread = std::thread([&] {
      offload->prefill(layer_, tile_e.data(), tile_r0.data(), tile_n.data(), int(tile_e.size()), row_x.data(), dn.data(),
                       &acquired);
    });
  }
  std::vector<float> gu(tm ? 0 : size_t(total) * 2 * I), hbuf(tm ? 0 : size_t(total) * I);
  const int per_gu = (I / kQ4M + kGateUpChunk - 1) / kGateUpChunk;
  const int n_gu = tm ? 0 : int(used.size()) * 2 * per_gu;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
  for (int it = 0; it < n_gu; ++it) {
    const int e = used[it / (2 * per_gu)], m = (it / per_gu) % 2, c = it % per_gu;
    const int nb0 = c * kGateUpChunk, nb1 = std::min(I / kQ4M, nb0 + kGateUpChunk);
    const uint8_t* w = blob[e] + (m ? d_.gate_bytes() : 0);
    q4nx_gemm_blocks(w, H, xp, off[e], off[e + 1] - off[e], gu.data() + size_t(off[e]) * 2 * I + m * I, 2 * I, nb0, nb1, d_.group);
  }
  if (!tm) {
    silu_mul_rows(gu.data(), total, I, hbuf.data(), threads_);
    timing.gate_up += us_since(t0);
    if (imatrix_on()) imatrix_add(layer_, E, H, I, x, row_tok.data(), off.data(), used, hbuf.data());

    t0 = clk::now();
    Q8Mat hq(total, I);
    hq.quantize(hbuf.data(), total, I, threads_);
    const int per_dn = (H / kQ4M) / kDownChunk;
    const int n_dn = int(used.size()) * per_dn;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
    for (int it = 0; it < n_dn; ++it) {
      const int e = used[it / per_dn], c = it % per_dn;
      q4nx_gemm_blocks(blob[e] + 2 * d_.gate_bytes(), I, hq, off[e], off[e + 1] - off[e], dn.data() + size_t(off[e]) * H,
                       H, c * kDownChunk, (c + 1) * kDownChunk, d_.group);
    }
    timing.down += us_since(t0);
  }

  // shared expert over all T tokens
  t0 = clk::now();
  std::vector<float> sgu(size_t(T) * 2 * Is), sh(size_t(T) * Is), sd(size_t(T) * H);
  q4nx_gemm(w_.sh_gate, Is, H, xq, 0, T, sgu.data(), 2 * Is, threads_);
  q4nx_gemm(w_.sh_up, Is, H, xq, 0, T, sgu.data() + Is, 2 * Is, threads_);
  silu_mul_rows(sgu.data(), T, Is, sh.data(), threads_);
  Q8Mat shq(T, Is);
  shq.quantize(sh.data(), T, Is, threads_);
  q4nx_gemm(w_.sh_down, H, Is, shq, 0, T, sd.data(), H, threads_);
  timing.down += us_since(t0);

  if (!seg_e.empty()) {  // the small remainders of the offload's experts (see the tiles above)
    t0 = clk::now();
    const int ns = int(seg_e.size());
    std::vector<int> base(ns + 1, 0);
    for (int s = 0; s < ns; ++s) base[s + 1] = base[s] + seg_n[s];
    const int rows = base[ns];
    Q8Mat xs(rows, H);
    for (int s = 0; s < ns; ++s)
      for (int i = 0; i < seg_n[s]; ++i) xs.copy_row(base[s] + i, xq, row_tok[seg_r0[s] + i]);
    std::vector<float> guc(size_t(rows) * 2 * I), hc(size_t(rows) * I);
    const int per_g = (I / kQ4M + kGateUpChunk - 1) / kGateUpChunk;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
    for (int it = 0; it < ns * 2 * per_g; ++it) {
      const int s = it / (2 * per_g), m = (it / per_g) % 2, c = it % per_g;
      const int nb0 = c * kGateUpChunk, nb1 = std::min(I / kQ4M, nb0 + kGateUpChunk);
      q4nx_gemm_blocks(blob[seg_e[s]] + (m ? d_.gate_bytes() : 0), H, xs, base[s], seg_n[s],
                       guc.data() + size_t(base[s]) * 2 * I + m * I, 2 * I, nb0, nb1, d_.group);
    }
    silu_mul_rows(guc.data(), rows, I, hc.data(), threads_);
    Q8Mat hq(rows, I);
    hq.quantize(hc.data(), rows, I, threads_);
    const int per_d = (H / kQ4M) / kDownChunk;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
    for (int it = 0; it < ns * per_d; ++it) {
      const int s = it / per_d, c = it % per_d;
      q4nx_gemm_blocks(blob[seg_e[s]] + 2 * d_.gate_bytes(), I, hq, base[s], seg_n[s], dn.data() + size_t(seg_r0[s]) * H,
                       H, c * kDownChunk, (c + 1) * kDownChunk, d_.group);
    }
    timing.gate_up += us_since(t0);
  }
  // next layer's reads, while the offload runs. The store is not thread-safe, and the reads
  // evict slots not pinned by the latest acquire (the offload thread's): so after that acquire
  // and after the CPU is done with the experts it alone used.
  if (npu_thread.joinable() && hint_next)
    hint_done = helper().post([&] {
      while (!acquired.load()) std::this_thread::yield();
      src_->prefetch_hint(next->layer_, all.data(), E, true);
      // and the layer after (start early: SSD reads are the floor)
      if (next->next) src_->prefetch_hint(next->next->layer_, all.data(), E, true);
    });

  if (npu_thread.joinable()) {
    const auto tj = clk::now();
    npu_thread.join();
    if (hint_done.valid()) hint_done.get();
    timing.offload_wait += us_since(tj);
  }
  // y[t] = sum over its slots (in routing order, like decode) + shared
  t0 = clk::now();
  std::vector<int> slot_row(size_t(T) * K);
  std::fill(fill.begin(), fill.end(), 0);
  for (int i = 0; i < T * K; ++i) slot_row[i] = off[ids[i]] + fill[ids[i]]++;
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int t = 0; t < T; ++t) {  // vectorized over i, the same products and sums in the same order
    float* yt = y + size_t(t) * H;
    for (int i = 0; i < H; i += 16) {  // H % 16 == 0
      __m512 acc = _mm512_setzero_ps();
      for (int s = 0; s < K; ++s)
        acc = _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(tw[size_t(t) * K + s]),
                                               _mm512_loadu_ps(dn.data() + size_t(slot_row[size_t(t) * K + s]) * H + i)));
      _mm512_storeu_ps(yt + i, _mm512_add_ps(acc, _mm512_mul_ps(_mm512_set1_ps(sw[t]), _mm512_loadu_ps(sd.data() + size_t(t) * H + i))));
    }
  }
  timing.combine += us_since(t0);
  timing.tokens += T;
}

}  // namespace xe
