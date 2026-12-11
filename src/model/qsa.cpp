// qsa.cpp - see qsa.h.
#include "qsa.h"

#include "../gpu/igpu_qsa.h"
#include "kernels_cpu/vmath.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <iterator>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace xe {

namespace {
using clk = std::chrono::steady_clock;
double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }

inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

// RMSNorm with (1 + w), in place
void rms_norm_1p(float* x, const float* w, int n, float eps) {
  float ss = 0.f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float r = 1.f / std::sqrt(ss / n + eps);
  for (int i = 0; i < n; ++i) x[i] = x[i] * r * (1.f + w[i]);
}

inline float dot(const float* a, const float* b, int n) {
  __m512 acc = _mm512_setzero_ps();
  int i = 0;
  for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
  float s = _mm512_reduce_add_ps(acc);
  for (; i < n; ++i) s += a[i] * b[i];
  return s;
}

inline __m512 load_bf16(const uint16_t* p) {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
}

inline float dot_bf16(const float* a, const uint16_t* b, int n) {  // n % 16 == 0
  __m512 acc = _mm512_setzero_ps();
  for (int i = 0; i < n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), load_bf16(b + i), acc);
  return _mm512_reduce_add_ps(acc);
}

inline void axpy(float* y, float a, const float* x, int n) {
  const __m512 av = _mm512_set1_ps(a);
  for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
}

// e^x for x <= 0 (softmax), ~1e-7 relative below |x| ~ 10

inline float bf16_f32(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline void axpy_bf16(float* y, float a, const uint16_t* x, int n) {
  const __m512 av = _mm512_set1_ps(a);
  for (int i = 0; i < n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, load_bf16(x + i), _mm512_loadu_ps(y + i)));
}
}  // namespace

// ------------------------------------------------------------------ cache

// initial K/V capacity in tokens (and the least a grow adds); XE_KV_INIT: tests
const int kInitCap = std::getenv("XE_KV_INIT") ? std::max(64, std::atoi(std::getenv("XE_KV_INIT"))) : 16384;

QsaCache::QsaCache(const QsaDims& d, int max_ctx, bool kv_bf16, bool q8)
    : d_(d),
      max_ctx_(max_ctx),
      cap_(std::min(max_ctx, kInitCap)),
      bf16_(kv_bf16 || q8),
      q8_(q8),
      ikeys_(size_t(cap_ / d.ratio + 1) * d.idim),
      iraw_(size_t(d.ratio) * d.idim) {
  kv_elems_ = elems(cap_);
  if (bf16_)
    k16v_.resize(kv_elems_), v16v_.resize(kv_elems_), k16_ = k16v_.data(), v16_ = v16v_.data();
  else
    k32_.resize(kv_elems_), v32_.resize(kv_elems_);
}

size_t QsaCache::elems(int cap) const {
  const size_t rows = size_t(d_.hkv) * cap;
  return q8_ ? rows * (d_.d + 4) / 2 : rows * d_.d;  // q8: d bytes + a float scale per row
}

size_t QsaCache::bytes() const {
  return (bf16_ ? kv_elems_ * 4 : 0) + (k32_.size() + v32_.size() + ikeys_.size() + iraw_.size()) * 4;
}

void QsaCache::put(size_t r, const float* k, const float* v) {
  const int D = d_.d;
  if (q8_) {
    auto q = [&](uint16_t* buf, const float* x) {
      int8_t* c = reinterpret_cast<int8_t*>(buf) + r * D;
      float* sc = reinterpret_cast<float*>(reinterpret_cast<int8_t*>(buf) + size_t(d_.hkv) * cap_ * D);
      float m = 0.f;
      for (int i = 0; i < D; ++i) m = std::max(m, std::fabs(x[i]));
      const float s = m / 127.f, inv = m > 0.f ? 127.f / m : 0.f;
      for (int i = 0; i < D; ++i) c[i] = int8_t(std::lrintf(std::clamp(x[i] * inv, -127.f, 127.f)));
      sc[r] = s;
    };
    q(k16_, k), q(v16_, v);
  } else if (bf16_) {
    const size_t off = r * D;
    for (int i = 0; i < D; ++i) k16_[off + i] = f32_to_bf16(k[i]), v16_[off + i] = f32_to_bf16(v[i]);
  } else {
    std::copy(k, k + D, k32_.begin() + r * D);
    std::copy(v, v + D, v32_.begin() + r * D);
  }
}

const float* QsaCache::row(const uint16_t* buf, const std::vector<float>& f32, size_t r, float* tmp) const {
  const int D = d_.d;
  if (q8_) {
    const int8_t* c = reinterpret_cast<const int8_t*>(buf) + r * D;
    const float s = reinterpret_cast<const float*>(reinterpret_cast<const int8_t*>(buf) + size_t(d_.hkv) * cap_ * D)[r];
    const __m512 vs = _mm512_set1_ps(s);
    for (int j = 0; j < D; j += 16)
      _mm512_storeu_ps(tmp + j, _mm512_mul_ps(vs, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + j))))));
    return tmp;
  }
  if (bf16_) {
    for (int j = 0; j < D; j += 16) _mm512_storeu_ps(tmp + j, load_bf16(buf + r * D + j));
    return tmp;
  }
  return f32.data() + r * D;
}
const float* QsaCache::krow(size_t r, float* tmp) const { return row(k16_, k32_, r, tmp); }
const float* QsaCache::vrow(size_t r, float* tmp) const { return row(v16_, v32_, r, tmp); }

void QsaCache::copy_rows(const uint16_t* from, int cf, uint16_t* to, int ct, int rows) const {
  const size_t D = size_t(d_.d);
  if (!q8_) {
    for (int h = 0; h < d_.hkv; ++h) std::copy_n(from + size_t(h) * cf * D, size_t(rows) * D, to + size_t(h) * ct * D);
    return;
  }
  const int8_t* f = reinterpret_cast<const int8_t*>(from);
  int8_t* t = reinterpret_cast<int8_t*>(to);
  const float* fs = reinterpret_cast<const float*>(f + size_t(d_.hkv) * cf * D);
  float* ts = reinterpret_cast<float*>(t + size_t(d_.hkv) * ct * D);
  for (int h = 0; h < d_.hkv; ++h) {
    std::copy_n(f + size_t(h) * cf * D, size_t(rows) * D, t + size_t(h) * ct * D);
    std::copy_n(fs + size_t(h) * cf, size_t(rows), ts + size_t(h) * ct);
  }
}

void QsaCache::grow(int need) {
  if (need <= cap_) return;
  if (need > max_ctx_) throw std::runtime_error("QSA cache full");
  const int nc = std::min(max_ctx_, std::max(need, cap_ + std::max(kInitCap, cap_ / 4)));
  const size_t kv = elems(nc);
  // every row held so far (a restore may go back up)
  if (gpu_kv_ >= 0) {
    uint16_t *k = nullptr, *v = nullptr;
    const int id = gpu_->alloc_kv(kv, &k, &v);
    copy_rows(k16_, cap_, k, nc, cap_), copy_rows(v16_, cap_, v, nc, cap_);
    gpu_->free_kv(gpu_kv_);
    gpu_kv_ = id, k16_ = k, v16_ = v;
  } else if (bf16_) {
    std::vector<uint16_t> k(kv), v(kv);
    copy_rows(k16_, cap_, k.data(), nc, cap_), copy_rows(v16_, cap_, v.data(), nc, cap_);
    k16v_.swap(k), v16v_.swap(v);
    k16_ = k16v_.data(), v16_ = v16v_.data();
  } else {
    std::vector<float> k(kv), v(kv);
    for (int h = 0; h < d_.hkv; ++h) {
      std::copy_n(k32_.data() + size_t(h) * cap_ * d_.d, size_t(cap_) * d_.d, k.data() + size_t(h) * nc * d_.d);
      std::copy_n(v32_.data() + size_t(h) * cap_ * d_.d, size_t(cap_) * d_.d, v.data() + size_t(h) * nc * d_.d);
    }
    k32_.swap(k), v32_.swap(v);
  }
  ikeys_.resize(size_t(nc / d_.ratio + 1) * d_.idim);
  kv_elems_ = kv, cap_ = nc;
}

void QsaCache::move_kv(IgpuQsa& g) {
  if (!bf16_ || gpu_kv_ >= 0) return;
  uint16_t *k = nullptr, *v = nullptr;
  gpu_ = &g;
  gpu_kv_ = g.alloc_kv(kv_elems_, &k, &v);
  copy_rows(k16_, cap_, k, cap_, n_), copy_rows(v16_, cap_, v, cap_, n_);  // the tokens so far
  k16_ = k, v16_ = v;
  std::vector<uint16_t>().swap(k16v_), std::vector<uint16_t>().swap(v16v_);
}

// ------------------------------------------------------------------ layer

QsaLayer::QsaLayer(const QsaDims& d, const QsaWeights& w, int threads)
    : d_(d),
      w_(w),
      threads_(threads > 0 ? threads : omp_get_max_threads()),
      qg_(size_t(d.hq) * 2 * d.d),
      k_(size_t(d.hkv) * d.d),
      v_(size_t(d.hkv) * d.d),
      iqk_(size_t(d.ihq + 1) * d.idim),
      o_(size_t(d.hq) * d.d),
      xq_(d.hidden),
      oq_(d.hq * d.d) {
  for (int i = 0; i < d.rot / 2; ++i) inv_freq_.push_back(1.0 / std::pow(d.theta, double(2 * i) / d.rot));
  const int max_sel = d.budget + d.ratio;
  score_.resize(size_t(d.hq) * max_sel);
}

void QsaLayer::rope(float* x, int pos) const {
  const int half = d_.rot / 2;
  const int32_t* m = mpos ? mpos + size_t(pos) * 3 : nullptr;
  for (int i = 0; i < half; ++i) {
    const int p = !m ? pos : (i % 3 == 1 && i < 3 * mrope_h) ? m[1] : (i % 3 == 2 && i < 3 * mrope_w) ? m[2] : m[0];
    const double ang = double(p) * inv_freq_[i];
    const float c = float(std::cos(ang)), s = float(std::sin(ang));
    const float x1 = x[i], x2 = x[i + half];
    x[i] = x1 * c - x2 * s;
    x[i + half] = x2 * c + x1 * s;
  }
}

void QsaLayer::prep_token(QsaCache& c, float* qg, float* k, const float* v, float* iqk) {
  const int D = d_.d, Hq = d_.hq, Hkv = d_.hkv, Di = d_.idim, G = d_.ratio;
  const int p = c.n_;
  if (p >= c.cap_) c.grow(p + 1);
  const int n = p + 1;

  // 1b. norms, RoPE; append K/V
  auto t0 = clk::now();
  for (int h = 0; h < Hq; ++h) {  // query part of head h: qg[h*2D .. h*2D+D)
    float* qh = qg + size_t(h) * 2 * D;
    rms_norm_1p(qh, w_.q_norm, D, d_.eps);
    rope(qh, p);
  }
  for (int h = 0; h < Hkv; ++h) {
    float* kh = k + size_t(h) * D;
    rms_norm_1p(kh, w_.k_norm, D, d_.eps);
    rope(kh, p);
    c.put(size_t(h) * c.cap_ + p, kh, v + size_t(h) * D);
  }
  c.n_ = n;
  timing.proj += us_since(t0);

  // 2a. indexer query; compress a finished group
  t0 = clk::now();
  for (int h = 0; h < d_.ihq; ++h) {
    rms_norm_1p(iqk + h * Di, w_.iq_norm, Di, d_.eps);
    rope(iqk + h * Di, p);
  }
  std::copy(iqk + d_.ihq * Di, iqk + (d_.ihq + 1) * Di, c.iraw_.begin() + size_t(p % G) * Di);
  if (n % G == 0) {
    const int g = n / G - 1;
    float* key = c.ikeys_.data() + size_t(g) * Di;
    for (int i = 0; i < Di; ++i) {
      float s = 0.f;
      for (int j = 0; j < G; ++j) s += c.iraw_[size_t(j) * Di + i];
      key[i] = s / G;
    }
    rms_norm_1p(key, w_.ik_norm, Di, d_.eps);
    rope(key, g * G);
  }
  timing.index += us_since(t0);
}

void QsaLayer::select_tokens(const QsaCache& c, int n, const float* iq, std::vector<int>& sel, std::vector<int>& order,
                             std::vector<float>& gscore, bool parallel) {
  const int Di = d_.idim, G = d_.ratio;
  const int n_groups = n / G, gbudget = d_.budget / G;
  sel.clear();
  if (n_groups > gbudget) {
    if (int(order.size()) < n_groups) order.resize(n_groups);
    if (int(gscore.size()) < n_groups) gscore.resize(n_groups);
    const float inv = 1.f / std::sqrt(float(Di));
#pragma omp parallel for num_threads(threads_) schedule(static) if (parallel && n_groups > 512)
    for (int g = 0; g < n_groups; ++g) {
      const float* key = c.ikeys_.data() + size_t(g) * Di;
      float s = 0.f;
      for (int h = 0; h < d_.ihq; ++h) s += std::max(dot(iq + h * Di, key, Di), 0.f);
      gscore[g] = s * inv;
    }
  }
  choose_tokens(n, gscore.data(), order, sel);
}

void QsaLayer::choose_tokens(int n, const float* gscore, std::vector<int>& order, std::vector<int>& sel) const {
  const int G = d_.ratio, n_groups = n / G, gbudget = d_.budget / G;
  sel.clear();
  if (n_groups > gbudget) {
    if (int(order.size()) < n_groups) order.resize(n_groups);
    std::iota(order.begin(), order.begin() + n_groups, 0);
    auto better = [&](int a, int b) { return gscore[a] > gscore[b] || (gscore[a] == gscore[b] && a < b); };
    std::nth_element(order.begin(), order.begin() + gbudget, order.begin() + n_groups, better);
    std::sort(order.begin(), order.begin() + gbudget);
    for (int i = 0; i < gbudget; ++i)
      for (int j = 0; j < G; ++j) sel.push_back(order[i] * G + j);
  } else {
    for (int t = 0; t < n_groups * G; ++t) sel.push_back(t);
  }
  for (int t = n_groups * G; t < n; ++t) sel.push_back(t);  // tail, includes n-1
}

long long QsaLayer::select_batch(const QsaCache& c, int p0, int t0, int t1, const float* I, int ldi, uint32_t* sbuf,
                                 int smax, uint32_t* cnt) {
  const int Di = d_.idim, G = d_.ratio, nq = t1 - t0;
  const int gmax = (p0 + t1) / G;  // groups of the last query
  const float inv = 1.f / std::sqrt(float(Di));
  if (bscore_.size() < size_t(nq) * gmax) bscore_.resize(size_t(nq) * gmax);
  float* const bs = bscore_.data();
  constexpr int kGB = 256;  // groups per block: 128 KB of keys, reused by every query of the batch
  const int nblk = (gmax + kGB - 1) / kGB;
#pragma omp parallel for num_threads(threads_) schedule(dynamic, 1)
  for (int blk = 0; blk < nblk; ++blk) {
    const int g0 = blk * kGB, g1 = std::min(gmax, g0 + kGB);
    for (int q = 0; q < nq; ++q) {
      const int ng = std::min(g1, (p0 + t0 + q + 1) / G);  // the query's complete groups
      const float* iq = I + size_t(t0 + q) * ldi;
      float* s = bs + size_t(q) * gmax;
      if (Di == 128) {  // the query head in registers, 4 keys at a time; the same sums as dot()
        for (int g = g0; g < ng; ++g) s[g] = 0.f;
        for (int h = 0; h < d_.ihq; ++h) {
          __m512 a[8];
          for (int i = 0; i < 8; ++i) a[i] = _mm512_loadu_ps(iq + h * Di + 16 * i);
          int g = g0;
          for (; g + 4 <= ng; g += 4) {
            const float* k0 = c.ikeys_.data() + size_t(g) * Di;
            __m512 c0 = _mm512_mul_ps(a[0], _mm512_loadu_ps(k0)), c1 = _mm512_mul_ps(a[0], _mm512_loadu_ps(k0 + Di)),
                   c2 = _mm512_mul_ps(a[0], _mm512_loadu_ps(k0 + 2 * Di)), c3 = _mm512_mul_ps(a[0], _mm512_loadu_ps(k0 + 3 * Di));
            for (int i = 1; i < 8; ++i) {
              c0 = _mm512_fmadd_ps(a[i], _mm512_loadu_ps(k0 + 16 * i), c0);
              c1 = _mm512_fmadd_ps(a[i], _mm512_loadu_ps(k0 + Di + 16 * i), c1);
              c2 = _mm512_fmadd_ps(a[i], _mm512_loadu_ps(k0 + 2 * Di + 16 * i), c2);
              c3 = _mm512_fmadd_ps(a[i], _mm512_loadu_ps(k0 + 3 * Di + 16 * i), c3);
            }
            s[g] += std::max(_mm512_reduce_add_ps(c0), 0.f);
            s[g + 1] += std::max(_mm512_reduce_add_ps(c1), 0.f);
            s[g + 2] += std::max(_mm512_reduce_add_ps(c2), 0.f);
            s[g + 3] += std::max(_mm512_reduce_add_ps(c3), 0.f);
          }
          for (; g < ng; ++g) s[g] += std::max(dot(iq + h * Di, c.ikeys_.data() + size_t(g) * Di, Di), 0.f);
        }
        for (int g = g0; g < ng; ++g) s[g] *= inv;
      } else {
        for (int g = g0; g < ng; ++g) {
          const float* key = c.ikeys_.data() + size_t(g) * Di;
          float v = 0.f;
          for (int h = 0; h < d_.ihq; ++h) v += std::max(dot(iq + h * Di, key, Di), 0.f);
          s[g] = v * inv;
        }
      }
    }
  }
  long long total = 0;
#pragma omp parallel num_threads(threads_) reduction(+ : total)
  {
    std::vector<int> sel, order;
#pragma omp for schedule(dynamic, 4)
    for (int q = 0; q < nq; ++q) {
      choose_tokens(p0 + t0 + q + 1, bs + size_t(q) * gmax, order, sel);
      if (int(sel.size()) > smax) std::abort();  // budget + ratio covers every selection
      std::copy(sel.begin(), sel.end(), sbuf + size_t(t0 + q) * smax);
      cnt[t0 + q] = uint32_t(sel.size());
      total += long long(sel.size());
    }
  }
  return total;
}

void QsaLayer::token_core(QsaCache& c) {
  const int D = d_.d, Hq = d_.hq, Hkv = d_.hkv;
  prep_token(c, qg_.data(), k_.data(), v_.data(), iqk_.data());
  // 2b. score groups, pick top-k
  auto t0 = clk::now();
  select_tokens(c, c.n_, iqk_.data(), sel_, order_, gscore_, true);
  timing.index += us_since(t0);

  // 3. attention over the selected tokens (flash-decoding style): work item = (kv head, chunk of
  //    selected tokens); each K/V row is read once for the `rep` query heads sharing it. Each item
  //    keeps a partial (max, sum, acc) per query head; the partials are merged afterwards.
  t0 = clk::now();
  const int S = int(sel_.size());
  const int rep = Hq / Hkv;
  const float scale = 1.f / std::sqrt(float(D));
  const int nchunk = std::max(1, std::min(threads_ / Hkv, (S + 63) / 64));
  const int clen = (S + nchunk - 1) / nchunk;
  const int items = Hkv * nchunk;
  const size_t part_sz = size_t(rep) * (D + 2);  // per item: [rep][acc D | max | sum]
  if (part_.size() < items * part_sz) part_.resize(items * part_sz);
  const size_t sc_sz = size_t(rep) * clen;
  if (score_.size() < items * sc_sz) score_.resize(items * sc_sz);
#pragma omp parallel for num_threads(std::min(threads_, items)) schedule(static)
  for (int it = 0; it < items; ++it) {
    const int kvh = it / nchunk, ch = it % nchunk;
    const int i0 = ch * clen, i1 = std::min(S, i0 + clen);
    float* part = part_.data() + it * part_sz;
    float* sc = score_.data() + it * sc_sz;  // [rep][clen]
    alignas(64) float row[512];              // one K or V row in f32 (D <= 512)
    const float* q0 = qg_.data() + size_t(kvh * rep) * 2 * D;  // query heads kvh*rep .. +rep, stride 2D
    for (int i = i0; i < i1; ++i) {
      const size_t off = (size_t(kvh) * c.cap_ + sel_[i]) * D;
      const float* kr = c.krow(off / D, row);
      for (int r = 0; r < rep; ++r) sc[size_t(r) * clen + (i - i0)] = dot(q0 + size_t(r) * 2 * D, kr, D) * scale;
    }
    for (int r = 0; r < rep; ++r) {
      float* s = sc + size_t(r) * clen;
      float mx = -INFINITY, sum = 0.f;
      for (int i = 0; i < i1 - i0; ++i) mx = std::max(mx, s[i]);
      for (int i = 0; i < i1 - i0; ++i) sum += (s[i] = std::exp(s[i] - mx));
      float* acc = part + size_t(r) * (D + 2);
      std::fill(acc, acc + D, 0.f);
      acc[D] = mx;
      acc[D + 1] = sum;
    }
    for (int i = i0; i < i1; ++i) {
      const size_t off = (size_t(kvh) * c.cap_ + sel_[i]) * D;
      const float* vr = c.vrow(off / D, row);
      for (int r = 0; r < rep; ++r) axpy(part + size_t(r) * (D + 2), sc[size_t(r) * clen + (i - i0)], vr, D);
    }
  }
  for (int h = 0; h < Hq; ++h) {  // merge the chunks of each head, normalize, gate
    const int kvh = h / rep, r = h % rep;
    float M = -INFINITY;
    for (int ch = 0; ch < nchunk; ++ch) M = std::max(M, part_[(kvh * nchunk + ch) * part_sz + size_t(r) * (D + 2) + D]);
    float* oh = o_.data() + size_t(h) * D;
    std::fill(oh, oh + D, 0.f);
    float L = 0.f;
    for (int ch = 0; ch < nchunk; ++ch) {
      const float* p = part_.data() + (kvh * nchunk + ch) * part_sz + size_t(r) * (D + 2);
      const float f = std::exp(p[D] - M);
      L += p[D + 1] * f;
      axpy(oh, f, p, D);
    }
    const float* gate = qg_.data() + size_t(h) * 2 * D + D;
    const float invL = 1.f / L;
    for (int i = 0; i < D; ++i) oh[i] *= invL / (1.f + std::exp(-gate[i]));
  }
  timing.attn += us_since(t0);
  timing.selected += S;

}

void QsaLayer::decode(const float* x, QsaCache& c, float* y) {
  const int D = d_.d, Hq = d_.hq, Hkv = d_.hkv, Di = d_.idim;
  // 1. projections
  auto t0 = clk::now();
  if (exact_gemv) {
    q4nx_gemv_ref(w_.q, Hq * 2 * D, d_.hidden, x, qg_.data());
    q4nx_gemv_ref(w_.k, Hkv * D, d_.hidden, x, k_.data());
    q4nx_gemv_ref(w_.v, Hkv * D, d_.hidden, x, v_.data());
    q4nx_gemv_ref(w_.idx, (d_.ihq + 1) * Di, d_.hidden, x, iqk_.data());
  } else {
    quantize_q8(x, xq_.vec());
    q4nx_gemv(w_.q, Hq * 2 * D, d_.hidden, xq_.vec(), qg_.data(), threads_);
    q4nx_gemv(w_.k, Hkv * D, d_.hidden, xq_.vec(), k_.data(), threads_);
    q4nx_gemv(w_.v, Hkv * D, d_.hidden, xq_.vec(), v_.data(), threads_);
    q4nx_gemv(w_.idx, (d_.ihq + 1) * Di, d_.hidden, xq_.vec(), iqk_.data(), threads_);
  }
  timing.proj += us_since(t0);
  token_core(c);
  // 4. output projection
  t0 = clk::now();
  if (exact_gemv) {
    q4nx_gemv_ref(w_.o, d_.hidden, Hq * D, o_.data(), y);
  } else {
    quantize_q8(o_.data(), oq_.vec());
    q4nx_gemv(w_.o, d_.hidden, Hq * D, oq_.vec(), y, threads_);
  }
  timing.proj_out += us_since(t0);
  timing.tokens++;
}

void QsaCache::rollback(const QsaMark& m, int n) {
  if (n < m.n || n > n_ || n_ - m.n > d_.ratio) throw std::runtime_error("QsaCache::rollback: bad range");
  // K/V and compressed keys past n are simply ignored. The raw indexer keys of n's open group:
  // positions >= m.n were written after the mark and not overwritten since (that would take a
  // position >= their own + ratio, i.e. more than ratio new tokens); older ones come from the mark.
  const int G = d_.ratio, Di = d_.idim;
  for (int q = n / G * G; q < std::min(n, m.n); ++q)
    std::copy_n(m.iraw.begin() + size_t(q % G) * Di, Di, iraw_.begin() + size_t(q % G) * Di);
  n_ = n;
}

void QsaLayer::attend_one(const QsaCache& c, const float* qg, const int* sel, int S, float* o, float* sc) const {
  const int D = d_.d, Hq = d_.hq, Hkv = d_.hkv, rep = Hq / Hkv;
  const float scale = 1.f / std::sqrt(float(D));
  alignas(64) float row[512];
  for (int kvh = 0; kvh < Hkv; ++kvh) {
    const float* q0 = qg + size_t(kvh * rep) * 2 * D;
    for (int i = 0; i < S; ++i) {
      const size_t off = (size_t(kvh) * c.cap_ + sel[i]) * D;
      const float* kr = c.krow(off / D, row);
      for (int r = 0; r < rep; ++r) sc[size_t(r) * S + i] = dot(q0 + size_t(r) * 2 * D, kr, D) * scale;
    }
    float inv[64];
    for (int r = 0; r < rep; ++r) {
      float* s = sc + size_t(r) * S;
      float mx = -INFINITY, sum = 0.f;
      for (int i = 0; i < S; ++i) mx = std::max(mx, s[i]);
      for (int i = 0; i < S; ++i) sum += (s[i] = std::exp(s[i] - mx));
      inv[r] = 1.f / sum;
      float* oh = o + size_t(kvh * rep + r) * D;
      std::fill(oh, oh + D, 0.f);
    }
    for (int i = 0; i < S; ++i) {
      const size_t off = (size_t(kvh) * c.cap_ + sel[i]) * D;
      const float* vr = c.vrow(off / D, row);
      for (int r = 0; r < rep; ++r) axpy(o + size_t(kvh * rep + r) * D, sc[size_t(r) * S + i], vr, D);
    }
    for (int r = 0; r < rep; ++r) {
      const int h = kvh * rep + r;
      float* oh = o + size_t(h) * D;
      const float* gate = qg + size_t(h) * 2 * D + D;
      for (int i = 0; i < D; ++i) oh[i] *= inv[r] / (1.f + std::exp(-gate[i]));
    }
  }
}

void QsaLayer::attn_dense(const QsaCache& c, const float* Q, int ldq, int p0, int Td, float* O, int ldo) {
  const int D = d_.d, Hq = d_.hq, Hkv = d_.hkv, rep = Hq / Hkv;
  constexpr int BQ = 16, BK = 64;
  const int R = BQ * rep;  // rows of a query block: token i, head r -> i * rep + r
  const int N = p0 + Td, Np = (N + BK - 1) / BK * BK, nkb = Np / BK;
  kt_.resize(size_t(Hkv) * D * Np), vf_.resize(size_t(Hkv) * Np * D);
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int b = 0; b < Hkv * nkb; ++b) {  // f32 copies: K transposed, V as is
    const int h = b / nkb, j0 = (b % nkb) * BK;
    float* kt = kt_.data() + size_t(h) * D * Np;
    float* vf = vf_.data() + size_t(h) * Np * D;
    alignas(64) float kb[512], vb[512];
    for (int j = j0; j < j0 + BK; ++j) {
      const bool in = j < N;
      const float* kr = in ? c.krow(size_t(h) * c.cap_ + j, kb) : nullptr;
      const float* vr = in ? c.vrow(size_t(h) * c.cap_ + j, vb) : nullptr;
      for (int d = 0; d < D; ++d) {
        kt[size_t(d) * Np + j] = in ? kr[d] : 0.f;
        vf[size_t(j) * D + d] = in ? vr[d] : 0.f;
      }
    }
  }
  const int nqb = (Td + BQ - 1) / BQ, items = Hkv * nqb;
  const float scale = 1.f / std::sqrt(float(D));
#pragma omp parallel num_threads(threads_)
  {
    std::vector<float> qb(size_t(R) * D), ob(size_t(R) * D), sb(size_t(R) * BK), m(R), l(R), alpha(R);
#pragma omp for schedule(dynamic, 1)
    for (int it = 0; it < items; ++it) {
      const int qbi = nqb - 1 - it / Hkv, h = it % Hkv;  // the longest blocks first
      const int t0 = qbi * BQ, nt = std::min(BQ, Td - t0);
      const int last = p0 + t0 + nt - 1;  // position of the block's last query
      for (int i = 0; i < BQ; ++i)
        for (int r = 0; r < rep; ++r) {
          float* dst = qb.data() + size_t(i * rep + r) * D;
          if (i < nt) {
            const float* src = Q + size_t(t0 + i) * ldq + size_t(h * rep + r) * 2 * D;
            for (int d = 0; d < D; ++d) dst[d] = src[d] * scale;
          } else {
            std::fill(dst, dst + D, 0.f);
          }
        }
      std::fill(ob.begin(), ob.end(), 0.f);
      std::fill(m.begin(), m.end(), -INFINITY);
      std::fill(l.begin(), l.end(), 0.f);
      const float* ktb = kt_.data() + size_t(h) * D * Np;
      const float* vfb = vf_.data() + size_t(h) * Np * D;
      for (int j0 = 0; j0 <= last; j0 += BK) {
        // S = q K^T for keys j0 .. j0+63: 4 rows x 64 keys per step
        for (int r0 = 0; r0 < R; r0 += 4) {
          __m512 a[4][4];
          for (int i = 0; i < 4; ++i)
            for (int cc = 0; cc < 4; ++cc) a[i][cc] = _mm512_setzero_ps();
          const float* q = qb.data() + size_t(r0) * D;
          for (int d = 0; d < D; ++d) {
            const float* kp = ktb + size_t(d) * Np + j0;
            const __m512 k0 = _mm512_loadu_ps(kp), k1 = _mm512_loadu_ps(kp + 16), k2 = _mm512_loadu_ps(kp + 32),
                         k3 = _mm512_loadu_ps(kp + 48);
            for (int i = 0; i < 4; ++i) {
              const __m512 b = _mm512_set1_ps(q[size_t(i) * D + d]);
              a[i][0] = _mm512_fmadd_ps(b, k0, a[i][0]);
              a[i][1] = _mm512_fmadd_ps(b, k1, a[i][1]);
              a[i][2] = _mm512_fmadd_ps(b, k2, a[i][2]);
              a[i][3] = _mm512_fmadd_ps(b, k3, a[i][3]);
            }
          }
          for (int i = 0; i < 4; ++i)
            for (int cc = 0; cc < 4; ++cc) _mm512_storeu_ps(sb.data() + size_t(r0 + i) * BK + cc * 16, a[i][cc]);
        }
        // online softmax; key j0 + j is visible to the row's query at pos iff j0 + j <= pos
        const __m512i iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        for (int r = 0; r < R; ++r) {
          const int i = r / rep;
          const int pos = i < nt ? p0 + t0 + i : last;
          const int nv = std::min(BK, pos - j0 + 1);
          float* sr = sb.data() + size_t(r) * BK;
          if (nv <= 0) {
            alpha[r] = 1.f;
            std::fill(sr, sr + BK, 0.f);
            continue;
          }
          __mmask16 mk[4];
          __m512 mx = _mm512_set1_ps(-INFINITY);
          for (int cc = 0; cc < 4; ++cc) {
            mk[cc] = _mm512_cmplt_epi32_mask(_mm512_add_epi32(iota, _mm512_set1_epi32(cc * 16)), _mm512_set1_epi32(nv));
            mx = _mm512_mask_max_ps(mx, mk[cc], mx, _mm512_loadu_ps(sr + cc * 16));
          }
          const float mnew = std::max(m[r], _mm512_reduce_max_ps(mx));
          alpha[r] = std::exp(m[r] - mnew);
          const __m512 mv = _mm512_set1_ps(mnew);
          __m512 sum = _mm512_setzero_ps();
          for (int cc = 0; cc < 4; ++cc) {
            const __m512 e = _mm512_maskz_mov_ps(mk[cc], exp512(_mm512_sub_ps(_mm512_loadu_ps(sr + cc * 16), mv)));
            _mm512_storeu_ps(sr + cc * 16, e);
            sum = _mm512_add_ps(sum, e);
          }
          l[r] = l[r] * alpha[r] + _mm512_reduce_add_ps(sum);
          m[r] = mnew;
        }
        // O = alpha O + P V: 4 rows x 64 dims per step
        const int jn = std::min(BK, last - j0 + 1);
        const float* vb = vfb + size_t(j0) * D;
        for (int r0 = 0; r0 < R; r0 += 4)
          for (int dc = 0; dc < D; dc += 64) {
            __m512 a[4][4];
            for (int i = 0; i < 4; ++i) {
              const __m512 al = _mm512_set1_ps(alpha[r0 + i]);
              const float* op = ob.data() + size_t(r0 + i) * D + dc;
              for (int cc = 0; cc < 4; ++cc) a[i][cc] = _mm512_mul_ps(_mm512_loadu_ps(op + cc * 16), al);
            }
            const float* pr = sb.data() + size_t(r0) * BK;
            for (int j = 0; j < jn; ++j) {
              const float* vp = vb + size_t(j) * D + dc;
              const __m512 v0 = _mm512_loadu_ps(vp), v1 = _mm512_loadu_ps(vp + 16), v2 = _mm512_loadu_ps(vp + 32),
                           v3 = _mm512_loadu_ps(vp + 48);
              for (int i = 0; i < 4; ++i) {
                const __m512 pv = _mm512_set1_ps(pr[size_t(i) * BK + j]);
                a[i][0] = _mm512_fmadd_ps(pv, v0, a[i][0]);
                a[i][1] = _mm512_fmadd_ps(pv, v1, a[i][1]);
                a[i][2] = _mm512_fmadd_ps(pv, v2, a[i][2]);
                a[i][3] = _mm512_fmadd_ps(pv, v3, a[i][3]);
              }
            }
            for (int i = 0; i < 4; ++i) {
              float* op = ob.data() + size_t(r0 + i) * D + dc;
              for (int cc = 0; cc < 4; ++cc) _mm512_storeu_ps(op + cc * 16, a[i][cc]);
            }
          }
      }
      for (int i = 0; i < nt; ++i)  // normalize, gate
        for (int r = 0; r < rep; ++r) {
          const int hq = h * rep + r, row = i * rep + r;
          const float inv = 1.f / l[row];
          const float* gate = Q + size_t(t0 + i) * ldq + size_t(hq) * 2 * D + D;
          const float* src = ob.data() + size_t(row) * D;
          float* out = O + size_t(t0 + i) * ldo + size_t(hq) * D;
          for (int d = 0; d < D; ++d) out[d] = src[d] * inv / (1.f + std::exp(-gate[d]));
        }
    }
  }
}

void QsaLayer::attn_gpu(QsaCache& c, const float* I, int ldi, int p0, int Td, int T) {
  const int smax = gpu->smax();
  uint32_t* const cnt = gpu->cnt();
  uint32_t* const sbuf = gpu->sel();
  // batches of queries: the CPU selects the next batch while the GPU attends the last one
  constexpr int kBatch = 256;
  double sel_us = 0;
  const int bs = std::max(kBatch, (T - Td + 15) / 16);  // at most 16 submits
  // indexer scores on the GPU too (qsa_index.hlsl), the top-k on the CPU: the GPU scores batch
  // i + 1 while the CPU picks the tokens of batch i, then attends batch i
  const int G = d_.ratio, Di = d_.idim;
  const bool idx_gpu = Di == 128;  // qsa_index.hlsl is written for this indexer head size
  if (idx_gpu && Td < T) {
    const int gall = (p0 + T) / G;
    if (gall > 0) std::memcpy(gpu->idx_keys(size_t(gall) * Di), c.ikeys_.data(), sizeof(float) * size_t(gall) * Di);
    std::memcpy(gpu->idx_q(size_t(T) * ldi), I, sizeof(float) * size_t(T) * ldi);
    gpu->idx_scores(0, size_t(bs) * std::max(gall, 1)), gpu->idx_scores(1, size_t(bs) * std::max(gall, 1));
    const float inv = 1.f / std::sqrt(float(Di));
    std::vector<int> starts;
    for (int b0 = Td; b0 < T; b0 += bs) starts.push_back(b0);
    auto score = [&](int i) {
      const int b0 = starts[i], b1 = std::min(T, b0 + bs);
      return gpu->submit_scores(i % 2, b0, b1 - b0, ldi, d_.ihq, (p0 + b1) / G, p0 + b0 + 1, G, inv);
    };
    uint64_t v = score(0);
    for (int i = 0; i < int(starts.size()); ++i) {
      const int b0 = starts[i], b1 = std::min(T, b0 + bs), gmax = (p0 + b1) / G;
      const auto ts = clk::now();
      gpu->wait_value(v);
      if (i + 1 < int(starts.size())) v = score(i + 1);
      const float* sc = gpu->idx_scores(i % 2, 0);
      long long total = 0;
#pragma omp parallel num_threads(threads_) reduction(+ : total)
      {
        std::vector<int> sel, order;
#pragma omp for schedule(dynamic, 4)
        for (int t = b0; t < b1; ++t) {
          choose_tokens(p0 + t + 1, sc + size_t(t - b0) * gmax, order, sel);
          if (int(sel.size()) > smax) std::abort();
          std::copy(sel.begin(), sel.end(), sbuf + size_t(t) * smax);
          cnt[t] = uint32_t(sel.size());
          total += long long(sel.size());
        }
      }
      timing.selected += total;
      sel_us += us_since(ts) * threads_;
      gpu->submit(c.gpu_kv(), b0, b1, c.cap_);
    }
  }
  for (int b0 = idx_gpu ? T : Td; b0 < T; b0 += bs) {  // indexer scores on the CPU
    const int b1 = std::min(T, b0 + bs);
    const auto ts = clk::now();
    timing.selected += select_batch(c, p0, b0, b1, I, ldi, sbuf, smax, cnt);
    sel_us += us_since(ts) * threads_;
    gpu->submit(c.gpu_kv(), b0, b1, c.cap_);
  }
  timing.index += sel_us / threads_;
  std::vector<float>().swap(bscore_);
  if (Td > 0) {  // meanwhile the queries that see every earlier position, on the CPU (blocked attention)
    attn_dense(c, gpu->q(), d_.hq * 2 * d_.d, p0, Td, gpu->out(), d_.hq * d_.d);
    std::vector<float>().swap(kt_), std::vector<float>().swap(vf_);
  }
  {  // the team sleeps in the kernel (spinning workers would take the SoC's power from the iGPU)
    const int nt = std::max(threads_, omp_get_max_threads());
#pragma omp parallel num_threads(nt)
    gpu->wait();
  }
  gpu->finish();
  gpu_us += gpu->last_gpu_us;
}

void QsaLayer::forward(const float* x, int T, QsaCache& c, float* y) {
  if (T == 1) return decode(x, c, y);
  // Chunk: q/k/v/indexer projections and o_proj as GEMMs over the T tokens; the causal
  // selection + attention per token (each token sees the cache up to itself).
  const int D = d_.d, Hq = d_.hq, Hkv = d_.hkv, Di = d_.idim, H = d_.hidden;
  const int NQ = Hq * 2 * D, NK = Hkv * D, NI = (d_.ihq + 1) * Di, NO = Hq * D;
  auto t0 = clk::now();
  // the attention on the iGPU: q rows and the output in its memory
  const bool on_gpu = gpu && !exact_gemv && T >= 16 && T <= gpu->max_t() && c.gpu_kv() >= 0;
  std::vector<float> Qv(on_gpu ? 0 : size_t(T) * NQ), K(size_t(T) * NK), V(size_t(T) * NK), I(size_t(T) * NI),
      Ov(on_gpu ? 0 : size_t(T) * NO);
  float* const Qp = on_gpu ? gpu->q() : Qv.data();
  float* const Op = on_gpu ? gpu->out() : Ov.data();
  // q on the offload (if any) while the CPU does k, v and the indexer
  const DenseOffload::Job job{w_.q, NQ, Qp};
  const bool off = !exact_gemv && dense && dense->start(&job, 1, H, x, T);
  if (exact_gemv) {
    q4nx_gemm_ref(w_.q, NQ, H, x, H, T, Qp, NQ);
    q4nx_gemm_ref(w_.k, NK, H, x, H, T, K.data(), NK);
    q4nx_gemm_ref(w_.v, NK, H, x, H, T, V.data(), NK);
    q4nx_gemm_ref(w_.idx, NI, H, x, H, T, I.data(), NI);
  } else {
    Q8Mat xq(T, H);
    xq.quantize(x, T, H, threads_);
    if (!off) q4nx_gemm(w_.q, NQ, H, xq, 0, T, Qp, NQ, threads_);
    q4nx_gemm(w_.k, NK, H, xq, 0, T, K.data(), NK, threads_);
    q4nx_gemm(w_.v, NK, H, xq, 0, T, V.data(), NK, threads_);
    q4nx_gemm(w_.idx, NI, H, xq, 0, T, I.data(), NI, threads_);
  }
  if (off) dense->wait();
  timing.proj += us_since(t0);
  if (T >= 16 && !exact_gemv) {
    // prefill: prepare every token in order (cache, indexer keys), then attend in parallel:
    // queries that see every earlier position as blocked (flash) attention, the rest per token
    for (int t = 0; t < T; ++t)
      prep_token(c, Qp + size_t(t) * NQ, K.data() + size_t(t) * NK, V.data() + size_t(t) * NK, I.data() + size_t(t) * NI);
    t0 = clk::now();
    const int p0 = c.n_ - T, G = d_.ratio, gb = d_.budget / G;
    // query at position n-1 selects nothing iff n / G <= gb
    const int Td = std::clamp((gb + 1) * G - 1 - p0, 0, T);
    if (on_gpu) {
      attn_gpu(c, I.data(), NI, p0, Td, T);
    } else if (Td > 0) {
      attn_dense(c, Qp, NQ, p0, Td, Op, NO);
      std::vector<float>().swap(kt_), std::vector<float>().swap(vf_);  // ~8 MB per layer at 2k tokens
    }
    for (int t = 0; t < Td; ++t) timing.selected += p0 + t + 1;
    double sel_us = 0;  // selection time summed over threads
    if (!on_gpu && Td < T) {
#pragma omp parallel num_threads(threads_)
      {
        std::vector<int> sel, order;
        std::vector<float> gscore, sc(size_t(Hq / Hkv) * (d_.budget + G));
#pragma omp for schedule(dynamic, 4)
        for (int t = Td; t < T; ++t) {
          const int n = p0 + t + 1;
          const auto ts = clk::now();
          select_tokens(c, n, I.data() + size_t(t) * NI, sel, order, gscore, false);
          const double us = us_since(ts);
#pragma omp atomic
          sel_us += us;
          attend_one(c, Qp + size_t(t) * NQ, sel.data(), int(sel.size()), Op + size_t(t) * NO, sc.data());
#pragma omp atomic
          timing.selected += long long(sel.size());
        }
      }
    }
    timing.index += sel_us / threads_;  // ~ its share of the wall time (also inside attn)
    timing.attn += us_since(t0);
  } else
  for (int t = 0; t < T; ++t) {
    std::copy_n(Qp + size_t(t) * NQ, NQ, qg_.data());
    std::copy_n(K.data() + size_t(t) * NK, NK, k_.data());
    std::copy_n(V.data() + size_t(t) * NK, NK, v_.data());
    std::copy_n(I.data() + size_t(t) * NI, NI, iqk_.data());
    token_core(c);
    std::copy_n(o_.data(), NO, Op + size_t(t) * NO);
  }
  t0 = clk::now();
  if (exact_gemv) {
    q4nx_gemm_ref(w_.o, H, NO, Op, NO, T, y, H);
  } else if (!(dense && dense->gemm(w_.o, H, NO, Op, T, y))) {
    Q8Mat oq(T, NO);
    oq.quantize(Op, T, NO, threads_);
    q4nx_gemm(w_.o, H, NO, oq, 0, T, y, H, threads_);
  }
  timing.proj_out += us_since(t0);
  timing.tokens += T;
}

}  // namespace xe
