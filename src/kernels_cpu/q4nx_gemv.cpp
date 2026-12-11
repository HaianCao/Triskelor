// q4nx_gemv.cpp - see q4nx_gemv.h.
//
// VNNI path. For a fixed half-block (16 outputs n) and 4 consecutive k, the codes are
// 32 contiguous bytes: byte kk*8 + j holds code(k+kk, 2j) low and code(k+kk, 2j+1) high.
// Split the nibbles into 64 bytes [lo 32 | hi 32], then one vpermb puts output n's
// 4 codes into 32-bit lane n, ready for vpdpbusd against the 4 int8 x values
// broadcast to every lane. 8 such steps cover a group of 32 k; the int32 sums are then
// scaled per (group, n):  y[n] += scale*dx*acc + min*sum(x of the group).
#include "q4nx_gemv.h"

#include <immintrin.h>
#include <intrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <map>
#include <mutex>

namespace xe {

namespace {
struct Range {
  size_t end;
  int group;
};
std::map<uintptr_t, Range>& registry() {
  static std::map<uintptr_t, Range> r;
  return r;
}
inline int resolve(const void* w, int group) { return group ? group : q4nx_group(w); }

struct ImxAcc {
  int k = 0;
  long long rows = 0;
  std::vector<double> s;
};
std::mutex g_imx_mu;
std::map<const uint8_t*, ImxAcc>& imx_map() {
  static std::map<const uint8_t*, ImxAcc> m;
  return m;
}
}  // namespace

void q4nx_register(const void* base, size_t bytes, int group) {
  registry()[uintptr_t(base)] = {uintptr_t(base) + bytes, group};
}

int q4nx_group(const void* w) {
  const auto& r = registry();
  if (r.empty()) return 32;
  thread_local uintptr_t lo = 1, hi = 0;
  thread_local int last = 32;
  const uintptr_t a = uintptr_t(w);
  if (a >= lo && a < hi) return last;
  auto it = r.upper_bound(a);
  if (it == r.begin()) return 32;
  --it;
  if (a >= it->second.end) return 32;
  lo = it->first, hi = it->second.end, last = it->second.group;
  return last;
}

bool q4nx_imatrix_on() {
  static const bool on = std::getenv("XE_IMATRIX_DENSE") != nullptr;
  return on;
}

std::vector<DenseImatrix> q4nx_imatrix_entries() {
  std::vector<DenseImatrix> v;
  for (const auto& [w, a] : imx_map()) v.push_back({w, a.k, a.rows, a.s.data()});
  return v;
}

Q8Buf::Q8Buf(int k) {
  v_.k = k;
  v_.q = static_cast<int8_t*>(_aligned_malloc(size_t(k), 64));
  v_.d = static_cast<float*>(_aligned_malloc(sizeof(float) * (k / kQ4Group), 64));
  v_.sum = static_cast<float*>(_aligned_malloc(sizeof(float) * (k / kQ4Group), 64));
}

Q8Buf::~Q8Buf() {
  _aligned_free(v_.q);
  _aligned_free(v_.d);
  _aligned_free(v_.sum);
}

void quantize_q8(const float* x, Q8Vec& out) {
  // AVX-512: per group of 32, two vectors; rounding = round-to-nearest-even, like lrintf.
  const int G = out.k / kQ4Group;
  const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
  for (int g = 0; g < G; ++g) {
    const __m512 v0 = _mm512_loadu_ps(x + g * kQ4Group), v1 = _mm512_loadu_ps(x + g * kQ4Group + 16);
    const float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_and_ps(v0, absmask), _mm512_and_ps(v1, absmask)));
    const float d = amax / 127.f, inv = d > 0.f ? 1.f / d : 0.f;
    const __m512 iv = _mm512_set1_ps(inv);
    const __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, iv)), q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, iv));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.q + g * kQ4Group), _mm512_cvtsepi32_epi8(q0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.q + g * kQ4Group + 16), _mm512_cvtsepi32_epi8(q1));
    out.d[g] = d;
    // Sum of the *quantized* x (d * sum q), not of the float x: then the min term sees the same
    // x as the scale term, and the int8 error becomes w_deq . (xq - x) with w centred, instead of
    // scale*code . (xq - x) with codes all >= 0 (about 3x smaller on real activations).
    out.sum[g] = d * float(_mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1)));
  }
}

namespace {

bool cpu_has_vnni_vbmi() {
  int r[4];
  __cpuidex(r, 7, 0);
  const bool avx512f = (r[1] >> 16) & 1, avx512bw = (r[1] >> 30) & 1;
  const bool vbmi = (r[2] >> 1) & 1, vnni = (r[2] >> 11) & 1;
  return avx512f && avx512bw && vbmi && vnni;
}

const bool kFast = cpu_has_vnni_vbmi();

// One output block (32 outputs) over all K/256 blocks.
// software prefetch of the block this many ahead: one thread streams ~24 GB/s with it, ~9 without
// (bench_gemv; the hardware prefetcher does not keep up with the kernel); 8 threads ~50 GB/s
constexpr int kPfDist = 2;
void block_row_avx512(const uint8_t* row, int kblocks, const Q8Vec& x, float* y, int gs) {
  const size_t bb = q4nx_block_bytes(32 << gs);
  alignas(64) static const uint8_t kPermBytes[64] = {
#define P(n, kk) uint8_t(((n) & 1 ? 32 : 0) + (kk) * 8 + (n) / 2)
#define L(n) P(n, 0), P(n, 1), P(n, 2), P(n, 3)
      L(0), L(1), L(2), L(3), L(4), L(5), L(6), L(7), L(8), L(9), L(10), L(11), L(12), L(13), L(14), L(15)
#undef L
#undef P
  };
  const __m512i perm = _mm512_load_si512(kPermBytes);
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  __m512 y0 = _mm512_setzero_ps(), y1 = _mm512_setzero_ps();
  for (int kb = 0; kb < kblocks; ++kb) {
    const uint8_t* blk = row + size_t(kb) * bb;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* mn = sc + (8 >> gs) * kQ4M;
    const uint8_t* codes = blk + (1024 >> gs);
    for (int g = 0; g < 8; ++g) {
      if (kb + kPfDist < kblocks) {  // the block kPfDist ahead, an eighth of it per g
        const char* pf = reinterpret_cast<const char*>(row + size_t(kb + kPfDist) * bb) + size_t(g) * (bb / 8);
        for (size_t o = 0; o < bb / 8; o += 64) _mm_prefetch(pf + o, _MM_HINT_T0);
      }
      const int kbase = kb * kQ4K + g * kQ4Group;
      const int8_t* xq = x.q + kbase;
      const __m512 dx = _mm512_set1_ps(x.d[kb * 8 + g]);
      const __m512 xs = _mm512_set1_ps(x.sum[kb * 8 + g]);
      for (int nh = 0; nh < 2; ++nh) {
        const uint8_t* c = codes + size_t(nh * kQ4K + g * kQ4Group) * 8;
        __m512i acc = _mm512_setzero_si512();
        for (int s = 0; s < 8; ++s) {
          const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 32 * s));
          const __m256i lo = _mm256_and_si256(v, m4);
          const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
          const __m512i a = _mm512_permutexvar_epi8(perm, _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
          int32_t xw;
          std::memcpy(&xw, xq + 4 * s, 4);
          acc = _mm512_dpbusd_epi32(acc, a, _mm512_set1_epi32(xw));
        }
        const __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc + (g >> gs) * kQ4M + nh * 16));
        const __m256i mb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn + (g >> gs) * kQ4M + nh * 16));
        const __m512 sf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
        const __m512 mf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(mb), 16));
        __m512& yy = nh ? y1 : y0;
        yy = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(sf, dx), yy);
        yy = _mm512_fmadd_ps(mf, xs, yy);
      }
    }
  }
  _mm512_storeu_ps(y, y0);
  _mm512_storeu_ps(y + 16, y1);
}

// Same arithmetic, scalar (CPUs without VBMI/VNNI).
void block_row_scalar(const uint8_t* row, int kblocks, const Q8Vec& x, float* y, int gs) {
  const size_t bb = q4nx_block_bytes(32 << gs);
  for (int n = 0; n < kQ4M; ++n) y[n] = 0.f;
  for (int kb = 0; kb < kblocks; ++kb) {
    const uint8_t* blk = row + size_t(kb) * bb;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* mn = sc + (8 >> gs) * kQ4M;
    const uint8_t* codes = blk + (1024 >> gs);
    for (int g = 0; g < 8; ++g) {
      const int kbase = kb * kQ4K + g * kQ4Group;
      for (int n = 0; n < kQ4M; ++n) {
        int acc = 0;
        for (int j = 0; j < kQ4Group; ++j) {
          const int k = g * kQ4Group + j;
          const size_t i = size_t((n / 16) * kQ4K + k) * 16 + n % 16;
          const int code = (i & 1) ? codes[i / 2] >> 4 : codes[i / 2] & 15;
          acc += code * x.q[kbase + j];
        }
        y[n] += bf16_to_f32(sc[(g >> gs) * kQ4M + n]) * x.d[kb * 8 + g] * float(acc) +
                bf16_to_f32(mn[(g >> gs) * kQ4M + n]) * x.sum[kb * 8 + g];
      }
    }
  }
}

constexpr int kTile = 32;  // activation rows per tile in the GEMM kernel

// One output block (32 outputs) for `nt` <= kTile activation rows.
void block_rows_multi_avx512(const uint8_t* row, int kblocks, const Q8Mat& X, int r0, int nt, float* Y, int ldy, int nb,
                             int gs) {
  const size_t bb = q4nx_block_bytes(32 << gs);
  alignas(64) static const uint8_t kPermBytes[64] = {
#define P(n, kk) uint8_t(((n) & 1 ? 32 : 0) + (kk) * 8 + (n) / 2)
#define L(n) P(n, 0), P(n, 1), P(n, 2), P(n, 3)
      L(0), L(1), L(2), L(3), L(4), L(5), L(6), L(7), L(8), L(9), L(10), L(11), L(12), L(13), L(14), L(15)
#undef L
#undef P
  };
  const __m512i perm = _mm512_load_si512(kPermBytes);
  const __m256i m4 = _mm256_set1_epi8(0x0F);
  alignas(64) float yacc[kTile][kQ4M];
  for (int t = 0; t < nt; ++t)
    for (int j = 0; j < kQ4M; ++j) yacc[t][j] = 0.f;
  const int k = X.k(), G = k / kQ4Group;
  const Q8Vec x0 = X.row(r0);
  for (int kb = 0; kb < kblocks; ++kb) {
    const uint8_t* blk = row + size_t(kb) * bb;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
    const uint16_t* mn = sc + (8 >> gs) * kQ4M;
    const uint8_t* codes = blk + (1024 >> gs);
    for (int g = 0; g < 8; ++g) {
      const int kbase = kb * kQ4K + g * kQ4Group, gi = kb * 8 + g;
      for (int nh = 0; nh < 2; ++nh) {
        const uint8_t* c = codes + size_t(nh * kQ4K + g * kQ4Group) * 8;
        __m512i a[8];
        for (int s = 0; s < 8; ++s) {
          const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + 32 * s));
          const __m256i lo = _mm256_and_si256(v, m4);
          const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
          a[s] = _mm512_permutexvar_epi8(perm, _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1));
        }
        const __m256i sb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sc + (g >> gs) * kQ4M + nh * 16));
        const __m256i mb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(mn + (g >> gs) * kQ4M + nh * 16));
        const __m512 sf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(sb), 16));
        const __m512 mf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(mb), 16));
        const __m512 sfn = sf;
        auto finish = [&](int t, __m512i acc) {
          const __m512 dx = _mm512_set1_ps(x0.d[size_t(t) * G + gi]);
          const __m512 xs = _mm512_set1_ps(x0.sum[size_t(t) * G + gi]);
          __m512 y = _mm512_load_ps(&yacc[t][nh * 16]);
          y = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(sfn, dx), y);
          y = _mm512_fmadd_ps(mf, xs, y);
          _mm512_store_ps(&yacc[t][nh * 16], y);
        };
        int t = 0;
        for (; t + 4 <= nt; t += 4) {  // 4 independent dpbusd chains hide the instruction latency
          const int8_t* xq = x0.q + size_t(t) * k + kbase;
          __m512i c0 = _mm512_setzero_si512(), c1 = c0, c2 = c0, c3 = c0;
          for (int s = 0; s < 8; ++s) {
            int32_t w0, w1, w2, w3;
            std::memcpy(&w0, xq + 4 * s, 4);
            std::memcpy(&w1, xq + k + 4 * s, 4);
            std::memcpy(&w2, xq + 2 * size_t(k) + 4 * s, 4);
            std::memcpy(&w3, xq + 3 * size_t(k) + 4 * s, 4);
            c0 = _mm512_dpbusd_epi32(c0, a[s], _mm512_set1_epi32(w0));
            c1 = _mm512_dpbusd_epi32(c1, a[s], _mm512_set1_epi32(w1));
            c2 = _mm512_dpbusd_epi32(c2, a[s], _mm512_set1_epi32(w2));
            c3 = _mm512_dpbusd_epi32(c3, a[s], _mm512_set1_epi32(w3));
          }
          finish(t, c0), finish(t + 1, c1), finish(t + 2, c2), finish(t + 3, c3);
        }
        for (; t < nt; ++t) {
          const int8_t* xq = x0.q + size_t(t) * k + kbase;
          __m512i acc = _mm512_setzero_si512();
          for (int s = 0; s < 8; ++s) {
            int32_t xw;
            std::memcpy(&xw, xq + 4 * s, 4);
            acc = _mm512_dpbusd_epi32(acc, a[s], _mm512_set1_epi32(xw));
          }
          finish(t, acc);
        }
      }
    }
  }
  for (int t = 0; t < nt; ++t) std::memcpy(Y + size_t(t) * ldy + size_t(nb) * kQ4M, yacc[t], sizeof(float) * kQ4M);
}

}  // namespace

void q4nx_gemv_blocks(const uint8_t* w, int k, const Q8Vec& x, float* y, int nb0, int nb1, int group) {
  group = resolve(w, group);
  const int kblocks = k / kQ4K, gs = group == 64;
  const size_t row_bytes = size_t(kblocks) * q4nx_block_bytes(group);
  for (int nb = nb0; nb < nb1; ++nb) {
    if (kblocks < kPfDist && nb + 1 < nb1) {  // short rows: the next block row (inside a row the kernel prefetches)
      const char* pf = reinterpret_cast<const char*>(w + size_t(nb + 1) * row_bytes);
      for (size_t o = 0; o < row_bytes; o += 64) _mm_prefetch(pf + o, _MM_HINT_T0);
    }
    if (kFast)
      block_row_avx512(w + nb * row_bytes, kblocks, x, y + nb * kQ4M, gs);
    else
      block_row_scalar(w + nb * row_bytes, kblocks, x, y + nb * kQ4M, gs);
  }
}

void q4nx_gemv(const uint8_t* w, int n, int k, const Q8Vec& x, float* y, int threads, int group) {
  group = resolve(w, group);
  const int nblocks = n / kQ4M, kblocks = k / kQ4K, gs = group == 64;
  const size_t row_bytes = size_t(kblocks) * q4nx_block_bytes(group);
  const int nt = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int nb = 0; nb < nblocks; ++nb) {
    if (kFast)
      block_row_avx512(w + nb * row_bytes, kblocks, x, y + nb * kQ4M, gs);
    else
      block_row_scalar(w + nb * row_bytes, kblocks, x, y + nb * kQ4M, gs);
  }
}


Q8Mat::Q8Mat(int max_rows, int k) : max_rows_(max_rows), k_(k) {
  q_ = static_cast<int8_t*>(_aligned_malloc(size_t(max_rows) * k, 64));
  d_ = static_cast<float*>(_aligned_malloc(sizeof(float) * size_t(max_rows) * (k / kQ4Group), 64));
  s_ = static_cast<float*>(_aligned_malloc(sizeof(float) * size_t(max_rows) * (k / kQ4Group), 64));
}

Q8Mat::~Q8Mat() {
  _aligned_free(q_);
  _aligned_free(d_);
  _aligned_free(s_);
}

void Q8Mat::quantize(const float* X, int rows, int ldx, int threads) {
  const int nt = threads > 0 ? threads : omp_get_max_threads();
#pragma omp parallel for num_threads(nt) schedule(static) if (rows > 1)
  for (int r = 0; r < rows; ++r) {
    Q8Vec v = row(r);
    quantize_q8(X + size_t(r) * ldx, v);
  }
}

void Q8Mat::copy_row(int dst_row, const Q8Mat& src, int src_row) {
  const Q8Vec a = src.row(src_row), b = row(dst_row);
  std::memcpy(b.q, a.q, size_t(k_));
  std::memcpy(b.d, a.d, sizeof(float) * (k_ / kQ4Group));
  std::memcpy(b.sum, a.sum, sizeof(float) * (k_ / kQ4Group));
}

void q4nx_gemm_blocks(const uint8_t* w, int k, const Q8Mat& X, int r0, int rows, float* Y, int ldy, int nb0, int nb1,
                      int group) {
  group = resolve(w, group);
  const int kblocks = k / kQ4K, gs = group == 64;
  const size_t row_bytes = size_t(kblocks) * q4nx_block_bytes(group);
  for (int nb = nb0; nb < nb1; ++nb)
    for (int t0 = 0; t0 < rows; t0 += kTile) {
      const int nt = std::min(kTile, rows - t0);
      if (kFast) {
        block_rows_multi_avx512(w + nb * row_bytes, kblocks, X, r0 + t0, nt, Y + size_t(t0) * ldy, ldy, nb, gs);
      } else {
        for (int t = 0; t < nt; ++t) block_row_scalar(w + nb * row_bytes, kblocks, X.row(r0 + t0 + t), Y + size_t(t0 + t) * ldy + nb * kQ4M, gs);
      }
    }
}

void q4nx_gemm(const uint8_t* w, int n, int k, const Q8Mat& X, int r0, int rows, float* Y, int ldy, int threads, int group) {
  if (rows <= 0) return;
  group = resolve(w, group);
  if (q4nx_imatrix_on()) {  // sum of x^2 per input column (x as quantized: q * d)
    std::vector<double> s(k, 0.0);
    for (int r = 0; r < rows; ++r) {
      const Q8Vec v = X.row(r0 + r);
      for (int c = 0; c < k; ++c) {
        const double x = double(v.q[c]) * v.d[c / kQ4Group];
        s[c] += x * x;
      }
    }
    std::lock_guard<std::mutex> lk(g_imx_mu);
    ImxAcc& a = imx_map()[w];
    if (a.s.empty()) a.k = k, a.s.assign(k, 0.0);
    if (a.k == k) {
      for (int c = 0; c < k; ++c) a.s[c] += s[c];
      a.rows += rows;
    }
  }
  const int nblocks = n / kQ4M, tiles = (rows + kTile - 1) / kTile;
  const int nt = threads > 0 ? threads : omp_get_max_threads();
  // work item = (output block, row tile): the rows of one tile share each unpacked weight
#pragma omp parallel for num_threads(nt) schedule(static)
  for (int it = 0; it < nblocks * tiles; ++it) {
    const int nb = it / tiles, t0 = (it % tiles) * kTile;
    q4nx_gemm_blocks(w, k, X, r0 + t0, std::min(kTile, rows - t0), Y + size_t(t0) * ldy, ldy, nb, nb + 1, group);
  }
}

void q4nx_gemm_ref(const uint8_t* w, int n, int k, const float* X, int ldx, int rows, float* Y, int ldy, int group) {
  for (int r = 0; r < rows; ++r) q4nx_gemv_ref(w, n, k, X + size_t(r) * ldx, Y + size_t(r) * ldy, group);
}

void q4nx_gemv_ref(const uint8_t* w, int n, int k, const float* x, float* y, int group) {
  group = resolve(w, group);
  const int kblocks = k / kQ4K, gs = group == 64;
  const size_t bb = q4nx_block_bytes(group);
  for (int r = 0; r < n; ++r) {
    const int nb = r / kQ4M, m = r % kQ4M;
    double acc = 0;
    for (int kb = 0; kb < kblocks; ++kb) {
      const uint8_t* blk = w + (size_t(nb) * kblocks + kb) * bb;
      const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk);
      const uint16_t* mn = sc + (8 >> gs) * kQ4M;
      const uint8_t* codes = blk + (1024 >> gs);
      for (int kk = 0; kk < kQ4K; ++kk) {
        const int g = kk / kQ4Group;
        const size_t i = size_t((m / 16) * kQ4K + kk) * 16 + m % 16;
        const int code = (i & 1) ? codes[i / 2] >> 4 : codes[i / 2] & 15;
        const float wv = bf16_to_f32(mn[(g >> gs) * kQ4M + m]) + bf16_to_f32(sc[(g >> gs) * kQ4M + m]) * float(code);
        acc += double(wv) * x[kb * kQ4K + kk];
      }
    }
    y[r] = float(acc);
  }
}

void bf16_gemm(const uint16_t* w, int n, int k, const float* X, int ldx, int T, float* Y, int ldy) {
  auto wf16 = [](const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
  };
  const int k16 = k / 16 * 16;
  int t0 = 0;
  for (; t0 + 4 <= T; t0 += 4) {
    const float* x0 = X + size_t(t0) * ldx;
    int r = 0;
    for (; r + 2 <= n; r += 2) {  // 2 rows x 4 tokens, each sum in bf16_gemv's order
      const uint16_t* w0 = w + size_t(r) * k;
      const uint16_t* w1 = w0 + k;
      __m512 a[2][4];
      for (int i = 0; i < 2; ++i)
        for (int t = 0; t < 4; ++t) a[i][t] = _mm512_setzero_ps();
      for (int j = 0; j < k16; j += 16) {
        const __m512 v0 = wf16(w0 + j), v1 = wf16(w1 + j);
        for (int t = 0; t < 4; ++t) {
          const __m512 xv = _mm512_loadu_ps(x0 + size_t(t) * ldx + j);
          a[0][t] = _mm512_fmadd_ps(v0, xv, a[0][t]);
          a[1][t] = _mm512_fmadd_ps(v1, xv, a[1][t]);
        }
      }
      for (int i = 0; i < 2; ++i)
        for (int t = 0; t < 4; ++t) {
          float s = _mm512_reduce_add_ps(a[i][t]);
          const uint16_t* wr = i ? w1 : w0;
          const float* xt = x0 + size_t(t) * ldx;
          for (int j = k16; j < k; ++j) s += bf16_to_f32(wr[j]) * xt[j];
          Y[size_t(t0 + t) * ldy + r + i] = s;
        }
    }
    for (; r < n; ++r)
      for (int t = 0; t < 4; ++t) bf16_gemv(w + size_t(r) * k, 1, k, x0 + size_t(t) * ldx, Y + size_t(t0 + t) * ldy + r);
  }
  for (; t0 < T; ++t0) bf16_gemv(w, n, k, X + size_t(t0) * ldx, Y + size_t(t0) * ldy);
}

void bf16_gemv(const uint16_t* w, int n, int k, const float* x, float* y) {
  for (int r = 0; r < n; ++r) {
    const uint16_t* wr = w + size_t(r) * k;
    __m512 acc = _mm512_setzero_ps();
    int j = 0;
    for (; j + 16 <= k; j += 16) {
      const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + j));
      const __m512 wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(b), 16));
      acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(x + j), acc);
    }
    float s = _mm512_reduce_add_ps(acc);
    for (; j < k; ++j) s += bf16_to_f32(wr[j]) * x[j];
    y[r] = s;
  }
}

}  // namespace xe
