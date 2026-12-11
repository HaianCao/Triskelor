// gdn.cpp - see gdn.h.
#include "gdn.h"

#include "../gpu/igpu_gdn.h"
#include "../kernels_cpu/vmath.h"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>

namespace xe {

namespace {
using clk = std::chrono::steady_clock;
double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

// One head's gated delta rule step (dv = 128, AVX-512): S [dk][128] decayed, S^T k, rank-1 update,
// o = S^T q. Used by mix_token and mix_tokens alike, so decode and verify stay bit-identical.
inline void delta_head128(float* S, int dk, const float* kh, const float* qh, const float* vh, float decay, float beta,
                          float* o) {
  __m512 m[8], ov[8];
  const __m512 dc = _mm512_set1_ps(decay);
  for (int u = 0; u < 8; ++u) m[u] = _mm512_setzero_ps(), ov[u] = _mm512_setzero_ps();
  for (int i = 0; i < dk; ++i) {
    float* Si = S + size_t(i) * 128;
    const __m512 ki = _mm512_set1_ps(kh[i]);
    for (int u = 0; u < 8; ++u) {
      const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(Si + 16 * u), dc);
      _mm512_storeu_ps(Si + 16 * u, x);
      m[u] = _mm512_fmadd_ps(x, ki, m[u]);
    }
  }
  const __m512 bt = _mm512_set1_ps(beta);
  for (int u = 0; u < 8; ++u) m[u] = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(vh + 16 * u), m[u]), bt);  // delta
  for (int i = 0; i < dk; ++i) {
    float* Si = S + size_t(i) * 128;
    const __m512 ki = _mm512_set1_ps(kh[i]), qi = _mm512_set1_ps(qh[i]);
    for (int u = 0; u < 8; ++u) {
      const __m512 x = _mm512_fmadd_ps(ki, m[u], _mm512_loadu_ps(Si + 16 * u));
      _mm512_storeu_ps(Si + 16 * u, x);
      ov[u] = _mm512_fmadd_ps(x, qi, ov[u]);
    }
  }
  for (int u = 0; u < 8; ++u) _mm512_storeu_ps(o + 16 * u, ov[u]);
}

// C[R rows][16*NW cols] += A[R][K] * B[K][..], row-major with leading dimensions in floats.
template <int R, int NW>
inline void mm_tile(int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
  __m512 c[R][NW];
  for (int r = 0; r < R; ++r)
    for (int w = 0; w < NW; ++w) c[r][w] = _mm512_loadu_ps(C + size_t(r) * ldc + 16 * w);
  for (int k = 0; k < K; ++k) {
    __m512 b[NW];
    for (int w = 0; w < NW; ++w) b[w] = _mm512_loadu_ps(B + size_t(k) * ldb + 16 * w);
    for (int r = 0; r < R; ++r) {
      const __m512 a = _mm512_set1_ps(A[size_t(r) * lda + k]);
      for (int w = 0; w < NW; ++w) c[r][w] = _mm512_fmadd_ps(a, b[w], c[r][w]);
    }
  }
  for (int r = 0; r < R; ++r)
    for (int w = 0; w < NW; ++w) _mm512_storeu_ps(C + size_t(r) * ldc + 16 * w, c[r][w]);
}

// C[M][N] += A[M][K] B[K][N]; N a multiple of 16. Single thread.
void mm_acc(int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
  int m = 0;
  for (; m + 4 <= M; m += 4) {
    int n = 0;
    for (; n + 64 <= N; n += 64) mm_tile<4, 4>(K, A + size_t(m) * lda, lda, B + n, ldb, C + size_t(m) * ldc + n, ldc);
    for (; n < N; n += 16) mm_tile<4, 1>(K, A + size_t(m) * lda, lda, B + n, ldb, C + size_t(m) * ldc + n, ldc);
  }
  for (; m < M; ++m) {
    int n = 0;
    for (; n + 64 <= N; n += 64) mm_tile<1, 4>(K, A + size_t(m) * lda, lda, B + n, ldb, C + size_t(m) * ldc + n, ldc);
    for (; n < N; n += 16) mm_tile<1, 1>(K, A + size_t(m) * lda, lda, B + n, ldb, C + size_t(m) * ldc + n, ldc);
  }
}
}  // namespace

void GdnState::reset() {
  std::fill(conv.begin(), conv.end(), 0.f);
  std::fill(S.begin(), S.end(), 0.f);
}

GdnLayer::GdnLayer(const GdnDims& d, const GdnWeights& w, int threads)
    : d_(d),
      w_(w),
      threads_(threads > 0 ? threads : omp_get_max_threads()),
      qkv_(d.conv_dim()),
      z_(d.value_dim()),
      a_(d.hv),
      b_(d.hv),
      o_(d.value_dim()),
      xq_(d.hidden),
      oq_(d.value_dim()) {}

void GdnLayer::gemv(const uint8_t* w, int n, int k, const float* x, Q8Buf& q, float* y) {
  if (exact_gemv) {
    q4nx_gemv_ref(w, n, k, x, y);
    return;
  }
  quantize_q8(x, q.vec());
  q4nx_gemv(w, n, k, q.vec(), y, threads_);
}

void GdnLayer::mix_token(float* qkv, const float* z, const float* a, const float* b, GdnState& st, float* o_out) {
  const int C = d_.conv_dim(), K = d_.conv_k;
  const int dk = d_.dk, dv = d_.dv, rep = d_.hv / d_.hk;
  auto t0 = clk::now();
  // causal depthwise conv (state rows: oldest first), silu
  float* cs = st.conv.data();
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int c = 0; c < C; ++c) {
    const float* wc = w_.conv + size_t(c) * K;
    float acc = wc[K - 1] * qkv[c];
    for (int j = 0; j < K - 1; ++j) acc += wc[j] * cs[size_t(j) * C + c];
    for (int j = 0; j < K - 2; ++j) cs[size_t(j) * C + c] = cs[size_t(j + 1) * C + c];
    cs[size_t(K - 2) * C + c] = qkv[c];
    qkv[c] = silu(acc);
  }
  // l2-normalize q and k per key head, scale q by 1/sqrt(dk)
  float* q = qkv;
  float* k = q + d_.key_dim();
  const float* v = k + d_.key_dim();
  for (int h = 0; h < d_.hk; ++h) {
    float sq = 0.f, sk = 0.f;
    for (int i = 0; i < dk; ++i) sq += q[h * dk + i] * q[h * dk + i], sk += k[h * dk + i] * k[h * dk + i];
    const float fq = 1.f / std::sqrt(sq + 1e-6f) / std::sqrt(float(dk)), fk = 1.f / std::sqrt(sk + 1e-6f);
    for (int i = 0; i < dk; ++i) q[h * dk + i] *= fq, k[h * dk + i] *= fk;
  }
  timing.conv += us_since(t0);

  // 3. gated delta rule per value head, then gated RMSNorm
  t0 = clk::now();
#pragma omp parallel for num_threads(std::min(threads_, d_.hv)) schedule(static)
  for (int h = 0; h < d_.hv; ++h) {
    const float* qh = q + (h / rep) * dk;
    const float* kh = k + (h / rep) * dk;
    const float* vh = v + size_t(h) * dv;
    float* S = st.S.data() + size_t(h) * dk * dv;
    const float decay = std::exp(-std::exp(w_.a_log[h]) * softplus(a[h] + w_.dt_bias[h]));
    const float beta = sigmoid(b[h]);
    float mem[256], delta[256], o[256];  // dv <= 256
    if (dv == 128) delta_head128(S, dk, kh, qh, vh, decay, beta, o);
    else {
    for (int j = 0; j < dv; ++j) mem[j] = 0.f, o[j] = 0.f;
    for (int i = 0; i < dk; ++i) {  // decay, and S^T k with the decayed state
      float* Si = S + size_t(i) * dv;
      const float ki = kh[i];
      for (int j = 0; j < dv; ++j) {
        Si[j] *= decay;
        mem[j] += Si[j] * ki;
      }
    }
    for (int j = 0; j < dv; ++j) delta[j] = (vh[j] - mem[j]) * beta;
    for (int i = 0; i < dk; ++i) {  // rank-1 update, then S^T q
      float* Si = S + size_t(i) * dv;
      const float ki = kh[i], qi = qh[i];
      for (int j = 0; j < dv; ++j) {
        Si[j] += ki * delta[j];
        o[j] += Si[j] * qi;
      }
    }
    }
    float ss = 0.f;
    for (int j = 0; j < dv; ++j) ss += o[j] * o[j];
    const float r = 1.f / std::sqrt(ss / dv + d_.eps);
    const float* zh = z + size_t(h) * dv;
    float* out = o_out + size_t(h) * dv;
    for (int j = 0; j < dv; ++j) {
      const float g = d_.gate_sigmoid ? sigmoid(zh[j]) : silu(zh[j]);
      out[j] = w_.norm[j] * (o[j] * r) * g;
    }
  }
  timing.recur += us_since(t0);

}

void GdnLayer::mix_tokens(float* qkv, const float* z, const float* ab, int T, GdnState& st, float* o_out,
                          std::vector<GdnState>* hist) {
  const int C = d_.conv_dim(), K = d_.conv_k, KD = d_.key_dim(), VD = d_.value_dim(), HV = d_.hv;
  const int dk = d_.dk, dv = d_.dv, rep = d_.hv / d_.hk;
  auto t0 = clk::now();
  float* cs = st.conv.data();
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int c = 0; c < C; ++c) {
    const float* wc = w_.conv + size_t(c) * K;
    for (int t = 0; t < T; ++t) {
      float* x = qkv + size_t(t) * C;
      float acc = wc[K - 1] * x[c];
      for (int j = 0; j < K - 1; ++j) acc += wc[j] * cs[size_t(j) * C + c];
      for (int j = 0; j < K - 2; ++j) cs[size_t(j) * C + c] = cs[size_t(j + 1) * C + c];
      cs[size_t(K - 2) * C + c] = x[c];
      x[c] = silu(acc);
      if (hist && t < T - 1)
        for (int j = 0; j < K - 1; ++j) (*hist)[t].conv[size_t(j) * C + c] = cs[size_t(j) * C + c];
    }
  }
  for (int t = 0; t < T; ++t) {
    float* q = qkv + size_t(t) * C;
    float* k = q + KD;
    for (int h = 0; h < d_.hk; ++h) {
      float sq = 0.f, sk = 0.f;
      for (int i = 0; i < dk; ++i) sq += q[h * dk + i] * q[h * dk + i], sk += k[h * dk + i] * k[h * dk + i];
      const float fq = 1.f / std::sqrt(sq + 1e-6f) / std::sqrt(float(dk)), fk = 1.f / std::sqrt(sk + 1e-6f);
      for (int i = 0; i < dk; ++i) q[h * dk + i] *= fq, k[h * dk + i] *= fk;
    }
  }
  timing.conv += us_since(t0);

  t0 = clk::now();
#pragma omp parallel for num_threads(std::min(threads_, HV)) schedule(static)
  for (int h = 0; h < HV; ++h) {
    float* S = st.S.data() + size_t(h) * dk * dv;
    for (int t = 0; t < T; ++t) {
      const float* q = qkv + size_t(t) * C;
      const float* qh = q + (h / rep) * dk;
      const float* kh = q + KD + (h / rep) * dk;
      const float* vh = q + 2 * KD + size_t(h) * dv;
      const float* a = ab + size_t(t) * 2 * HV;
      const float* b = a + HV;
      const float decay = std::exp(-std::exp(w_.a_log[h]) * softplus(a[h] + w_.dt_bias[h]));
      const float beta = sigmoid(b[h]);
      float mem[256], delta[256], o[256];  // dv <= 256
      if (dv == 128) delta_head128(S, dk, kh, qh, vh, decay, beta, o);
      else {
      for (int j = 0; j < dv; ++j) mem[j] = 0.f, o[j] = 0.f;
      for (int i = 0; i < dk; ++i) {
        float* Si = S + size_t(i) * dv;
        const float ki = kh[i];
        for (int j = 0; j < dv; ++j) {
          Si[j] *= decay;
          mem[j] += Si[j] * ki;
        }
      }
      for (int j = 0; j < dv; ++j) delta[j] = (vh[j] - mem[j]) * beta;
      for (int i = 0; i < dk; ++i) {
        float* Si = S + size_t(i) * dv;
        const float ki = kh[i], qi = qh[i];
        for (int j = 0; j < dv; ++j) {
          Si[j] += ki * delta[j];
          o[j] += Si[j] * qi;
        }
      }
      }
      float ss = 0.f;
      for (int j = 0; j < dv; ++j) ss += o[j] * o[j];
      const float r = 1.f / std::sqrt(ss / dv + d_.eps);
      const float* zh = z + size_t(t) * VD + size_t(h) * dv;
      float* out = o_out + size_t(t) * VD + size_t(h) * dv;
      for (int j = 0; j < dv; ++j) {
        const float g = d_.gate_sigmoid ? sigmoid(zh[j]) : silu(zh[j]);
        out[j] = w_.norm[j] * (o[j] * r) * g;
      }
      if (hist && t < T - 1) std::copy(S, S + size_t(dk) * dv, (*hist)[t].S.data() + size_t(h) * dk * dv);
    }
  }
  timing.recur += us_since(t0);
}

// Chunked gated delta rule for T tokens (rows of qkv [T][conv_dim], z [T][value_dim], ab [T][2*hv]).
// Within a block of L tokens, with G_t = sum_{i<=t} g_i (log decays, local to the block) and S0 the state
// before the block, the per-token rule unrolls to
//   u_t = beta_t (v_t - e^{G_t} S0^T k_t - sum_{i<t} e^{G_t-G_i} (k_t.k_i) u_i)     (triangular solve)
//   o_t = e^{G_t} S0^T q_t + sum_{i<=t} e^{G_t-G_i} (q_t.k_i) u_i
//   S_L = e^{G_L} S0 + sum_i e^{G_L-G_i} k_i u_i^T
// so everything but the small L x L solve is a matrix product. Same values as mix_token up to rounding.
void GdnLayer::mix_chunk(float* qkv, const float* z, const float* ab, int T, GdnState& st, float* o_out, bool on_gpu) {
  const int C = d_.conv_dim(), K = d_.conv_k, KD = d_.key_dim(), VD = d_.value_dim(), HV = d_.hv;
  const int dk = d_.dk, dv = d_.dv, rep = d_.hv / d_.hk;
  auto t0 = clk::now();
  // 1. causal conv over the T tokens (sequential in t per channel), silu
  float* cs = st.conv.data();
  if (C % 16 == 0 && K <= 8) {
    // taps channel-contiguous (built once), 16 channels per vector, silu vectorized
    if (wT_.empty()) {
      wT_.resize(size_t(K) * C);
      for (int c = 0; c < C; ++c)
        for (int j = 0; j < K; ++j) wT_[size_t(j) * C + c] = w_.conv[size_t(c) * K + j];
    }
#pragma omp parallel for num_threads(threads_) schedule(static)
    for (int c0 = 0; c0 < C; c0 += 64) {
      alignas(64) float hist[8][64];  // last K-1 inputs, oldest first
      const int n = std::min(64, C - c0);
      for (int j = 0; j < K - 1; ++j) std::copy_n(cs + size_t(j) * C + c0, n, hist[j]);
      for (int t = 0; t < T; ++t) {
        float* row = qkv + size_t(t) * C + c0;
        for (int c = 0; c < n; c += 16) {
          const __m512 in = _mm512_loadu_ps(row + c);
          __m512 acc = _mm512_mul_ps(_mm512_loadu_ps(wT_.data() + size_t(K - 1) * C + c0 + c), in);
          for (int j = 0; j < K - 1; ++j) acc = _mm512_fmadd_ps(_mm512_loadu_ps(wT_.data() + size_t(j) * C + c0 + c), _mm512_load_ps(hist[j] + c), acc);
          for (int j = 0; j < K - 2; ++j) _mm512_store_ps(hist[j] + c, _mm512_load_ps(hist[j + 1] + c));
          _mm512_store_ps(hist[K - 2] + c, in);
          _mm512_storeu_ps(row + c, silu512(acc));
        }
      }
      for (int j = 0; j < K - 1; ++j) std::copy_n(hist[j], n, cs + size_t(j) * C + c0);
    }
  } else {
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int c0 = 0; c0 < C; c0 += 64) {
    float hist[8][64];  // last K-1 inputs, oldest first
    const int c1 = std::min(C, c0 + 64);
    for (int j = 0; j < K - 1; ++j)
      for (int c = c0; c < c1; ++c) hist[j][c - c0] = cs[size_t(j) * C + c];
    for (int t = 0; t < T; ++t) {
      float* row = qkv + size_t(t) * C;
      for (int c = c0; c < c1; ++c) {
        const float* wc = w_.conv + size_t(c) * K;
        const float in = row[c];
        float acc = wc[K - 1] * in;
        for (int j = 0; j < K - 1; ++j) acc += wc[j] * hist[j][c - c0];
        for (int j = 0; j < K - 2; ++j) hist[j][c - c0] = hist[j + 1][c - c0];
        hist[K - 2][c - c0] = in;
        row[c] = silu(acc);
      }
    }
    for (int j = 0; j < K - 1; ++j)
      for (int c = c0; c < c1; ++c) cs[size_t(j) * C + c] = hist[j][c - c0];
  }
  }
  // l2 norms of q, k; log decay g and beta per (token, value head)
  std::vector<float> lg(size_t(T) * HV), bt(size_t(T) * HV);
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int t = 0; t < T; ++t) {
    float* q = qkv + size_t(t) * C;
    float* k = q + KD;
    for (int h = 0; h < d_.hk; ++h) {
      float sq = 0.f, sk = 0.f;
      for (int i = 0; i < dk; ++i) sq += q[h * dk + i] * q[h * dk + i], sk += k[h * dk + i] * k[h * dk + i];
      const float fq = 1.f / std::sqrt(sq + 1e-6f) / std::sqrt(float(dk)), fk = 1.f / std::sqrt(sk + 1e-6f);
      for (int i = 0; i < dk; ++i) q[h * dk + i] *= fq, k[h * dk + i] *= fk;
    }
    const float* a = ab + size_t(t) * 2 * HV;
    for (int h = 0; h < HV; ++h) {
      lg[size_t(t) * HV + h] = -std::exp(w_.a_log[h]) * softplus(a[h] + w_.dt_bias[h]);
      bt[size_t(t) * HV + h] = sigmoid(a[HV + h]);
    }
  }
  timing.conv += us_since(t0);

  // 2. per key head (its rep value heads share K, Q, KK^T, QK^T), blocks of up to kBlk tokens
  t0 = clk::now();
  const int nthr = std::min(threads_, d_.hk), HK = d_.hk;
  auto recur_cpu = [&](float* S_all, float* o_dst) {
  const int kBlk = recur_block, nt = nthr;  // (MSVC OpenMP: no captured names in the clauses)
#pragma omp parallel num_threads(nt)
  {
    const int Lp_max = kBlk;
    std::vector<float> Qc(size_t(Lp_max) * dk), Kc(size_t(Lp_max) * dk), Kt(size_t(dk) * Lp_max),
        KK(size_t(Lp_max) * Lp_max), QK(size_t(Lp_max) * Lp_max), QKd(size_t(Lp_max) * Lp_max),
        U(size_t(Lp_max) * dv), O(size_t(Lp_max) * dv), KdT(size_t(dk) * Lp_max), G(Lp_max), eG(Lp_max);
#pragma omp for schedule(static)
    for (int kh = 0; kh < HK; ++kh) {
      for (int b0 = 0; b0 < T; b0 += kBlk) {
        const int L = std::min(kBlk, T - b0);
        const int Lp = (L + 15) & ~15;  // padded rows are zero
        std::fill(Qc.begin(), Qc.end(), 0.f);
        std::fill(Kc.begin(), Kc.end(), 0.f);
        for (int t = 0; t < L; ++t) {
          const float* row = qkv + size_t(b0 + t) * C;
          std::copy(row + kh * dk, row + (kh + 1) * dk, Qc.begin() + size_t(t) * dk);
          std::copy(row + KD + kh * dk, row + KD + (kh + 1) * dk, Kc.begin() + size_t(t) * dk);
        }
        for (int t = 0; t < Lp; ++t)
          for (int i = 0; i < dk; ++i) Kt[size_t(i) * Lp + t] = Kc[size_t(t) * dk + i];
        std::fill(KK.begin(), KK.begin() + size_t(Lp) * Lp, 0.f);
        std::fill(QK.begin(), QK.begin() + size_t(Lp) * Lp, 0.f);
        mm_acc(Lp, Lp, dk, Kc.data(), dk, Kt.data(), Lp, KK.data(), Lp);
        mm_acc(Lp, Lp, dk, Qc.data(), dk, Kt.data(), Lp, QK.data(), Lp);
        for (int r = 0; r < rep; ++r) {
          const int h = kh * rep + r;
          float* S = S_all + size_t(h) * dk * dv;
          float acc = 0.f;
          for (int t = 0; t < Lp; ++t) {
            if (t < L) acc += lg[size_t(b0 + t) * HV + h];
            G[t] = acc, eG[t] = std::exp(acc);
          }
          // U = K S0 and O = Q S0 (before the state changes)
          std::fill(U.begin(), U.begin() + size_t(Lp) * dv, 0.f);
          std::fill(O.begin(), O.begin() + size_t(Lp) * dv, 0.f);
          mm_acc(Lp, dv, dk, Kc.data(), dk, S, dv, U.data(), dv);
          mm_acc(Lp, dv, dk, Qc.data(), dk, S, dv, O.data(), dv);
          // decay matrix e^{G_t - G_i} (i <= t < L), kept in QKd
          for (int t = 0; t < Lp; ++t)
            for (int i = 0; i < Lp; ++i) QKd[size_t(t) * Lp + i] = (i <= t && t < L) ? std::exp(G[t] - G[i]) : 0.f;
          // right-hand side, then forward substitution
          for (int t = 0; t < Lp; ++t) {
            float* u = U.data() + size_t(t) * dv;
            if (t >= L) {
              std::fill(u, u + dv, 0.f);
              continue;
            }
            const float beta = bt[size_t(b0 + t) * HV + h];
            const float* v = qkv + size_t(b0 + t) * C + 2 * KD + size_t(h) * dv;
            for (int j = 0; j < dv; ++j) u[j] = beta * (v[j] - eG[t] * u[j]);
            for (int i = 0; i < t; ++i) {
              const float c = beta * QKd[size_t(t) * Lp + i] * KK[size_t(t) * Lp + i];
              const float* ui = U.data() + size_t(i) * dv;
              for (int j = 0; j < dv; ++j) u[j] -= c * ui[j];
            }
          }
          // O = e^G (Q S0) + (mask . e^{G_t-G_i} . QK^T) U
          for (int t = 0; t < Lp; ++t) {
            float* o = O.data() + size_t(t) * dv;
            for (int j = 0; j < dv; ++j) o[j] *= eG[t];
            for (int i = 0; i < Lp; ++i) QKd[size_t(t) * Lp + i] *= QK[size_t(t) * Lp + i];
          }
          mm_acc(Lp, dv, Lp, QKd.data(), Lp, U.data(), dv, O.data(), dv);
          for (int t = 0; t < L; ++t) std::copy(O.begin() + size_t(t) * dv, O.begin() + size_t(t + 1) * dv, o_dst + size_t(b0 + t) * VD + size_t(h) * dv);
          // S = e^{G_L} S0 + Kd^T U,  Kd_t = e^{G_L - G_t} k_t
          const float GL = G[L - 1], eGL = eG[L - 1];
          for (int t = 0; t < Lp; ++t) {
            const float e = t < L ? std::exp(GL - G[t]) : 0.f;  // padded rows of Kc are zero anyway
            for (int i = 0; i < dk; ++i) KdT[size_t(i) * Lp + t] = e * Kc[size_t(t) * dk + i];
          }
          for (size_t e = 0; e < size_t(dk) * dv; ++e) S[e] *= eGL;
          mm_acc(dk, dv, Lp, KdT.data(), Lp, U.data(), dv, S, dv);
        }
      }
    }
  }
  };
  if (on_gpu) {
    float* g = gpu->gates();
    for (int b0 = 0; b0 < T; b0 += 16)  // G: prefix sums inside blocks of 16 (the shader's L)
      for (int h = 0; h < HV; ++h) {
        float acc = 0.f;
        for (int t = b0; t < std::min(T, b0 + 16); ++t) g[size_t(t) * HV + h] = acc += lg[size_t(t) * HV + h];
      }
    std::copy(bt.begin(), bt.end(), g + size_t(gpu->max_t()) * HV);
    gpu->submit(T, st.S.data());
    {  // the team waits in the kernel: spinning workers would take the SoC's power from the iGPU
      const int nt = std::max(threads_, omp_get_max_threads());  // every pool thread (npu_gemm uses the default count)
#pragma omp parallel num_threads(nt)
      gpu->wait();
    }
    gpu->finish(st.S.data());
    gpu_us += gpu->last_gpu_us;
  } else {
    recur_cpu(st.S.data(), o_out);
  }
  timing.recur += us_since(t0);

  // 3. gated RMSNorm per (token, value head)
  t0 = clk::now();
  if (dv % 16 == 0) {
#pragma omp parallel for num_threads(threads_) schedule(static)
    for (int t = 0; t < T; ++t)
      for (int h = 0; h < HV; ++h) {
        float* o = o_out + size_t(t) * VD + size_t(h) * dv;
        const float* zh = z + size_t(t) * VD + size_t(h) * dv;
        __m512 ss = _mm512_setzero_ps();
        for (int j = 0; j < dv; j += 16) ss = _mm512_fmadd_ps(_mm512_loadu_ps(o + j), _mm512_loadu_ps(o + j), ss);
        const __m512 r = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(ss) / dv + d_.eps));
        for (int j = 0; j < dv; j += 16) {
          const __m512 zv = _mm512_loadu_ps(zh + j);
          const __m512 g = d_.gate_sigmoid ? sigmoid512(zv) : silu512(zv);
          _mm512_storeu_ps(o + j, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(w_.norm + j), _mm512_mul_ps(_mm512_loadu_ps(o + j), r)), g));
        }
      }
  } else {
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int t = 0; t < T; ++t)
    for (int h = 0; h < HV; ++h) {
      float* o = o_out + size_t(t) * VD + size_t(h) * dv;
      const float* zh = z + size_t(t) * VD + size_t(h) * dv;
      float ss = 0.f;
      for (int j = 0; j < dv; ++j) ss += o[j] * o[j];
      const float r = 1.f / std::sqrt(ss / dv + d_.eps);
      for (int j = 0; j < dv; ++j) {
        const float g = d_.gate_sigmoid ? sigmoid(zh[j]) : silu(zh[j]);
        o[j] = w_.norm[j] * (o[j] * r) * g;
      }
    }
  }
  timing.recur += us_since(t0);
}

void GdnLayer::decode(const float* x, GdnState& st, float* y) {
  const int H = d_.hidden, C = d_.conv_dim();
  // 1. input projections
  auto t0 = clk::now();
  quantize_q8(x, xq_.vec());
  if (exact_gemv) {
    q4nx_gemv_ref(w_.qkv, C, H, x, qkv_.data());
    q4nx_gemv_ref(w_.z, d_.value_dim(), H, x, z_.data());
  } else {
    q4nx_gemv(w_.qkv, C, H, xq_.vec(), qkv_.data(), threads_);
    q4nx_gemv(w_.z, d_.value_dim(), H, xq_.vec(), z_.data(), threads_);
  }
  bf16_gemv(w_.a, d_.hv, H, x, a_.data());
  bf16_gemv(w_.b, d_.hv, H, x, b_.data());
  timing.proj_in += us_since(t0);
  // 2-3. conv, norms, delta rule, gated norm
  mix_token(qkv_.data(), z_.data(), a_.data(), b_.data(), st, o_.data());
  // 4. output projection
  t0 = clk::now();
  gemv(w_.out, H, d_.value_dim(), o_.data(), oq_, y);
  timing.proj_out += us_since(t0);
  timing.tokens++;
}

void GdnLayer::forward(const float* x, int T, GdnState& st, float* y) {
  if (T == 1) return decode(x, st, y);
  // Chunk: projections as GEMMs (each weight read once for the T tokens), then the
  // recurrence token by token (it is sequential), then the output projection as a GEMM.
  const int H = d_.hidden, C = d_.conv_dim(), VD = d_.value_dim(), HV = d_.hv;
  auto t0 = clk::now();
  // the chunk recurrence on the iGPU: qkv and o in its buffers (written and read in place)
  const bool on_gpu = gpu && !exact_gemv && !history && chunked_recur && d_.dk == 128 && d_.dv == 128 && T <= gpu->max_t();
  std::vector<float> qkv_v(on_gpu ? 0 : size_t(T) * C), z(size_t(T) * VD), ab(size_t(T) * 2 * HV), o_v(on_gpu ? 0 : size_t(T) * VD);
  float* const qkvp = on_gpu ? gpu->qkv() : qkv_v.data();
  float* const op = on_gpu ? gpu->out() : o_v.data();
  // qkv and z on the offload (if any) while the CPU does a and b
  const DenseOffload::Job jobs[2] = {{w_.qkv, C, qkvp}, {w_.z, VD, z.data()}};
  const bool off = !exact_gemv && dense && dense->start(jobs, 2, H, x, T);
  if (exact_gemv) {
    q4nx_gemm_ref(w_.qkv, C, H, x, H, T, qkvp, C);
    q4nx_gemm_ref(w_.z, VD, H, x, H, T, z.data(), VD);
  } else if (!off) {
    Q8Mat xq(T, H);
    xq.quantize(x, T, H, threads_);
    q4nx_gemm(w_.qkv, C, H, xq, 0, T, qkvp, C, threads_);
    q4nx_gemm(w_.z, VD, H, xq, 0, T, z.data(), VD, threads_);
  }
  // a and b: 4 tokens per bf16_gemm (the same sums as bf16_gemv)
#pragma omp parallel for num_threads(threads_) schedule(static)
  for (int tb = 0; tb < T; tb += 4) {
    const int nt = std::min(4, T - tb);
    bf16_gemm(w_.a, HV, H, x + size_t(tb) * H, H, nt, ab.data() + size_t(tb) * 2 * HV, 2 * HV);
    bf16_gemm(w_.b, HV, H, x + size_t(tb) * H, H, nt, ab.data() + size_t(tb) * 2 * HV + HV, 2 * HV);
  }
  if (off) dense->wait();
  timing.proj_in += us_since(t0);
  if (history && T <= 8) {
    while (int(history->size()) < T - 1) history->emplace_back(d_);
    mix_tokens(qkvp, z.data(), ab.data(), T, st, op, history);
  } else if (history || !chunked_recur || d_.dv % 16 != 0) {
    if (history)
      while (int(history->size()) < T - 1) history->emplace_back(d_);
    for (int t = 0; t < T; ++t) {
      mix_token(qkvp + size_t(t) * C, z.data() + size_t(t) * VD, ab.data() + size_t(t) * 2 * HV,
                ab.data() + size_t(t) * 2 * HV + HV, st, op + size_t(t) * VD);
      if (history && t < T - 1) {
        GdnState& h = (*history)[t];
        h.conv = st.conv;
        const size_t n = st.S.size(), nb = 64;
#pragma omp parallel for num_threads(threads_) schedule(static)
        for (int b = 0; b < int(nb); ++b)
          std::copy(st.S.begin() + n * b / nb, st.S.begin() + n * (b + 1) / nb, h.S.begin() + n * b / nb);
      }
    }
  } else {
    mix_chunk(qkvp, z.data(), ab.data(), T, st, op, on_gpu);
  }
  t0 = clk::now();
  if (exact_gemv) {
    q4nx_gemm_ref(w_.out, H, VD, op, VD, T, y, H);
  } else if (!(dense && dense->gemm(w_.out, H, VD, op, T, y))) {
    Q8Mat oq(T, VD);
    oq.quantize(op, T, VD, threads_);
    q4nx_gemm(w_.out, H, VD, oq, 0, T, y, H, threads_);
  }
  timing.proj_out += us_since(t0);
  timing.tokens += T;
}

}  // namespace xe
