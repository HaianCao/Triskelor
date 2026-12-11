// q4nx_ffn.cc - AIE2P core kernels for MoE experts of Qwen4 on the NPU.
//
// The q4nx block is mlir-aie's (aie_kernels/flm_gemma4/q4nx.h): 32 rows x 256 columns, bf16
// scales and minima [k/32][32], 4-bit codes in strips of 16 rows. Unlike q4nx_accumulate there:
//   * the codes are centred before the bf16 narrowing of each 32-long dot product:
//       sum_j c_j x_j - 8 sum_j x_j = sum_j (c_j - 8) x_j,
//     which is smaller, so the narrowing loses less; rounding is set to nearest-even (a fresh
//     core floors, which biases the centred, signed dot products);
//     the minimum term becomes (min + 8 scale) * sum x;
//   * the group sums of x are carried as two bf16 (hi + lo), ~16 significant bits instead of 8.
// Simulated on real Qwen4 activations this brings the error of the stock kernel (truncating
// narrowing) back to about the CPU int8 path.
//
// Every stream element is uint32 words (one q4nx block = 1280 words); the kernels cast.
// One C symbol per IRON signature.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "flm_gemma4/q4nx.h"

#define M_TILE 32
#define K_TILE 256
#define HID 2048
#define INTER 512
#define ROWS 4

// Q4G = 64: experts at 4.5 bits, 4608-byte blocks with scales / minima [4][32] (one per 64 k);
// the codes are laid out as in q4nx. Sub-group sub (32 k) uses scale row sub / (Q4G / 32).
#ifndef Q4G
#define Q4G 32
#endif
template <int M, int K, int G>
struct q4blk {
  bf16 scales[M * K / G];
  bf16 mins[M * K / G];
  uint4 qs[M * K];
};
using block_t = q4blk<M_TILE, K_TILE, Q4G>;

namespace {

inline void sums_of(const bf16 *x, bf16 *sums, int n) {
  for (int g = 0; g < n / 32; g++) {
    const float s = aie::reduce_add(aie::load_v<32>(x + 32 * g));
    const bf16 hi = (bf16)s;
    const bf16 lo = (bf16)(s - (float)hi);
    sums[4 * g] = hi;
    sums[4 * g + 1] = lo;
    sums[4 * g + 2] = (bf16)(8.f * (float)hi);  // exact: a power of two
    sums[4 * g + 3] = (bf16)(8.f * (float)lo);
  }
}

inline void zero(float *y, int n) {
  for (int i = 0; i < n; i += 16) aie::store_v(y + i, aie::zeros<float, 16>());
}

// c[32 mt .. +32] += W_block * x[256 k .. +256]
inline void mv_block(const block_t *A, const bf16 *x, float *y, const bf16 *sums, int k, int mt) {
  constexpr int pr = 16;
  const bf16 *B = x + k * K_TILE;
  const bf16 *S = sums + k * (K_TILE / 32) * 4;
  float *c = y + mt * M_TILE;
  const uint4 *qs_ptr = A->qs;
  const aie::vector<bf16, pr> neg8 = aie::broadcast<bf16, pr>((bf16)-8.f);

  AIE_LOOP_RANGE(M_TILE / pr, M_TILE / pr)
  for (int row = 0; row < M_TILE; row += pr) {
    aie::accum<accfloat, pr> c_accum;
    c_accum.from_vector(aie::load_v<pr>(c + row));
    const bf16 *it_B = B;
    const bf16 *it_S = S;

    AIE_LOOP_RANGE(K_TILE / 32, K_TILE / 32)
    for (int sub = 0; sub < K_TILE / 32; sub++) {
      aie::vector<bf16, 32> b_col = aie::load_v<32>(it_B);
      it_B += 32;
      const int sm = row + (sub / (Q4G / 32)) * M_TILE;
      aie::vector<bf16, pr> a_scales = aie::load_v<pr>(A->scales + sm);
      aie::vector<bf16, pr> a_mins = aie::load_v<pr>(A->mins + sm);
      const bf16 hi = it_S[0], lo = it_S[1], hi8 = it_S[2], lo8 = it_S[3];
      it_S += 4;

      aie::vector<bf16, pr * 8> a_cc_bf16[4];
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
        aie::vector<uint4, pr * 8> a_cc = aie::load_v<pr * 8>(qs_ptr);
        qs_ptr += pr * 4;
        aie::accum<accfloat, pr * 8> acc;
        acc.from_vector(aie::to_float(a_cc, 0));
        a_cc_bf16[sv] = acc.template to_vector<bf16>();
      }
      aie::accum<accfloat, pr> t = aie::mul(a_cc_bf16[0].extract<pr>(0), b_col.get(0));
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {
#pragma clang loop unroll(full)
        for (int cc = 0; cc < 8; cc++) {
          if (sv == 0 && cc == 0) continue;
          t = aie::mac(t, a_cc_bf16[sv].extract<pr>(cc), b_col.get(sv * 8 + cc));
        }
      }
      t = aie::mac(t, neg8, hi);  // centre: t -= 8 * sum x
      t = aie::mac(t, neg8, lo);
      c_accum = aie::mac(c_accum, t.template to_vector<bf16>(), a_scales);
      c_accum = aie::mac(c_accum, a_mins, hi);  // (min + 8 scale) * sum x
      c_accum = aie::mac(c_accum, a_mins, lo);
      c_accum = aie::mac(c_accum, a_scales, hi8);
      c_accum = aie::mac(c_accum, a_scales, lo8);
    }
    aie::store_v(c + row, c_accum.template to_vector<float>());
  }
}

}  // namespace

extern "C" {

// The x element: words 0..1023 hold x as 2048 bf16.
void ffn_load_x(const uint32_t *e, bf16 *x, bf16 *sx) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  const bf16 *src = reinterpret_cast<const bf16 *>(e);
  for (int i = 0; i < HID; i += 32) aie::store_v(x + i, aie::load_v<32>(src + i));
  sums_of(x, sx, HID);
  event1();
}

// The h element: words 0..511 hold h as 512 f32.
void ffn_load_h(const uint32_t *e, bf16 *h, bf16 *sh) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  const float *src = reinterpret_cast<const float *>(e);
  for (int i = 0; i < INTER; i += 16) {
    aie::accum<accfloat, 16> a;
    a.from_vector(aie::load_v<16>(src + i));
    aie::store_v(h + i, a.template to_vector<bf16>());
  }
  sums_of(h, sh, INTER);
  event1();
}

void ffn_zero_gu(float *y) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  zero(y, INTER / ROWS);
  event1();
}

void ffn_zero_o(uint32_t *o) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  zero(reinterpret_cast<float *>(o), 2 * HID / ROWS);  // 32 m-tiles of partial sums
  event1();
}

void ffn_mv_x(const uint32_t *w, const bf16 *x, float *y, const bf16 *sx, int k, int mt) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  mv_block(reinterpret_cast<const block_t *>(w), x, y, sx, k, mt);
  event1();
}

void ffn_mv_h(const uint32_t *w, const bf16 *h, uint32_t *o, const bf16 *sh, int k, int mt) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  mv_block(reinterpret_cast<const block_t *>(w), h, reinterpret_cast<float *>(o), sh, k, mt);
  event1();
}

// o[0..127] = silu(g) * u (f32); the rest of the element is not used.
void ffn_glu(const float *g, const float *u, uint32_t *o) {
  event0();
  aie::set_rounding(aie::rounding_mode::conv_even);  // the reset mode is floor: biased once codes are centred
  float *y = reinterpret_cast<float *>(o);
#if defined(FFN_DEBUG) && FFN_DEBUG <= 3  // tests: 1: o = g, 2: o = u, 3: o = g * u
  for (int i = 0; i < INTER / ROWS; i++) y[i] = FFN_DEBUG == 1 ? g[i] : FFN_DEBUG == 2 ? u[i] : g[i] * u[i];
  event1();
  return;
#endif
  // silu(g) = g / (1 + 2^a), a = -g log2 e, all in f32 vectors (~1e-6): a = n + f with
  // n = round(a), 2^f by a degree-6 polynomial, 2^n from the exponent bits, and 1 / (1 + 2^a)
  // by two Newton steps from the bf16 reciprocal. (The vector exp2 rounds its argument to
  // bf16, ~1% at |a| = 4; the tanh LUT is ~1.3% rms on h.)
  using V = aie::vector<float, 16>;
  auto bc = [](float v) { return aie::broadcast<float, 16>(v); };
  auto fma = [&](V acc, V a, V b) {  // acc + a * b
    aie::accum<accfloat, 16> t;
    t.from_vector(acc);
    return aie::mac(t, a, b).template to_vector<float>();
  };
  auto mul = [](V a, V b) { return aie::mul(a, b).template to_vector<float>(); };
  for (int i = 0; i < INTER / ROWS; i += 16) {
    const V gv = aie::load_v<16>(g + i);
    V a = mul(gv, bc(-1.4426950408889634f));
    a = aie::min(aie::max(a, bc(-60.f)), bc(60.f));
    const aie::vector<int32_t, 16> n = aie::to_fixed<int32_t>(a, 0);
    const V f = aie::sub(a, aie::to_float(n, 0));
    V p = bc(1.5403530393381606e-4f);  // ln2^k / k!
    p = fma(bc(1.3333558146428443e-3f), p, f);
    p = fma(bc(9.6181291076284772e-3f), p, f);
    p = fma(bc(5.5504108664821580e-2f), p, f);
    p = fma(bc(2.4022650695910071e-1f), p, f);
    p = fma(bc(6.9314718055994531e-1f), p, f);
    p = fma(bc(1.f), p, f);
    const V two_n = aie::upshift(aie::add(n, aie::broadcast<int32_t, 16>(127)), 23).template cast_to<float>();
    const V d = fma(bc(1.f), p, two_n);  // 1 + 2^a
    aie::accum<accfloat, 16> dacc;
    dacc.from_vector(d);
    aie::accum<accfloat, 16> racc;
    racc.from_vector(aie::inv(dacc.template to_vector<bfloat16>()));
    V r = racc.template to_vector<float>();
    r = mul(r, fma(bc(2.f), aie::neg(d), r));
    r = mul(r, fma(bc(2.f), aie::neg(d), r));
#if defined(FFN_DEBUG) && FFN_DEBUG >= 4  // 4: o = 2^a, 5: o = 1 / (1 + 2^a)
    aie::store_v(y + i, FFN_DEBUG == 4 ? aie::sub(d, bc(1.f)) : r);
    continue;
#endif
    aie::store_v(y + i, mul(mul(gv, aie::load_v<16>(u + i)), r));
  }
  event1();
}

}  // extern "C"
