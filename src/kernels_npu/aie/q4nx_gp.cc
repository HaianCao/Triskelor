// q4nx_gp.cc - AIE2P core kernels for dense projections in prefill (design gemm_pf.py):
// Y[T][N] = X[T][K] W^T with W in q4nx. Each core owns one 32-row block of W; per token tile
// (GP_TT tokens) it dequantizes each of its k-blocks once to bfp16 and multiplies it with the
// x elements (16 tokens x 256 k) of that k-block, accumulating in the output element.
//
// Layouts:
//   x element (bfp16ebs8 from the host, 16 tokens x 256 k): tiles [kt 32][mi 2] of [8 m][8 k]
//   wt (one dequantized block):          bfp16ebs8 tiles [nt / 2][kt 32][nt % 2] of [8 n][8 k]
//   c (f32, output element):             tiles [GP_TT/8 mt][4 nt][8 m][8 n] (the mem tile
//                                        writes them row-major [token][32])
// Arithmetic as q4nx_pf.cc: w = scale * code + min in f32, one rounding to bfp16; x encoded
// to bfp16 by the host (round to nearest even); mac_8x8_8x8T with f32 accumulation.
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "flm_gemma4/q4nx.h"

#ifndef GP_TT
#define GP_TT 128
#endif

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
using block_t = q4blk<32, 256, Q4G>;

namespace {

inline void setup() { aie::set_rounding(aie::rounding_mode::conv_even); }

// whole block -> wt tiles nt * 32 + kt
void dequant(const block_t *A, bfp16ebs8 *wt) {
  for (int strip = 0; strip < 2; strip++) {
    const uint4 *qs = A->qs + strip * 8 * 256;
    AIE_LOOP_RANGE(8, 8)
    for (int g = 0; g < 8; g++) {
      const int gs = g / (Q4G / 32);
      const aie::vector<bf16, 16> s = aie::load_v<16>(A->scales + gs * 32 + strip * 16);
      const aie::vector<bf16, 16> m = aie::load_v<16>(A->mins + gs * 32 + strip * 16);
      aie::vector<bf16, 64> sr[2], mr[2];
#pragma clang loop unroll(full)
      for (int h = 0; h < 2; h++) {
        const aie::vector<bf16, 8> sh = s.extract<8>(h), mh = m.extract<8>(h);
        const aie::vector<bf16, 32> s4 = aie::concat(sh, sh, sh, sh), m4 = aie::concat(mh, mh, mh, mh);
        sr[h] = aie::transpose(aie::concat(s4, s4), 8, 8);
        mr[h] = aie::transpose(aie::concat(m4, m4), 8, 8);
      }
#pragma clang loop unroll(full)
      for (int sv = 0; sv < 4; sv++) {  // codes [cc 8][row 16] for k = g*32 + sv*8 + cc
        const aie::vector<uint4, 128> c = aie::load_v<128>(qs);
        qs += 64;
        aie::accum<accfloat, 128> cf;
        cf.from_vector(aie::to_float(c, 0));
        const aie::vector<bf16, 128> cb = cf.template to_vector<bf16>();  // exact (0..15)
        const int kt = g * 4 + sv;
#pragma clang loop unroll(full)
        for (int h = 0; h < 2; h++) {
          const aie::vector<bf16, 64> ct = aie::transpose(h ? aie::filter_odd(cb, 8) : aie::filter_even(cb, 8), 8, 8);
          aie::accum<accfloat, 64> acc;
          acc.from_vector(mr[h]);
          acc = aie::mac(acc, ct, sr[h]);
          aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(wt + ((strip * 32 + kt) * 2 + h) * 8);
          out << acc;
        }
      }
    }
  }
}

inline aie::vector<float, 64> load_tile(const float *p) {  // rows of 8 at stride 32
  aie::vector<float, 64> v;
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; r++) v.insert(r, aie::load_v<8>(p + r * 32));
  return v;
}

inline void store_tile(float *p, const aie::vector<float, 64> &v) {
#pragma clang loop unroll(full)
  for (int r = 0; r < 8; r++) aie::store_v(p + r * 32, v.extract<8>(r));
}

// c rows [16 sub, +16) += x (16 tokens x 256 k, bfp16 tiles [kt 32][mi 2]) * wt^T. Two
// operand streams only (the core has two fill registers; four streams spill them).
void mm(const bfp16ebs8 *x, const bfp16ebs8 *wt, float *c) {
#pragma clang loop unroll(full)
  for (int nt = 0; nt < 4; nt += 2) {
    float *p00 = c + nt * 64, *p01 = p00 + 64, *p10 = p00 + 4 * 64, *p11 = p10 + 64;
    aie::accum<accfloat, 64> c00(aie::load_v<64>(p00)), c01(aie::load_v<64>(p01)), c10(aie::load_v<64>(p10)),
        c11(aie::load_v<64>(p11));
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> as(x), bs(wt + nt * 32 * 8);
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_RANGE(32, 32)
    for (int kt = 0; kt < 32; kt++) {
      aie::block_vector<bfp16ebs8, 64> a0, a1, b0, b1;
      as >> a0;
      as >> a1;
      bs >> b0;
      bs >> b1;
      c00 = mac_8x8_8x8T(a0, b0, c00);
      c01 = mac_8x8_8x8T(a0, b1, c01);
      c10 = mac_8x8_8x8T(a1, b0, c10);
      c11 = mac_8x8_8x8T(a1, b1, c11);
    }
    aie::store_v(p00, c00.template to_vector<float>());
    aie::store_v(p01, c01.template to_vector<float>());
    aie::store_v(p10, c10.template to_vector<float>());
    aie::store_v(p11, c11.template to_vector<float>());
  }
}

// silu(g), f32 vectors (see q4nx_ffn.cc ffn_glu)
inline aie::vector<float, 16> silu16(aie::vector<float, 16> gv) {
  using V = aie::vector<float, 16>;
  auto bc = [](float v) { return aie::broadcast<float, 16>(v); };
  auto fma = [](V acc, V a, V b) {
    aie::accum<accfloat, 16> t;
    t.from_vector(acc);
    return aie::mac(t, a, b).template to_vector<float>();
  };
  auto mul = [](V a, V b) { return aie::mul(a, b).template to_vector<float>(); };
  V a = mul(gv, bc(-1.4426950408889634f));
  a = aie::min(aie::max(a, bc(-60.f)), bc(60.f));
  const aie::vector<int32_t, 16> n = aie::to_fixed<int32_t>(a, 0);
  const V f = aie::sub(a, aie::to_float(n, 0));
  V p = bc(1.5403530393381606e-4f);
  p = fma(bc(1.3333558146428443e-3f), p, f);
  p = fma(bc(9.6181291076284772e-3f), p, f);
  p = fma(bc(5.5504108664821580e-2f), p, f);
  p = fma(bc(2.4022650695910071e-1f), p, f);
  p = fma(bc(6.9314718055994531e-1f), p, f);
  p = fma(bc(1.f), p, f);
  const V two_n = aie::upshift(aie::add(n, aie::broadcast<int32_t, 16>(127)), 23).template cast_to<float>();
  const V d = fma(bc(1.f), p, two_n);
  aie::accum<accfloat, 16> dacc;
  dacc.from_vector(d);
  aie::accum<accfloat, 16> racc;
  racc.from_vector(aie::inv(dacc.template to_vector<bfloat16>()));
  V r = racc.template to_vector<float>();
  r = mul(r, fma(bc(2.f), aie::neg(d), r));
  r = mul(r, fma(bc(2.f), aie::neg(d), r));
  return mul(gv, r);
}

}  // namespace

extern "C" {

void gp_zero(float *c) {
  event0();
  setup();
  for (int i = 0; i < GP_TT * 32; i += 16) aie::store_v(c + i, aie::zeros<float, 16>());
  event1();
}

void gp_dq(const uint32_t *w, uint8_t *wt_bytes) {
  event0();
  setup();
#if !defined(GP_DEBUG) || (GP_DEBUG != 1 && GP_DEBUG != 3)  // 1, 3: no dequant (timing)
  dequant(reinterpret_cast<const block_t *>(w), reinterpret_cast<bfp16ebs8 *>(wt_bytes));
#endif
  event1();
}

// c rows 16 sub .. +16 += x element * wt^T
void gp_mm(const uint32_t *x, uint8_t *wt_bytes, float *c, int sub) {
  event0();
  setup();
#if !defined(GP_DEBUG) || (GP_DEBUG != 2 && GP_DEBUG != 3)  // 2, 3: no mm (timing)
  mm(reinterpret_cast<const bfp16ebs8 *>(x), reinterpret_cast<const bfp16ebs8 *>(wt_bytes), c + sub * 16 * 32);
#endif
  event1();
}

// MoE prefill (expert_pf2.py, GP_TT = 64): h = silu(g) * u for the core's 32 intermediate
// rows 32r .. +32, as bfp16 tiles of down's x into the out element: tile (mt, nt) at byte
// (mt / 2) * 4096 + ((4r + nt) * 2 + mt % 2) * 72 (per 16 tokens a 4 KB slot, 2304 bytes used)
void gp_h(float *g, const float *u, uint8_t *out, int r) {
  event0();
  setup();
  AIE_LOOP_MIN_ITERATION_COUNT(8)
  for (int i = 0; i < GP_TT * 32; i += 16)  // g = silu(g) * u in place
    aie::store_v(g + i, aie::mul(silu16(aie::load_v<16>(g + i)), aie::load_v<16>(u + i)).template to_vector<float>());
  for (int mt = 0; mt < GP_TT / 8; mt++)
    for (int nt = 0; nt < 4; nt++) {
      aie::accum<accfloat, 64> a;
      a.from_vector(aie::load_v<64>(g + (mt * 4 + nt) * 64));
      aie::block_vector_output_buffer_stream<bfp16ebs8, 64> o(
          reinterpret_cast<bfp16ebs8 *>(out + (mt / 2) * 4096 + ((4 * r + nt) * 2 + mt % 2) * 72));
      o << a;
    }
  event1();
}

// c (tiles [mt][4 nt][8 m][8 n]) -> out row-major [GP_TT][64] at columns 32 half .. +32
void gp_ycopy(const float *c, float *out, int half) {
  event0();
  setup();
  for (int mt = 0; mt < GP_TT / 8; mt++)
    for (int nt = 0; nt < 4; nt++) {
      const float *t = c + (mt * 4 + nt) * 64;
#pragma clang loop unroll(full)
      for (int m = 0; m < 8; m++) aie::store_v(out + (mt * 8 + m) * 64 + half * 32 + nt * 8, aie::load_v<8>(t + m * 8));
    }
  event1();
}

// c (tiles [mt][4 nt][8 m][8 n]) -> out bf16 row-major [GP_TT][128] at columns 32 qr .. +32
void gp_y16(const float *c, bf16 *out, int qr) {
  event0();
  setup();
  for (int mt = 0; mt < GP_TT / 8; mt++)
    for (int nt = 0; nt < 4; nt++) {
      aie::accum<accfloat, 64> a;
      a.from_vector(aie::load_v<64>(c + (mt * 4 + nt) * 64));
      const aie::vector<bf16, 64> v = a.template to_vector<bf16>();
#pragma clang loop unroll(full)
      for (int m = 0; m < 8; m++) aie::store_v(out + (mt * 8 + m) * 128 + qr * 32 + nt * 8, v.extract<8>(m));
    }
  event1();
}

// o, c (tiles [GP_TT/8][4 nt][8][8] f32) -> o as 32-bit words (bf16 o[i], bf16 c[i]), same order.
void gp_pack(float *o, const float *c) {
  event0();
  bf16 *ob = reinterpret_cast<bf16 *>(o);
  for (int i = 0; i < GP_TT * 32; i += 32) {
    aie::accum<accfloat, 32> a, b;
    a.from_vector(aie::load_v<32>(o + i));
    b.from_vector(aie::load_v<32>(c + i));
    const auto z = aie::interleave_zip(a.template to_vector<bf16>(), b.template to_vector<bf16>(), 1);
    aie::store_v(ob + 2 * i, z.first);
    aie::store_v(ob + 2 * i + 32, z.second);
  }
  event1();
}

// c (tiles [GP_TT/8][4 nt][8][8] f32) -> bf16, same order.
void gp_c16(const float *c, bf16 *out) {
  event0();
  for (int i = 0; i < GP_TT / 8 * 4; i++) {
    aie::accum<accfloat, 64> a;
    a.from_vector(aie::load_v<64>(c + i * 64));
    aie::store_v(out + i * 64, a.template to_vector<bf16>());
  }
  event1();
}

}  // extern "C"
