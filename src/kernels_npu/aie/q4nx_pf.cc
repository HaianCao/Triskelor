// q4nx_pf.cc - AIE2P core kernels for MoE experts of Qwen4 in prefill: one expert
// per column, PF_TM tokens per call (design src/kernels_npu/expert_pf.py).
//
// AIE2P has no bf16 matrix multiplier (aie::mmul bf16 is emulated by elementwise MACs, ~30
// MAC/cycle here); its fast path is bfp16ebs8 (8 values share an exponent, 8-bit mantissas,
// mac_8x8_8x8T). Each q4nx block (32 rows x 256 k, mlir-aie's flm_gemma4/q4nx.h) is
// dequantized in L1 in f32 (w = scale * code + min) and rounded once to bfp16 tiles of W
// (blocks along k); x arrives as bf16 tiles and is converted per tile. On real Qwen4
// activations this costs ~1.6% relative error per expert, the CPU's int8 path ~1.2%.
//
// Layouts (bf16 unless noted):
//   x element (half a k-block, 128): [PF_TM/8 mi][16 kt][8 m][8 k]   (host side: tiled x)
//   wt (dequantized half block):     bfp16 tiles [4 nt][16 kt] of [8 n][8 k]
//   c (f32, 32 outputs x PF_TM tokens): [PF_TM/8 mi][4 nt][8 m][8 n]
#include <aie_api/aie.hpp>
#include <stdint.h>

#include "aie_kernel_utils.h"
#include "flm_gemma4/q4nx.h"

#ifndef PF_TM
#define PF_TM 16
#endif

using block_t = q4nx_block<32, 256>;
constexpr int MI = PF_TM / 8;  // 8-row tiles of tokens

namespace {

// Half hf of the block's k (groups 4hf .. 4hf+3) -> wt: bfp16ebs8 tiles of B^T [n 8][k 8],
// tile index nt * 16 + kt (kt local to the half). w = scale * code + min in f32, then one
// rounding to bfp16 (shared exponent per 8 k of a row, 8-bit mantissas).
void dequant(const block_t *A, bfp16ebs8 *wt, int hf) {
  for (int strip = 0; strip < 2; strip++) {
    const uint4 *qs = A->qs + (strip * 8 + 4 * hf) * 256;  // 512 codes (256 bytes) per (strip, group)
    AIE_LOOP_RANGE(4, 4)
    for (int g = 4 * hf; g < 4 * hf + 4; g++) {
      const aie::vector<bf16, 16> s = aie::load_v<16>(A->scales + g * 32 + strip * 16);
      const aie::vector<bf16, 16> m = aie::load_v<16>(A->mins + g * 32 + strip * 16);
      // per half h of the strip's 16 rows: [n 8][k 8] with each row's scale / minimum along k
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
        const int kt = (g - 4 * hf) * 4 + sv;
#pragma clang loop unroll(full)
        for (int h = 0; h < 2; h++) {  // rows 8h .. 8h+7 of the strip: tile [n 8][k 8]
          const aie::vector<bf16, 64> ct = aie::transpose(h ? aie::filter_odd(cb, 8) : aie::filter_even(cb, 8), 8, 8);
          aie::accum<accfloat, 64> acc;
          acc.from_vector(mr[h]);
          acc = aie::mac(acc, ct, sr[h]);
          aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(wt + ((strip * 2 + h) * 16 + kt) * 8);
          out << acc;
        }
      }
    }
  }
}

// c[PF_TM x 32] += xh[PF_TM x 128] * wt: xh one half k-block [mi][16 kt][8 m][8 k] bf16,
// c [mi][4 nt][8 m][8 n] f32
void mm(const bf16 *x, const bfp16ebs8 *wt, float *c) {
  for (int mi = 0; mi < MI; mi += 2) {
#pragma clang loop unroll(full)
    for (int nt = 0; nt < 4; nt += 2) {
      float *p0 = c + (mi * 4 + nt) * 64, *p1 = p0 + 4 * 64;
      aie::accum<accfloat, 64> c00(aie::load_v<64>(p0)), c01(aie::load_v<64>(p0 + 64));
      aie::accum<accfloat, 64> c10(aie::load_v<64>(p1)), c11(aie::load_v<64>(p1 + 64));
      const bf16 *pa0 = x + mi * 16 * 64, *pa1 = pa0 + 16 * 64;
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b0s(wt + nt * 16 * 8), b1s(wt + (nt + 1) * 16 * 8);
      AIE_PREPARE_FOR_PIPELINING
      AIE_LOOP_RANGE(16, 16)
      for (int kt = 0; kt < 16; kt++) {
        aie::accum<accfloat, 64> a0(aie::load_v<64>(pa0 + kt * 64)), a1(aie::load_v<64>(pa1 + kt * 64));
        aie::block_vector<bfp16ebs8, 64> b0, b1;
        b0s >> b0;
        b1s >> b1;
        const auto ab0 = a0.template to_vector<bfp16ebs8>(), ab1 = a1.template to_vector<bfp16ebs8>();
        c00 = mac_8x8_8x8T(ab0, b0, c00);
        c01 = mac_8x8_8x8T(ab0, b1, c01);
        c10 = mac_8x8_8x8T(ab1, b0, c10);
        c11 = mac_8x8_8x8T(ab1, b1, c11);
      }
      aie::store_v(p0, c00.template to_vector<float>());
      aie::store_v(p0 + 64, c01.template to_vector<float>());
      aie::store_v(p1, c10.template to_vector<float>());
      aie::store_v(p1 + 64, c11.template to_vector<float>());
    }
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

inline void setup() { aie::set_rounding(aie::rounding_mode::conv_even); }

}  // namespace

extern "C" {

void pf_zero(float *c) {
  event0();
  setup();
  for (int i = 0; i < PF_TM * 32; i += 16) aie::store_v(c + i, aie::zeros<float, 16>());
  event1();
}

// c += xh * dequant(half hf of block w)
void pf_mm(const uint32_t *w, const uint32_t *x, float *c, uint8_t *wt_bytes, int hf) {
  bfp16ebs8 *wt = reinterpret_cast<bfp16ebs8 *>(wt_bytes);
  event0();
  setup();
#if !defined(PF_DEBUG) || (PF_DEBUG != 1 && PF_DEBUG != 3)  // 1, 3: no dequant (timing)
  dequant(reinterpret_cast<const block_t *>(w), wt, hf);
#endif
#if !defined(PF_DEBUG) || (PF_DEBUG != 2 && PF_DEBUG != 3)  // 2, 3: no mm (timing)
  mm(reinterpret_cast<const bf16 *>(x), wt, c);
#endif
  event1();
}

// gate pass, m-tile mt: hg[mt] = silu(c) (bf16, c's layout)
void pf_gate(const float *c, bf16 *hg, int mt) {
  event0();
  setup();
  bf16 *h = hg + mt * PF_TM * 32;
  for (int i = 0; i < PF_TM * 32; i += 16) {
    aie::accum<accfloat, 16> a;
    a.from_vector(silu16(aie::load_v<16>(c + i)));
    aie::store_v(h + i, a.template to_vector<bf16>());
  }
  event1();
}

// up pass, m-tile mt: h = hg[mt] * c into the o element, which is down's x element for
// k = 128p .. +128 (A layout [mi][16 kt][32], kt = 4 mt + nt)
void pf_up(const float *c, const bf16 *hg, uint32_t *o, int mt) {
  event0();
  setup();
  bf16 *ob = reinterpret_cast<bf16 *>(o);
  const bf16 *h = hg + mt * PF_TM * 32;
  for (int mi = 0; mi < MI; mi++)
    for (int nt = 0; nt < 4; nt++) {
      const int i = (mi * 4 + nt) * 64;
      bf16 *dst = ob + (mi * 16 + 4 * mt + nt) * 64;  // down's A tile (mi, kt = 4 mt + nt)
      for (int e = 0; e < 64; e += 16) {
        aie::accum<accfloat, 16> hf;
        hf.from_vector(aie::load_v<16>(h + i + e));
        aie::accum<accfloat, 16> a = aie::mul(hf.template to_vector<float>(), aie::load_v<16>(c + i + e));
        aie::store_v(dst + e, a.template to_vector<bf16>());
      }
    }
  event1();
}

// down pass: c (one n-block of 32) row-major into the o element [PF_TM tokens][64 f32], half 0/1
void pf_down(const float *c, uint32_t *o, int half) {
  event0();
  setup();
  float *y = reinterpret_cast<float *>(o) + half * 32;
  for (int mi = 0; mi < MI; mi++)
    for (int nt = 0; nt < 4; nt++) {
      const float *t = c + (mi * 4 + nt) * 64;
      for (int r = 0; r < 8; r++) aie::store_v(y + (mi * 8 + r) * 64 + nt * 8, aie::load_v<8>(t + r * 8));
    }
  event1();
}

}  // extern "C"
