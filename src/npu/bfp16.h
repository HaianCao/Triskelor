// bfp16.h - host encoding of floats to bfp16ebs8 blocks (the NPU's fast matmul format): 8
// values share an exponent byte, 8-bit signed mantissas; value = m * 2^(exp - 127 - 6).
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace xe {

// 8 floats -> one bfp16ebs8 block [exponent, 8 mantissas], mantissas rounded to nearest even
// (mlir-aie python/utils/bfp.py encode(rounding="conv_even")).
inline void encode8_ref(const float* x, uint8_t* out) {
  uint32_t b[8];
  std::memcpy(b, x, 32);
  uint32_t emax = 0;
  for (int i = 0; i < 8; ++i) emax = std::max(emax, (b[i] >> 23) & 0xFF);
  out[0] = uint8_t(emax);
  for (int i = 0; i < 8; ++i) {
    const uint32_t e = (b[i] >> 23) & 0xFF, shift = emax - e;
    const bool neg = b[i] >> 31;
    int v;
    if (shift >= 32) {
      v = neg ? -1 : 0;
    } else {
      // |v| = round_half_even(m / 2^(17 + shift)); rint is odd-symmetric, so round the magnitude
      const uint64_t m = (b[i] & 0x7FFFFF) | (e ? 0x800000u : 0u);
      const uint32_t sh = 17 + shift;
      uint64_t q = m >> sh;
      const uint64_t rem = m & ((uint64_t(1) << sh) - 1), half = uint64_t(1) << (sh - 1);
      if (rem > half || (rem == half && (q & 1))) ++q;
      v = neg ? -int(std::min<uint64_t>(q, 128)) : int(std::min<uint64_t>(q, 127));
    }
    out[1 + i] = uint8_t(int8_t(v));
  }
}
inline void encode8(const float* x, uint8_t* out) {
  const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
  const __m256i e = _mm256_and_si256(_mm256_srli_epi32(b, 23), _mm256_set1_epi32(0xFF));
  __m256i mx = _mm256_max_epi32(e, _mm256_permute2x128_si256(e, e, 1));
  mx = _mm256_max_epi32(mx, _mm256_shuffle_epi32(mx, 0x4E));
  mx = _mm256_max_epi32(mx, _mm256_shuffle_epi32(mx, 0xB1));
  const __m256i shift = _mm256_sub_epi32(mx, e);
  const __m256i one = _mm256_set1_epi32(1);
  const __m256i m = _mm256_or_si256(_mm256_and_si256(b, _mm256_set1_epi32(0x7FFFFF)),
                                    _mm256_andnot_si256(_mm256_cmpeq_epi32(e, _mm256_setzero_si256()), _mm256_set1_epi32(0x800000)));
  // |v| = round_half_even(m / 2^(17 + shift)); shifts of 25 or more give 0 for a 24-bit m
  const __m256i sh = _mm256_min_epi32(_mm256_add_epi32(shift, _mm256_set1_epi32(17)), _mm256_set1_epi32(25));
  __m256i q = _mm256_srlv_epi32(m, sh);
  const __m256i rem = _mm256_sub_epi32(m, _mm256_sllv_epi32(q, sh));
  const __m256i half = _mm256_sllv_epi32(one, _mm256_sub_epi32(sh, one));
  const __m256i up = _mm256_or_si256(_mm256_cmpgt_epi32(rem, half),
                                     _mm256_and_si256(_mm256_cmpeq_epi32(rem, half), _mm256_cmpeq_epi32(_mm256_and_si256(q, one), one)));
  q = _mm256_sub_epi32(q, up);  // up is -1 where rounding up
  const __m256i neg = _mm256_srai_epi32(b, 31);
  q = _mm256_min_epi32(q, _mm256_sub_epi32(_mm256_set1_epi32(127), neg));  // 127, or 128 if negative
  __m256i v = _mm256_sub_epi32(_mm256_xor_si256(q, neg), neg);              // negate if negative
  // more than 31 binades below the block maximum: 0, or -1 if negative
  const __m256i tiny = _mm256_cmpgt_epi32(shift, _mm256_set1_epi32(31));
  v = _mm256_blendv_epi8(v, neg, tiny);
  out[0] = uint8_t(_mm256_cvtsi256_si32(mx));
  _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 1), _mm256_cvtepi32_epi8(v));
}

// n floats (n % 8 == 0) -> n / 8 blocks of 9 bytes
inline void encode_row(const float* x, int n, uint8_t* out) {
  for (int i = 0; i < n; i += 8) encode8(x + i, out + i / 8 * 9);
}

}  // namespace xe
