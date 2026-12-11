// vmath.h - AVX-512 elementwise math (exp to ~1e-7 relative, sigmoid, silu).
#pragma once
#include <immintrin.h>

namespace xe {

inline __m512 exp512(__m512 x) {
  x = _mm512_max_ps(x, _mm512_set1_ps(-87.f));
  const __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f));
  const __m512 n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 f = _mm512_sub_ps(t, n);
  __m512 q = _mm512_set1_ps(1.5403530393381606e-4f);
  q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(1.3333558146428443e-3f));
  q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(9.6181291076284772e-3f));
  q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(5.5504108664821580e-2f));
  q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(2.4022650695910071e-1f));
  q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(6.9314718055994531e-1f));
  q = _mm512_fmadd_ps(q, f, _mm512_set1_ps(1.f));
  return _mm512_scalef_ps(q, n);
}

inline __m512 sigmoid512(__m512 x) {  // 1 / (1 + e^-x)
  return _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_add_ps(_mm512_set1_ps(1.f), exp512(_mm512_sub_ps(_mm512_setzero_ps(), x))));
}

inline __m512 silu512(__m512 x) { return _mm512_mul_ps(x, sigmoid512(x)); }

}  // namespace xe
