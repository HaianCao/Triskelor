// qsa_attn.hlsl - QSA attention of a chunk of queries over the tokens each one selected
// (QsaLayer::attend_one, prefill), for IgpuQsa. dxc, Shader Model 6 (CMakeLists.txt).
//
// One workgroup per (query t, kv head g): its REP query heads (q in shared memory) over the S
// selected tokens in blocks of NB, online softmax; o_h = softmax(q_h . K / sqrt(D)) V * sigmoid(gate_h).
// The selection: CNT[t] tokens SEL[t][0..], or, when bit 31 of CNT[t] is set, tokens 0 .. CNT[t]-1.
// K, V: the layer's bf16 cache [HKV][MAXCTX][D]; built with KV8: int8 [HKV][MAXCTX][D] then float
// scales [HKV][MAXCTX] (row = scale * int8, QsaCache q8).
ByteAddressBuffer QG : register(t0);   // [T][HQ][2][D] f32: q (normed, rotated) | gate
ByteAddressBuffer SEL : register(t1);  // [T][SMAX] u32
ByteAddressBuffer CNT : register(t2);  // [T] u32
ByteAddressBuffer K : register(t3);    // bf16
ByteAddressBuffer V : register(t4);    // bf16
RWByteAddressBuffer O : register(u0);  // [T][HQ][D] f32
cbuffer Cb : register(b0) { uint T; uint HQ; uint MAXCTX; uint SMAX; float SCALE; uint T0; uint p1; uint p2; };
#define D 256
#define REP 8
#define NB 256

groupshared float4 qs[REP][D / 4];
groupshared float P[REP][NB];
groupshared uint idx[NB];
groupshared float redm[REP][32];
groupshared float reds[REP][32];
groupshared float mrun[REP];
groupshared float lrun[REP];
groupshared float alph[REP];

float lo16(uint x) { return asfloat(x << 16); }
float hi16(uint x) { return asfloat(x & 0xffff0000u); }
float4 i8x4(uint w) { return float4(int4(w << 24, w << 16, w << 8, w) >> 24); }

[numthreads(NB, 1, 1)]
void qsa(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
  const uint t = T0 + gid.x, g = gid.y, h0 = g * REP;  // queries T0 .. T-1
  const uint cnt = CNT.Load(t * 4), S = cnt & 0x7fffffffu;
  const bool all = (cnt >> 31) != 0;
  {  // q rows of the group's heads, scaled
    const uint r = tid / 32, c = tid % 32;  // 8 heads x 32 threads, 2 float4 each
    [unroll] for (uint e = 0; e < 2; ++e) {
      const uint q4 = c * 2 + e;
      qs[r][q4] = asfloat(QG.Load4((((t * HQ + h0 + r) * 2) * D + q4 * 4) * 4)) * SCALE;
    }
  }
  if (tid < REP) mrun[tid] = -1e30f, lrun[tid] = 0;
  const uint dg = tid % 64, sl = tid / 64;  // P V: dimensions 4 dg .. 4 dg + 3, tokens of quarter sl
  float4 o[REP];
  [unroll] for (uint r = 0; r < REP; ++r) o[r] = 0;
  const uint kvbase = g * MAXCTX;
  for (uint c0 = 0; c0 < S; c0 += NB) {
    const uint n = min(NB, S - c0);
    const uint i = c0 + tid;
    idx[tid] = tid < n ? (all ? i : SEL.Load((t * SMAX + i) * 4)) : 0;
    GroupMemoryBarrierWithGroupSync();
    // scores: thread tid -> token tid of the block, all REP heads
    {
      float s[REP];
      [unroll] for (uint r = 0; r < REP; ++r) s[r] = 0;
      if (tid < n) {
#ifdef KV8
        const uint row = kvbase + idx[tid], kb = row * D;  // bytes
        [loop] for (uint d16 = 0; d16 < D / 16; ++d16) {
          const uint4 w = K.Load4(kb + d16 * 16);
          [unroll] for (uint r = 0; r < REP; ++r)
            s[r] += dot(qs[r][d16 * 4], i8x4(w.x)) + dot(qs[r][d16 * 4 + 1], i8x4(w.y)) + dot(qs[r][d16 * 4 + 2], i8x4(w.z)) +
                    dot(qs[r][d16 * 4 + 3], i8x4(w.w));
        }
        const float ks = asfloat(K.Load((HQ / REP) * MAXCTX * D + row * 4));
        [unroll] for (uint r = 0; r < REP; ++r) s[r] *= ks;
#else
        const uint kb = (kvbase + idx[tid]) * D * 2;  // bytes
        [loop] for (uint d8 = 0; d8 < D / 8; ++d8) {
          const uint4 w = K.Load4(kb + d8 * 16);
          const float4 ka = float4(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y));
          const float4 kc = float4(lo16(w.z), hi16(w.z), lo16(w.w), hi16(w.w));
          [unroll] for (uint r = 0; r < REP; ++r) s[r] += dot(qs[r][d8 * 2], ka) + dot(qs[r][d8 * 2 + 1], kc);
        }
#endif
      }
      [unroll] for (uint r = 0; r < REP; ++r) P[r][tid] = tid < n ? s[r] : -1e30f;
    }
    GroupMemoryBarrierWithGroupSync();
    // block max and sum per head: thread (head r, lane l) over P[r][8l .. 8l+7]
    const uint r = tid / 32, l = tid % 32;
    float mx = -1e30f;
    [unroll] for (uint k = 0; k < 8; ++k) mx = max(mx, P[r][l * 8 + k]);
    redm[r][l] = mx;
    GroupMemoryBarrierWithGroupSync();
    float m = mrun[r];
    [unroll] for (uint k = 0; k < 32; ++k) m = max(m, redm[r][k]);
    float sum = 0;
    [unroll] for (uint k = 0; k < 8; ++k) {
      const float e = l * 8 + k < n ? exp(P[r][l * 8 + k] - m) : 0;
      P[r][l * 8 + k] = e, sum += e;
    }
    reds[r][l] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (l == 0) {
      float ss = 0;
      [unroll] for (uint k = 0; k < 32; ++k) ss += reds[r][k];
      const float a = exp(mrun[r] - m);
      alph[r] = a, lrun[r] = lrun[r] * a + ss, mrun[r] = m;
    }
    GroupMemoryBarrierWithGroupSync();
    // o += P V: thread (4 dimensions dg, a quarter sl of the block's tokens), P read 4 tokens at a time
    [unroll] for (uint rr = 0; rr < REP; ++rr) o[rr] *= alph[rr];
    if (sl * (NB / 4) < n) {
      [loop] for (uint j = sl * (NB / 4); j < (sl + 1) * (NB / 4); j += 4) {
        float4 pj[REP];
        [unroll] for (uint rr = 0; rr < REP; ++rr) pj[rr] = float4(P[rr][j], P[rr][j + 1], P[rr][j + 2], P[rr][j + 3]);
        [unroll] for (uint k = 0; k < 4; ++k) {
#ifdef KV8
          const uint row = kvbase + idx[j + k];
          const float4 v = i8x4(V.Load(row * D + dg * 4)) * asfloat(V.Load((HQ / REP) * MAXCTX * D + row * 4));
#else
          const uint2 w = V.Load2((kvbase + idx[j + k]) * D * 2 + dg * 8);
          const float4 v = float4(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y));
#endif
          [unroll] for (uint rr = 0; rr < REP; ++rr) o[rr] += pj[rr][k] * v;
        }
      }
    }
    GroupMemoryBarrierWithGroupSync();
  }
  // the quarters' sums, through P (as [REP][D])
  [unroll] for (uint s = 1; s < 4; ++s) {
    if (sl == s) {
      [unroll] for (uint rr = 0; rr < REP; ++rr) {
        P[rr][dg * 4] = o[rr].x, P[rr][dg * 4 + 1] = o[rr].y, P[rr][dg * 4 + 2] = o[rr].z, P[rr][dg * 4 + 3] = o[rr].w;
      }
    }
    GroupMemoryBarrierWithGroupSync();
    if (sl == 0) {
      [unroll] for (uint rr = 0; rr < REP; ++rr) o[rr] += float4(P[rr][dg * 4], P[rr][dg * 4 + 1], P[rr][dg * 4 + 2], P[rr][dg * 4 + 3]);
    }
    GroupMemoryBarrierWithGroupSync();
  }
  if (sl == 0) {
    [unroll] for (uint rr = 0; rr < REP; ++rr) {
      const uint h = h0 + rr, base = ((t * HQ + h) * D + dg * 4) * 4;
      const float4 gate = asfloat(QG.Load4((((t * HQ + h) * 2 + 1) * D + dg * 4) * 4));
      O.Store4(base, asuint(o[rr] / lrun[rr] / (1 + exp(-gate))));
    }
  }
}
