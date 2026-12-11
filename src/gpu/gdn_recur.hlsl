// gdn_recur.hlsl - the chunked gated delta rule (GdnLayer::mix_chunk step 2) for IgpuGdn, in two
// kernels (dxc, Shader Model 6, built into headers by CMakeLists.txt):
//   gdn_ab  per (block of L tokens, value head), all in parallel: the block's L x L matrices
//           A[t][i] = beta_t e^{G_t-G_i} (k_t.k_i) (i < t) and B[t][i] = e^{G_t-G_i} (q_t.k_i) (i <= t)
//   gdn     per value head: the blocks in order, the state in registers:
//           u_t = beta_t (v_t - e^{G_t} (S0^T k_t)) - sum_{i<t} A[t][i] u_i
//           o_t = e^{G_t} (S0^T q_t) + sum_{i<=t} B[t][i] u_i
//           S   = e^{G_L} S0 + sum_t e^{G_L-G_t} k_t u_t^T
// G: prefix sums of the log decays inside each block (the CPU writes them, see IgpuGdn::gates()).
ByteAddressBuffer QKV : register(t0);  // [T][C]: q (scaled) | k | v
ByteAddressBuffer GT : register(t1);   // G [T][HV], then beta at GOFF: [T][HV]
RWByteAddressBuffer S : register(u0);  // [HV][DK][DV]
RWByteAddressBuffer O : register(u1);  // [T][VD]
RWByteAddressBuffer AB : register(u2); // [blocks][HV][2][L][L]
cbuffer Cb : register(b0) { uint T; uint C; uint KD; uint HV; uint VD; uint REP; uint GOFF; uint pad; };
#define L 16
#define DK 128
#define DV 128

float gG(uint t, uint h) { return asfloat(GT.Load((t * HV + h) * 4)); }
float gB(uint t, uint h) { return asfloat(GT.Load((GOFF + t * HV + h) * 4)); }

[numthreads(L * L, 1, 1)]
void gdn_ab(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
  const uint blk = gid.x, h = gid.y, kh = h / REP, b0 = blk * L, n = min(L, T - b0);
  const uint t = tid / L, i = tid % L;
  float a = 0, b = 0;
  if (t < n && i <= t) {
    const uint kt = (b0 + t) * C + KD + kh * DK, ki = (b0 + i) * C + KD + kh * DK, qt = (b0 + t) * C + kh * DK;
    float4 kk = 0, qk = 0;
    [unroll] for (uint d = 0; d < DK; d += 4) {
      const float4 k_i = asfloat(QKV.Load4((ki + d) * 4));
      kk += asfloat(QKV.Load4((kt + d) * 4)) * k_i;
      qk += asfloat(QKV.Load4((qt + d) * 4)) * k_i;
    }
    const float D = exp(gG(b0 + t, h) - gG(b0 + i, h));
    a = i < t ? gB(b0 + t, h) * D * (kk.x + kk.y + kk.z + kk.w) : 0;
    b = D * (qk.x + qk.y + qk.z + qk.w);
  }
  const uint base = ((blk * HV + h) * 2 * L * L + tid) * 4;
  AB.Store(base, asuint(a));
  AB.Store(base + L * L * 4, asuint(b));
}

float4 s4(float s[DK], uint r) { return float4(s[r], s[r + 1], s[r + 2], s[r + 3]); }

// gdn: one workgroup per value head (gid.x), one thread per state column (tid) with its 128 rows in
// registers; the block's K and Q rows staged in shared memory once. (Tried: 4 row slices of 32 with
// shared-memory reductions, 19 ms; K, Q from the buffers, no shared memory, 19 ms; this, 12 ms. FXC
// kept the register arrays in scratch memory: 38+ ms.)
groupshared float4 Kc[L][DK / 4];
groupshared float4 Qc[L][DK / 4];

[numthreads(DV, 1, 1)]
void gdn(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
  const uint h = gid.x, kh = h / REP, j = tid;
  float s[DK];
  [unroll] for (uint r = 0; r < DK; ++r) s[r] = asfloat(S.Load(((h * DK + r) * DV + j) * 4));
  for (uint b0 = 0; b0 < T; b0 += L) {
    const uint n = min(L, T - b0), blk = b0 / L, ab = (blk * HV + h) * 2 * L * L;
    GroupMemoryBarrierWithGroupSync();  // the last block's reads are done
    [unroll] for (uint e = 0; e < L * DK / 4 / DV; ++e) {
      const uint f = e * DV + tid, t = f / (DK / 4), q4 = f % (DK / 4);
      float4 kv = 0, qv = 0;
      if (t < n) {
        kv = asfloat(QKV.Load4(((b0 + t) * C + KD + kh * DK + q4 * 4) * 4));
        qv = asfloat(QKV.Load4(((b0 + t) * C + kh * DK + q4 * 4) * 4));
      }
      Kc[t][q4] = kv, Qc[t][q4] = qv;
    }
    GroupMemoryBarrierWithGroupSync();
    float u[L];
    [unroll] for (uint t = 0; t < L; ++t) {
      u[t] = 0;
      if (t < n) {
        float4 a = 0, c = 0;
        [unroll] for (uint r = 0; r < DK; r += 4) {
          const float4 sv = s4(s, r);
          a += Kc[t][r / 4] * sv;
          c += Qc[t][r / 4] * sv;
        }
        const float eG = exp(gG(b0 + t, h)), beta = gB(b0 + t, h);
        const float v = asfloat(QKV.Load(((b0 + t) * C + 2 * KD + h * DV + j) * 4));
        float x = beta * (v - eG * (a.x + a.y + a.z + a.w));
        [unroll] for (uint i = 0; i < t; ++i) x -= asfloat(AB.Load((ab + t * L + i) * 4)) * u[i];
        u[t] = x;
        float o = eG * (c.x + c.y + c.z + c.w);
        [unroll] for (uint i = 0; i <= t; ++i) o += asfloat(AB.Load((ab + L * L + t * L + i) * 4)) * u[i];
        O.Store(((b0 + t) * VD + h * DV + j) * 4, asuint(o));
      }
    }
    const float GL = gG(b0 + n - 1, h), eGL = exp(GL);
    [unroll] for (uint r = 0; r < DK; ++r) s[r] *= eGL;
    [unroll] for (uint t = 0; t < L; ++t) {
      const float w = t < n ? exp(GL - gG(b0 + t, h)) * u[t] : 0;
      [unroll] for (uint r = 0; r < DK; r += 4) {
        const float4 kv = Kc[t][r / 4];
        s[r] += kv.x * w, s[r + 1] += kv.y * w, s[r + 2] += kv.z * w, s[r + 3] += kv.w * w;
      }
    }
  }
  [unroll] for (uint r = 0; r < DK; ++r) S.Store(((h * DK + r) * DV + j) * 4, asuint(s[r]));
}
