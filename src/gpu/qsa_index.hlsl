// qsa_index.hlsl - QSA indexer scores of a batch of prefill queries (QsaLayer::select_batch's
// scoring) for IgpuQsa: S[q][g] = INV * sum_h max(q_h . key_g, 0) over the IHQ indexer heads,
// for the groups g < min(GMAX, (BASE + q) / G) the query sees (the rest is left as it is).
// One workgroup: 64 queries x 64 groups; thread (tq, tg): queries tq + 16 i, groups tg + 16 j.
ByteAddressBuffer IQ : register(t0);   // indexer query rows [rows][LDI] f32: head h at h * 128
ByteAddressBuffer IK : register(t1);   // compressed keys [groups][128] f32
RWByteAddressBuffer S : register(u0);  // [NQ][GMAX] f32
cbuffer Cb : register(b0) { uint NQ; uint LDI; uint GMAX; uint BASE; float INV; uint R0; uint IHQ; uint G; };

#define DI 128
#define KC 32  // dimensions per step

groupshared float qs[64][KC + 1];
groupshared float ks[64][KC + 1];

[numthreads(256, 1, 1)]
void qsa_index(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex) {
  const uint g0 = gid.x * 64, q0 = gid.y * 64;
  const uint tq = tid / 16, tg = tid % 16;
  float tot[4][4];
  [unroll] for (uint i = 0; i < 4; ++i) [unroll] for (uint j = 0; j < 4; ++j) tot[i][j] = 0;
  for (uint h = 0; h < IHQ; ++h) {
    float acc[4][4];
    [unroll] for (uint i2 = 0; i2 < 4; ++i2) [unroll] for (uint j2 = 0; j2 < 4; ++j2) acc[i2][j2] = 0;
    for (uint kc = 0; kc < DI; kc += KC) {
      [unroll] for (uint e = 0; e < 8; ++e) {
        const uint x = tid + 256 * e, r = x / KC, c = x % KC;
        const uint q = q0 + r, g = g0 + r;
        qs[r][c] = q < NQ ? asfloat(IQ.Load(((R0 + q) * LDI + h * DI + kc + c) * 4)) : 0;
        ks[r][c] = g < GMAX ? asfloat(IK.Load((g * DI + kc + c) * 4)) : 0;
      }
      GroupMemoryBarrierWithGroupSync();
      [unroll] for (uint c2 = 0; c2 < KC; ++c2) {
        float a[4], b[4];
        [unroll] for (uint i3 = 0; i3 < 4; ++i3) a[i3] = qs[tq + 16 * i3][c2];
        [unroll] for (uint j3 = 0; j3 < 4; ++j3) b[j3] = ks[tg + 16 * j3][c2];
        [unroll] for (uint i4 = 0; i4 < 4; ++i4) [unroll] for (uint j4 = 0; j4 < 4; ++j4) acc[i4][j4] = mad(a[i4], b[j4], acc[i4][j4]);
      }
      GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint i5 = 0; i5 < 4; ++i5) [unroll] for (uint j5 = 0; j5 < 4; ++j5) tot[i5][j5] += max(acc[i5][j5], 0);
  }
  [unroll] for (uint i6 = 0; i6 < 4; ++i6) {
    const uint q = q0 + tq + 16 * i6;
    if (q >= NQ) continue;
    const uint ng = min(GMAX, (BASE + q) / G);
    [unroll] for (uint j6 = 0; j6 < 4; ++j6) {
      const uint g = g0 + tg + 16 * j6;
      if (g < ng) S.Store((q * GMAX + g) * 4, asuint(tot[i6][j6] * INV));
    }
  }
}
