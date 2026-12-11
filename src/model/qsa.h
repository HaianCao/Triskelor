// qsa.h - Qwen4 QSA attention layer (gated GQA attention over indexer-selected tokens), CPU path.
//
// Per token at position p (matches tools/ref_model.py RefModel.attention and transformers'
// Qwen4MoeTextAttention + Qwen4MoeTextQSAIndexer):
//   [q|gate] per head = q_proj x (16 x 2 x 256);  k = k_proj x, v = v_proj x (2 x 256)
//   q, k: RMSNorm (1+w) per head, RoPE on the first 64 dims (theta 1e7, rotate_half)
//   indexer: [iq (4 x 128) | ik (128)] = index_qk_proj x
//            iq = RoPE(RMSNorm(iq))   per head
//            every 4 tokens: key_g = RoPE_{pos 4g}(RMSNorm(mean of the 4 raw ik))
//            score_g = sum_h relu(iq_h . key_g) / sqrt(128) over complete groups g < (p+1)/4
//   selected = top-(budget/4) groups by score (all of them if there are fewer), expanded
//              to tokens, + the tail tokens 4*floor((p+1)/4) .. p (includes p itself)
//   o_h = softmax(q_h . K_sel / 16) V_sel   (q head h uses kv head h / 8)
//   y = o_proj (o * sigmoid(gate))
#pragma once
#include <cstdint>
#include <vector>

#include "../kernels_cpu/q4nx_gemv.h"
#include "dense_offload.h"

namespace xe {

class IgpuQsa;

struct QsaDims {
  int hidden = 2048;
  int hq = 16, hkv = 2, d = 256;
  int rot = 64;  // partial rotary: head_dim * 0.25
  double theta = 1e7;
  int ihq = 4, idim = 128;  // indexer heads / head dim (1 indexer kv head)
  int budget = 2048;        // tokens; groups = budget / ratio
  int ratio = 4;            // compress ratio (group size)
  float eps = 1e-6f;
};

struct QsaWeights {  // views, not owned
  const uint8_t* q = nullptr;    // q4nx [hq*2*d][hidden]  (per head: 256 query rows then 256 gate rows)
  const uint8_t* k = nullptr;    // q4nx [hkv*d][hidden]
  const uint8_t* v = nullptr;    // q4nx [hkv*d][hidden]
  const uint8_t* o = nullptr;    // q4nx [hidden][hq*d]
  const uint8_t* idx = nullptr;  // q4nx [(ihq+1)*idim][hidden]
  const float* q_norm = nullptr;   // [d]
  const float* k_norm = nullptr;   // [d]
  const float* iq_norm = nullptr;  // [idim]
  const float* ik_norm = nullptr;  // [idim]
};

// What QsaCache::rollback needs, taken before a speculative verify pass.
struct QsaMark {
  int n = 0;
  std::vector<float> iraw;
};

// Per-layer, per-sequence cache: K/V (bf16, int8 or f32), compressed indexer keys, raw keys of the open group.
// int8 (q8): a K and a V buffer of [hkv][cap][d] int8 then [hkv][cap] float scales (row = scale * int8,
// scale = max |x| / 127), in the 16-bit buffers (kv_bf16() is true: they move to the GPU alike).
class QsaCache {
 public:
  void mark(QsaMark& m) const { m.n = n_, m.iraw = iraw_; }
  // Keep the first n tokens, m.n <= n <= size(), with at most ratio tokens added since mark().
  void rollback(const QsaMark& m, int n);
  // Back to the mark's length, however far: K/V and compressed keys past it are ignored, and the
  // raw keys of its open group come from the mark.
  void restore(const QsaMark& m) { n_ = m.n, iraw_ = m.iraw; }
  QsaCache(const QsaDims& d, int max_ctx, bool kv_bf16 = true, bool q8 = false);
  void reset() { n_ = 0; }
  int size() const { return n_; }
  int capacity() const { return max_ctx_; }
  // K/V and compressed keys are held for cap() tokens (the stride of the K/V rows): it starts at
  // min(max_ctx, 16k) and grows as tokens arrive (grow()), so a long max_ctx costs nothing until used
  int cap() const { return cap_; }
  void grow(int need);
  bool kv_bf16() const { return bf16_; }  // 16-bit buffers: bf16 or q8
  bool kv_q8() const { return q8_; }
  // K / V row r = h * cap() + t as f32: in tmp (d floats), or the f32 cache itself
  const float* krow(size_t r, float* tmp) const;
  const float* vrow(size_t r, float* tmp) const;
  size_t bytes() const;
  // K/V (bf16) moved into memory the GPU reads (contents kept); -1 if not
  void move_kv(IgpuQsa& g);
  int gpu_kv() const { return gpu_kv_; }

 private:
  friend class QsaLayer;
  QsaDims d_;
  int max_ctx_;
  int cap_;
  IgpuQsa* gpu_ = nullptr;
  bool bf16_, q8_;
  int n_ = 0;
  size_t elems(int cap) const;  // 16-bit elements of a K (or V) buffer of cap tokens
  void put(size_t r, const float* k, const float* v);
  const float* row(const uint16_t* buf, const std::vector<float>& f32, size_t r, float* tmp) const;
  // rows 0 .. rows-1 of every head: buffer `from` (cap cf) into `to` (cap ct)
  void copy_rows(const uint16_t* from, int cf, uint16_t* to, int ct, int rows) const;
  std::vector<uint16_t> k16v_, v16v_;
  uint16_t *k16_ = nullptr, *v16_ = nullptr;  // [hkv][max_ctx][d]: k16v_ / v16v_, or GPU-visible memory
  size_t kv_elems_ = 0;
  int gpu_kv_ = -1;
  std::vector<float> k32_, v32_;
  std::vector<float> ikeys_;  // [max_ctx/ratio][idim] compressed keys (after norm + RoPE)
  std::vector<float> iraw_;   // [ratio][idim] raw indexer keys of the open group
};

struct QsaTiming {  // accumulated microseconds
  double proj = 0, index = 0, attn = 0, proj_out = 0;
  long long selected = 0;  // tokens attended, summed over decoded tokens
  int tokens = 0;
};

class QsaLayer {
 public:
  QsaLayer(const QsaDims& d, const QsaWeights& w, int threads = 0);
  void decode(const float* x, QsaCache& c, float* y);  // one token at position c.size()
  void forward(const float* x, int T, QsaCache& c, float* y);

  bool exact_gemv = false;
  QsaTiming timing;
  DenseOffload* dense = nullptr;  // chunk projections elsewhere (NPU)
  IgpuQsa* gpu = nullptr;         // prefill attention on the iGPU (cache moved with move_kv)
  // M-RoPE: (t, h, w) rotary positions of every cache slot ([max_ctx][3], owned by the model);
  // nullptr: the slot index. Interleaved sections: frequency i uses h when i % 3 == 1 and
  // i < 3 * mrope_h, w when i % 3 == 2 and i < 3 * mrope_w, else t (text: t = h = w).
  const int32_t* mpos = nullptr;
  int mrope_h = 11, mrope_w = 10;
  double gpu_us = 0;
  QsaWeights& weights() { return w_; }
  const QsaDims& dims() const { return d_; }

 private:
  void rope(float* x, int pos) const;  // rotate the first d_.rot dims of x in place
  // everything after the projections for one token (inputs in qg_, k_, v_, iqk_; output in o_)
  void token_core(QsaCache& c);
  // one token at position c.size(): norms + RoPE of q (in qg) and k, K/V into the cache, the
  // indexer query (in iqk, normalized in place) and key group
  void prep_token(QsaCache& c, float* qg, float* k, const float* v, float* iqk);
  // the tokens a query at position n-1 attends (indexer query iq), in order
  void select_tokens(const QsaCache& c, int n, const float* iq, std::vector<int>& sel, std::vector<int>& order,
                     std::vector<float>& gscore, bool parallel);
  // the top groups by score (gscore[0 .. n/ratio-1]) and the tail, as select_tokens
  void choose_tokens(int n, const float* gscore, std::vector<int>& order, std::vector<int>& sel) const;
  // select_tokens for queries at positions p0+t (t in [t0, t1)), indexer rows I: the group scores
  // in blocks of groups shared by all the queries (the same dot products), then the choice per query.
  // Writes sel rows (stride smax) and counts; returns the tokens selected.
  long long select_batch(const QsaCache& c, int p0, int t0, int t1, const float* I, int ldi, uint32_t* sel, int smax,
                         uint32_t* cnt);
  // attention of one query (qg: prepared q|gate of every head) over sel, single thread; o [hq*d]
  void attend_one(const QsaCache& c, const float* qg, const int* sel, int S, float* o, float* sc) const;
  // prefill: queries at positions p0 .. p0+Td-1 that see every earlier position (no selection),
  // blocked (flash) attention; Q rows prepared (stride ldq), O rows [hq*d] (stride ldo)
  void attn_dense(const QsaCache& c, const float* Q, int ldq, int p0, int Td, float* O, int ldo);
  // prefill on the iGPU: selections of queries p0 + Td .. p0 + T - 1 (indexer rows I), then the
  // attention of all T (q rows in gpu->q(), output in gpu->out())
  void attn_gpu(QsaCache& c, const float* I, int ldi, int p0, int Td, int T);
  QsaDims d_;
  QsaWeights w_;
  int threads_;
  std::vector<float> qg_, k_, v_, iqk_, o_, score_, part_;
  std::vector<int> sel_, order_;
  std::vector<float> gscore_, kt_, vf_, bscore_;  // bscore_: select_batch scores  // kt_: K^T f32 [hkv][d][Np], vf_: V f32 [hkv][Np][d] (attn_dense)
  std::vector<double> inv_freq_;
  Q8Buf xq_, oq_;
};

}  // namespace xe
