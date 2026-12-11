// gdn.h - Gated DeltaNet token mixer of Qwen4 (CPU path).
//
// Per token (matches tools/ref_model.py RefModel.gdn and transformers' Qwen4MoeTextGatedDeltaNet):
//   qkv = W_qkv x (8192)  z = W_z x (4096)  a = W_a x, b = W_b x (32)
//   c   = silu(causal depthwise conv1d(qkv), kernel 4, state = 3 previous qkv)
//   q, k, v = split(c, 2048, 2048, 4096); per head: q = l2norm(q)/sqrt(128), k = l2norm(k)
//   value head h uses key head h / (Hv/Hk)
//   g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b)
//   S_h = exp(g_h) S_h;  S_h += k (beta (v - S_h^T k))^T;  o_h = S_h^T q      (S_h [dk][dv], fp32)
//   o_h = norm_w * rmsnorm(o_h) * sigmoid(z_h)        (output_gate_type "sigmoid"; plain w, no 1+w)
//   y = W_out o (2048)
#pragma once
#include <cstdint>
#include <vector>

#include "../kernels_cpu/q4nx_gemv.h"
#include "dense_offload.h"

namespace xe {
class IgpuGdn;

struct GdnDims {
  int hidden = 2048;
  int hk = 16, hv = 32, dk = 128, dv = 128;
  int conv_k = 4;
  float eps = 1e-6f;
  bool gate_sigmoid = true;  // output_gate_type: sigmoid (Qwen4) or silu
  int key_dim() const { return hk * dk; }
  int value_dim() const { return hv * dv; }
  int conv_dim() const { return 2 * key_dim() + value_dim(); }
};

// Views into weight memory (not owned).
struct GdnWeights {
  const uint8_t* qkv = nullptr;  // q4nx [conv_dim][hidden]
  const uint8_t* z = nullptr;    // q4nx [value_dim][hidden]
  const uint8_t* out = nullptr;  // q4nx [hidden][value_dim]
  const uint16_t* a = nullptr;   // bf16 [hv][hidden]
  const uint16_t* b = nullptr;   // bf16 [hv][hidden]
  const float* conv = nullptr;   // [conv_dim][conv_k]
  const float* a_log = nullptr;  // [hv]
  const float* dt_bias = nullptr;  // [hv]
  const float* norm = nullptr;   // [dv]
};

// Recurrent state of one layer for one sequence (~2 MB): reset / copy for speculative decoding.
struct GdnState {
  std::vector<float> conv;  // [conv_k-1][conv_dim], oldest first
  std::vector<float> S;     // [hv][dk][dv]
  explicit GdnState(const GdnDims& d)
      : conv(size_t(d.conv_k - 1) * d.conv_dim(), 0.f), S(size_t(d.hv) * d.dk * d.dv, 0.f) {}
  void reset();
  void copy_from(const GdnState& o) { conv = o.conv, S = o.S; }
};

struct GdnTiming {  // accumulated microseconds
  double proj_in = 0, conv = 0, recur = 0, proj_out = 0;
  int tokens = 0;
};

class GdnLayer {
 public:
  GdnLayer(const GdnDims& d, const GdnWeights& w, int threads = 0);
  // y[hidden] for one token x[hidden]; updates st.
  void decode(const float* x, GdnState& st, float* y);
  // T tokens in order: projections as GEMMs over the chunk, recurrence token by token. x, y: [T][hidden].
  void forward(const float* x, int T, GdnState& st, float* y);

  bool exact_gemv = false;  // tests: dequantized float GEMV instead of the int8-activation path
  bool chunked_recur = true;  // forward(): chunked delta rule (matrix products); false = token by token
  int recur_block = 16;      // tokens per block of the chunked delta rule (multiple of 16)
  // Speculative verify: when set, forward() of T > 1 tokens runs the recurrence token by token and
  // stores the state after each token but the last in (*history)[t] (resized as needed), so the
  // caller can roll back to any prefix of the chunk.
  std::vector<GdnState>* history = nullptr;
  GdnTiming timing;
  DenseOffload* dense = nullptr;  // chunk projections elsewhere (NPU)
  IgpuGdn* gpu = nullptr;         // chunk recurrence on the iGPU (shared by the layers)
  double gpu_us = 0;              // its GPU time, accumulated
  GdnWeights& weights() { return w_; }
  const GdnDims& dims() const { return d_; }

 private:
  void gemv(const uint8_t* w, int n, int k, const float* x, Q8Buf& q, float* y);
  // conv + norms + delta rule + gated norm for one token, given its projections (qkv modified in place)
  void mix_token(float* qkv, const float* z, const float* a, const float* b, GdnState& st, float* o);
  // T tokens as T mix_token calls (same arithmetic, same order), each head's state kept in cache
  // across the tokens; hist[t] (t < T-1) gets the state after token t
  void mix_tokens(float* qkv, const float* z, const float* ab, int T, GdnState& st, float* o, std::vector<GdnState>* hist);
  // the same for T tokens at once: chunked delta rule (see gdn.cpp)
  // on_gpu: qkv and o are gpu's buffers, the recurrence runs there
  void mix_chunk(float* qkv, const float* z, const float* ab, int T, GdnState& st, float* o, bool on_gpu = false);
  GdnDims d_;
  GdnWeights w_;
  int threads_;
  std::vector<float> qkv_, z_, a_, b_, o_;
  std::vector<float> wT_;  // conv taps [conv_k][conv_dim] (chunk path)
  Q8Buf xq_, oq_;
};

}  // namespace xe
