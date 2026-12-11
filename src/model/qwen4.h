// qwen4.h - the whole Qwen4 MoE text model on the CPU, loaded from a .myllm export.
//
//   h = embed(id); x = [h, h, h, h]                         (4 hyper-connection streams)
//   per layer: (PLE before layer ple_layer_ids-1) x += ple(x, ids)
//              a, inj = attn_hc(x); a = GDN | QSA (a); x += [a * inj_s]
//              m, inj = mlp_hc(x);  m = MoE(m);        x += [m * inj_s]
//   logits = lm_head(mixer(x))
// Mirrors tools/ref_model.py RefModel.forward; the tensor names passed to `trace` are the same
// (embed, ple_out, attn_in, attn_out, mlp_in, mlp_out, layer_out, final).
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../host/myllm.h"
#include "gdn.h"
#include "moe.h"
#include "qsa.h"

namespace xe {

class IgpuGemv;
class IgpuGdn;
class IgpuQsa;

struct Qwen4Options {
  int threads = 8;
  int max_ctx = 4096;
  bool exact = false;    // float GEMV everywhere and f32 KV (tests against ref_model)
  bool kv_bf16 = true;   // ignored when exact
  bool kv_q8 = false;    // K/V rows as int8 + a scale per (token, kv head), half of bf16 (needs kv_bf16)
  int chunk = 64;        // prefill chunk (tokens); 1 = token by token
  bool mtp = false;      // load the MTP head (mtp.bin + mtp_experts.bin, export_weights.py --mtp)
};

struct Qwen4Timing {  // accumulated microseconds
  double embed = 0, ple = 0, hc = 0, mixer = 0, gdn = 0, qsa = 0, moe = 0, lm_head = 0, mtp = 0, rollback = 0;
  int tokens = 0;
};

class Qwen4Model {
 public:
  Qwen4Model(const std::string& myllm_dir, const Qwen4Options& opt = {});
  ~Qwen4Model();

  void reset();  // new sequence
  // Embeddings of an image ([gh*gw][hidden], gh x gw: the merged token grid) for the next run of
  // gh*gw image pad tokens fed to forward(): those tokens take these rows instead of the token
  // embedding and 3-D positions (t, h, w) = start + (0, row, col); the text after the image
  // continues at start + max(gh, gw) (M-RoPE, transformers get_rope_index).
  void queue_image(std::vector<float> emb, int gh, int gw);
  // the pad ids that take queued rows: <|image_pad|> and <|video_pad|> (one queued entry per frame pair)
  void set_image_token(int image, int video = -1) { image_id_ = image, video_id_ = video; }
  int queued_images() const { return int(imgs_.size()); }
  // Run T tokens in order. logits: [T][vocab], or [vocab] for the last token only if last_only.
  void forward(const int* ids, int T, float* logits, bool last_only = false);

  int vocab() const { return vocab_; }
  int expert_group() const { return expert_group_; }  // routed experts' q4nx group (32 or 64)
  // q4nx group of the dense projections (GDN / QSA / HC; the header's "group", default 32)
  int dense_group() const;
  // XE_IMATRIX_DENSE: write the dense imatrix gathered by q4nx_gemm (mean x^2 per input column of
  // every q4nx tensor of the main model; text index + float32 data, see qwen4.cpp)
  void save_dense_imatrix(const std::string& path) const;
  size_t expert_bytes() const { return expert_bytes_; }
  int hidden() const { return H_; }
  int layers() const { return int(layers_.size()); }
  int position() const { return pos_; }
  int max_ctx() const { return opt_.max_ctx; }
  size_t kv_bytes() const;  // the QSA KV caches (main + MTP), allocated up front for max_ctx
  const MoeLayer& moe(int layer) const;
  ExpertSource* experts() { return experts_.get(); }
  // Routed experts of the main layers elsewhere (the NPU); nullptr: CPU. Not owned.
  void set_offload(ExpertOffload* o);
  // Dense projections of the main layers' GDN / QSA in prefill (nullptr: CPU). Moves the
  // matrices it takes into its own memory; every path reads them there. Not owned.
  void set_dense_offload(DenseOffload* d);
  // Bytes of the matrices set_dense_offload() would offer (for sizing the offload's buffer).
  size_t dense_bytes() const;
  // Where the main layers read routed experts (nullptr: experts.bin mapped). Not owned.
  void set_expert_source(ExpertSource* src);
  void set_prefetch(bool on, int k = 8);  // decode: prefetch the next layer's k most likely experts
  // lm_head of one row shared with the iGPU (rows split so both finish together); nullptr: CPU
  void set_lm_head_gpu(IgpuGemv* g) { lm_gpu_ = g; }
  // the GDN chunk recurrence on the iGPU (chunks of up to opt.chunk tokens); its adapter name
  const char* enable_gdn_gpu();
  const char* enable_qsa_gpu();  // prefill attention; moves the layers' K/V caches to GPU memory
  const IgpuQsa* qsa_gpu() const { return qsa_gpu_.get(); }
  double qsa_gpu_ms() const;
  double gdn_gpu_ms() const;  // its GPU time so far
  const uint8_t* lm_head_weights() const { return lm_head_; }
  // prefetch accuracy over all layers: predicted, of which right
  std::pair<long long, long long> prediction_stats() const;
  // Sums of the layers' own timings (GDN, QSA, MoE parts) since the last call, in ms; resets them.
  std::string sublayer_timing();

  // Last layer output (all hc streams) of every token of the last forward(): [T][hc * hidden].
  const float* hidden_rows() const { return hid_.data(); }
  int hidden_width() const { return S_ * H_; }

  // Speculative verify: begin_verify(), forward() of K <= 4 tokens, then commit(m) keeps the first
  // m (1 <= m <= K) and rolls every state (GDN, QSA KV, PLE) back to that point.
  void begin_verify();
  void commit(int m);

  // The sequence state at this point (GDN states, QSA and MTP cache lengths, PLE history): restore()
  // returns to it after any number of further tokens. ~2 MB per GDN layer; K/V stay in place.
  struct Snapshot;
  std::shared_ptr<Snapshot> snapshot() const;
  void restore(const Snapshot& s);

  // MTP head. Row t: the main model's last-layer output at some position p+t (hidden_rows() layout)
  // and the token at p+t+1. Appends T entries to the MTP's own KV cache (positions must follow on
  // from the previous call) and gives the logits of the last row: the guess for the token at p+T+1.
  bool has_mtp() const { return bool(mtp_); }
  // all_rows: logits [T][vocab] for every row instead.
  void mtp_forward(const float* hidden, const int* next_ids, int T, float* logits, bool all_rows = false);
  int mtp_position() const;
  // Chained drafts: the MTP layer's own output (hc streams, before its mixer) of the last row of the
  // last mtp_forward(), in the hidden_rows() layout, goes into the next draft step in place of the
  // main model's row. mtp_mark() before those steps, mtp_restore() drops the entries they appended.
  // slot: two independent marks (0: the draft chain, 1: the last entries of a reply, Generator)
  const float* mtp_hidden_last() const;
  void mtp_mark(int slot = 0);
  void mtp_restore(int slot = 0);

  // trace(name, layer (-1 for model-level), data, n floats)
  std::function<void(const char*, int, const float*, int)> trace;
  Qwen4Timing timing;

 private:
  struct HyperConn;
  struct Ple;
  struct Layer;
  struct Mtp;
  void step(int id, float* logits);
  void gemv(const uint8_t* w, int n, int k, const float* x, Q8Buf& q, float* y);
  void hc_mix(const HyperConn& hc, const float* x, float* out, float* inj);
  void ple_forward(Ple& p, int id, float* x);
  void ple_rows(Ple& p, int id, float* e);                        // n-gram ids -> embedding rows [edim]
  void ngram_rows(const Ple& p, const int* h, int i, int le, int64_t* rows) const;  // table rows of token h[i]
  void ple_prefetch(const Ple& p, const int* ids, int n) const;  // start reading the table pages of the next n tokens
  void ple_post(Ple& p, float* key, const float* val, float* x);  // after key/value projections
  void chunk(const int* ids, int T, float* logits, bool last_only);
  void hc_mix_chunk(const HyperConn& hc, const float* X, int T, float* out, float* inj);
  void gemm(const uint8_t* w, int n, int k, const float* X, int T, float* Y);
  void inject_rows(float* X, const float* B, const float* INJ, int T);

  Qwen4Options opt_;
  std::unique_ptr<Myllm> m_;
  int H_, S_, vocab_, eos_;
  float eps_;
  std::vector<std::unique_ptr<Layer>> layers_;
  std::unique_ptr<HyperConn> mixer_;
  std::unique_ptr<FlatExperts> experts_;
  const uint8_t* embed_ = nullptr;
  size_t embed_row_ = 0;
  const uint8_t* lm_head_ = nullptr;
  int expert_group_ = 32;
  size_t expert_bytes_ = 0;
  IgpuGemv* lm_gpu_ = nullptr;
  std::unique_ptr<IgpuGdn> gdn_gpu_;
  std::unique_ptr<IgpuQsa> qsa_gpu_;
  double lm_frac_ = 0.5;  // share of lm_head rows on the iGPU, adapted every call
  void lm_head_row(const float* x, float* logits);
  // T rows (verify passes): iGPU and CPU split the vocabulary as lm_head_row does (T <= 4)
  void lm_head_rows(const float* X, int T, float* logits);
  double lm_frac_rows_[5] = {0.5, 0.5, 0.5, 0.5, 0.5};
  int pos_ = 0;
  // M-RoPE: positions of every slot [max_ctx][3] (the QSA layers read them), the text offset
  // (position - slot) and the image being fed
  struct ImgQ {
    std::vector<float> e;
    int gh = 0, gw = 0;
  };
  std::vector<int32_t> mpos_;
  int rdelta_ = 0, img_k_ = 0, img_start_ = 0, image_id_ = 248056, video_id_ = 248057;
  std::deque<ImgQ> imgs_;
  std::vector<ImgQ> used_imgs_;
  std::vector<const float*> erow_;  // per token of the current forward(): image row or nullptr
  int erow_off_ = 0;
  void assign_positions(const int* ids, int T);
  std::vector<float> hid_;  // see hidden_rows()
  bool verifying_ = false;
  int verify_pos_ = 0;
  std::unique_ptr<Mtp> mtp_;
  // scratch
  std::vector<float> x_, hn_, a_, b_, lr_, inj_, big_;
  std::unique_ptr<Q8Buf> q_hidden_, q_hc_, q_lr_, q_ple_;
  DenseOffload* dense_ = nullptr;  // also takes the hyper-connection pair in prefill
  // chunk scratch
  std::vector<float> cX_, cA_, cB_, cINJ_, cHN_, cLR_, cBIG_, cE_, cK_, cV_;
  std::map<int, std::unique_ptr<Q8Mat>> qmat_;
};

}  // namespace xe
