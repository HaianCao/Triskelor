// qwen4.cpp - see qwen4.h.
#include "qwen4.h"

#include "../gpu/igpu_gdn.h"
#include "../gpu/igpu_qsa.h"
#include "../gpu/igpu_gemv.h"

#include <immintrin.h>
#include "kernels_cpu/vmath.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include "host/myllm.h"

namespace xe {

namespace {
using clk = std::chrono::steady_clock;
double us_since(clk::time_point t0) { return std::chrono::duration<double, std::micro>(clk::now() - t0).count(); }
inline float silu(float x) { return x / (1.f + std::exp(-x)); }
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// RMSNorm with (1 + w) per group of `group` features: out = x / rms(x_group) * (1 + w)
void rms_norm_groups(const float* x, const float* w, float* out, int n, int group, float eps) {
  if (group % 16 == 0) {
    for (int g0 = 0; g0 < n; g0 += group) {
      __m512 ss = _mm512_setzero_ps();
      for (int i = 0; i < group; i += 16) {
        const __m512 v = _mm512_loadu_ps(x + g0 + i);
        ss = _mm512_fmadd_ps(v, v, ss);
      }
      const __m512 r = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(ss) / group + eps));
      const __m512 one = _mm512_set1_ps(1.f);
      for (int i = 0; i < group; i += 16)
        _mm512_storeu_ps(out + g0 + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + g0 + i), r),
                                                     _mm512_add_ps(one, _mm512_loadu_ps(w + g0 + i))));
    }
    return;
  }
  for (int g0 = 0; g0 < n; g0 += group) {
    float ss = 0.f;
    for (int i = 0; i < group; ++i) ss += x[g0 + i] * x[g0 + i];
    const float r = 1.f / std::sqrt(ss / group + eps);
    for (int i = 0; i < group; ++i) out[g0 + i] = x[g0 + i] * r * (1.f + w[g0 + i]);
  }
}

int eos_of(const json::Value& c) {
  const auto& e = c["eos_token_id"];
  return int(e.kind == json::Value::Arr ? e[0].as_int() : e.as_int());
}
}  // namespace

// ------------------------------------------------------------------ parts

struct Qwen4Model::HyperConn {
  std::vector<float> norm;  // [S*H]
  const uint8_t* down = nullptr;  // q4nx [lowrank][S*H]
  const uint8_t* up = nullptr;    // q4nx [S*H][lowrank]
  const uint16_t* inject = nullptr;  // bf16 [S][S*H], null for the final mixer
  int lowrank = 0;
};

struct Qwen4Model::Ple {
  int layer = 0;
  std::vector<float> nk, nq, nc, conv;  // norms [S*H], conv [S*H][K]
  const uint8_t* key = nullptr;  // q4nx [S*H][E]
  const uint8_t* val = nullptr;  // q4nx [H][E]
  int ngram = 3, heads_per = 8, heads = 16, dim = 128, edim = 2048;
  std::vector<int64_t> mult, sizes, offsets;
  const uint8_t* table = nullptr;  // ngram.bin
  int rec = 0, per = 0;
  bool int8 = true;
  bool nl4 = false;  // 4-bit codes on codebook cb, bf16 scale per row
  float cb[16] = {};
  int K = 4, dil = 3;
  std::vector<int> hist;
  int last_eos = -1;
  std::vector<float> state;  // [(K-1)*dil][S*H], oldest first
  std::vector<float> e, key_v, val_v, qry, gv, gvn;
  // speculative verify (begin_verify / commit): state before, and the gvn row of each new token
  bool record = false;
  std::vector<float> saved_state, spec_gvn;
  size_t saved_hist = 0;
  int saved_last_eos = -1;
};

struct Qwen4Model::Layer {
  bool linear = true;
  HyperConn attn_hc, mlp_hc;
  std::vector<float> f_conv, f_alog, f_dt, f_norm;  // GDN small tensors
  std::vector<float> f_qn, f_kn, f_iqn, f_ikn;       // QSA norms
  std::unique_ptr<GdnLayer> gdn;
  std::unique_ptr<GdnState> gst;
  std::unique_ptr<QsaLayer> qsa;
  std::unique_ptr<QsaCache> qc;
  std::unique_ptr<MoeLayer> moe;
  std::unique_ptr<Ple> ple;
  std::vector<GdnState> ghist;  // GDN state after each verified token (speculative rollback)
  QsaMark mark;
};

struct Qwen4Model::Mtp {
  std::vector<float> nh, ne;            // pre_fc_norm_hidden [S*H], pre_fc_norm_embedding [H]
  const uint8_t* fc_e = nullptr;        // q4nx [H][H]
  const uint8_t* fc_h = nullptr;        // q4nx [H][H], applied to each hc stream
  HyperConn attn_hc, mlp_hc, mixer;
  std::vector<float> f_qn, f_kn, f_iqn, f_ikn;
  std::unique_ptr<QsaLayer> qsa;
  std::unique_ptr<QsaCache> qc;
  std::unique_ptr<FlatExperts> experts;
  std::unique_ptr<MoeLayer> moe;
  std::vector<float> X, A, B, INJ, E, F;
  std::vector<float> last;  // the layer's output streams of the last row (chained drafts)
  QsaMark marks[2];  // mtp_mark() slots
};

// ------------------------------------------------------------------ load

Qwen4Model::Qwen4Model(const std::string& dir, const Qwen4Options& opt) : opt_(opt) {
  if (opt_.threads <= 0) opt_.threads = omp_get_max_threads();
  m_ = std::make_unique<Myllm>(dir);
  const auto& c = m_->config();
  H_ = int(c["hidden_size"].as_int());
  S_ = c.get_int("hc_count", 4);
  vocab_ = int(c["vocab_size"].as_int());
  eps_ = float(c.get_num("rms_norm_eps", 1e-6));
  eos_ = eos_of(c);
  const int L = int(c["num_hidden_layers"].as_int());
  const int lowrank = c.get_int("hc_lowrank", 256);
  const int SH = S_ * H_;

  GdnDims gd;
  gd.hidden = H_;
  gd.hk = c.get_int("linear_num_key_heads", 16);
  gd.hv = c.get_int("linear_num_value_heads", 32);
  gd.dk = c.get_int("linear_key_head_dim", 128);
  gd.dv = c.get_int("linear_value_head_dim", 128);
  gd.conv_k = c.get_int("linear_conv_kernel_dim", 4);
  gd.eps = eps_;
  gd.gate_sigmoid = !c.has("output_gate_type") || c["output_gate_type"].kind != json::Value::Str ||
                    c["output_gate_type"].as_str() == "sigmoid";

  QsaDims qd;
  qd.hidden = H_;
  qd.hq = int(c["num_attention_heads"].as_int());
  qd.hkv = int(c["num_key_value_heads"].as_int());
  qd.d = c.get_int("head_dim", H_ / qd.hq);
  double prf = c.get_num("partial_rotary_factor", 1.0);
  qd.theta = c.get_num("rope_theta", 10000.0);
  if (c.has("rope_parameters") && c["rope_parameters"].kind == json::Value::Obj) {
    prf = c["rope_parameters"].get_num("partial_rotary_factor", prf);
    qd.theta = c["rope_parameters"].get_num("rope_theta", qd.theta);
  }
  qd.rot = int(qd.d * prf);
  qd.ihq = c.get_int("indexer_n_heads", 4);
  qd.idim = c.get_int("indexer_head_dim", 128);
  qd.budget = c.get_int("indexer_budget", 2048);
  qd.ratio = c.get_int("indexer_compress_ratio", 4);
  qd.eps = eps_;
  if (c.get_int("indexer_kv_heads", 1) != 1) throw std::runtime_error("indexer_kv_heads != 1 not supported");

  MoeDims md;
  md.hidden = H_;
  md.experts = int(c["num_experts"].as_int());
  md.topk = int(c["num_experts_per_tok"].as_int());
  md.inter = int(c["moe_intermediate_size"].as_int());
  md.shared_inter = int(c["shared_expert_intermediate_size"].as_int());
  md.norm_topk = !c.has("norm_topk_prob") || c["norm_topk_prob"].as_bool();
  const auto& xh = m_->header()["experts"];
  md.group = xh.get_int("group", 32);
  if (size_t(xh["expert_bytes"].as_int()) != md.expert_bytes()) throw std::runtime_error("expert_bytes mismatch");
  experts_ = std::make_unique<FlatExperts>(m_->file("experts"), md.experts, md.expert_bytes());
  expert_group_ = md.group, expert_bytes_ = md.expert_bytes();

  auto load_hc = [&](const std::string& p, bool combine) {
    HyperConn h;
    h.lowrank = lowrank;
    h.norm = m_->f32(p + ".hc_norm.weight", SH);
    h.down = m_->q4nx(p + ".input_mix_weight_down.weight", lowrank, SH);
    h.up = m_->q4nx(p + ".input_mix_weight_up.weight", SH, lowrank);
    if (combine) h.inject = m_->bf16(p + ".block_inject_weight.weight", int64_t(S_) * SH);
    return h;
  };

  std::vector<int> ple_ids;
  if (c.has("ple_layer_ids"))
    for (const auto& v : c["ple_layer_ids"].a) ple_ids.push_back(int(v.as_int()));
  const bool exact = opt_.exact;
  for (int l = 0; l < L; ++l) {
    auto ly = std::make_unique<Layer>();
    const std::string p = "layers." + std::to_string(l);
    ly->linear = c["layer_types"][l].as_str() == "linear_attention";
    ly->attn_hc = load_hc(p + ".attn_hyper_connection", true);
    ly->mlp_hc = load_hc(p + ".mlp_hyper_connection", true);
    if (ly->linear) {
      const std::string a = p + ".linear_attn";
      ly->f_conv = m_->f32(a + ".conv1d.weight", int64_t(gd.conv_dim()) * gd.conv_k);
      ly->f_alog = m_->f32(a + ".A_log", gd.hv);
      ly->f_dt = m_->f32(a + ".dt_bias", gd.hv);
      ly->f_norm = m_->f32(a + ".norm.weight", gd.dv);
      GdnWeights w;
      w.qkv = m_->q4nx(a + ".in_proj_qkv.weight", gd.conv_dim(), H_);
      w.z = m_->q4nx(a + ".in_proj_z.weight", gd.value_dim(), H_);
      w.out = m_->q4nx(a + ".out_proj.weight", H_, gd.value_dim());
      w.a = m_->bf16(a + ".in_proj_a.weight", int64_t(gd.hv) * H_);
      w.b = m_->bf16(a + ".in_proj_b.weight", int64_t(gd.hv) * H_);
      w.conv = ly->f_conv.data(), w.a_log = ly->f_alog.data(), w.dt_bias = ly->f_dt.data(), w.norm = ly->f_norm.data();
      ly->gdn = std::make_unique<GdnLayer>(gd, w, opt_.threads);
      ly->gdn->exact_gemv = exact;
      ly->gst = std::make_unique<GdnState>(gd);
    } else {
      const std::string a = p + ".self_attn";
      ly->f_qn = m_->f32(a + ".q_norm.weight", qd.d);
      ly->f_kn = m_->f32(a + ".k_norm.weight", qd.d);
      ly->f_iqn = m_->f32(a + ".indexer.q_layernorm.weight", qd.idim);
      ly->f_ikn = m_->f32(a + ".indexer.k_layernorm.weight", qd.idim);
      QsaWeights w;
      w.q = m_->q4nx(a + ".q_proj.weight", int64_t(qd.hq) * 2 * qd.d, H_);
      w.k = m_->q4nx(a + ".k_proj.weight", int64_t(qd.hkv) * qd.d, H_);
      w.v = m_->q4nx(a + ".v_proj.weight", int64_t(qd.hkv) * qd.d, H_);
      w.o = m_->q4nx(a + ".o_proj.weight", H_, int64_t(qd.hq) * qd.d);
      w.idx = m_->q4nx(a + ".indexer.index_qk_proj.weight", int64_t(qd.ihq + 1) * qd.idim, H_);
      w.q_norm = ly->f_qn.data(), w.k_norm = ly->f_kn.data(), w.iq_norm = ly->f_iqn.data(), w.ik_norm = ly->f_ikn.data();
      ly->qsa = std::make_unique<QsaLayer>(qd, w, opt_.threads);
      ly->qsa->exact_gemv = exact;
      ly->qc = std::make_unique<QsaCache>(qd, opt_.max_ctx, exact ? false : opt_.kv_bf16, !exact && opt_.kv_q8);
    }
    {
      const std::string a = p + ".mlp";
      MoeWeights w;
      w.router = m_->bf16(a + ".gate.weight", int64_t(md.experts) * H_);
      w.sh_gate = m_->q4nx(a + ".shared_expert.gate_proj.weight", md.shared_inter, H_);
      w.sh_up = m_->q4nx(a + ".shared_expert.up_proj.weight", md.shared_inter, H_);
      w.sh_down = m_->q4nx(a + ".shared_expert.down_proj.weight", H_, md.shared_inter);
      w.sh_gate_w = m_->bf16(a + ".shared_expert_gate.weight", H_);
      ly->moe = std::make_unique<MoeLayer>(md, w, experts_.get(), l, opt_.threads);
      ly->moe->exact_gemv = exact;
    }
    if (std::find(ple_ids.begin(), ple_ids.end(), l + 1) != ple_ids.end()) {
      if (ple_ids.size() != 1) throw std::runtime_error("only one PLE layer supported (n-gram meta in header)");
      auto pl = std::make_unique<Ple>();
      const std::string a = p + ".ple";
      const auto& g = m_->header()["ngram"];
      pl->layer = l;
      pl->ngram = c.get_int("ngram_size", 3);
      pl->heads_per = c.get_int("heads_per_ngram", 8);
      pl->heads = (pl->ngram - 1) * pl->heads_per;
      pl->dim = int(g["dim"].as_int());
      pl->edim = pl->heads * pl->dim;
      pl->K = c.get_int("ple_conv_kernel_size", 4);
      pl->dil = pl->ngram;
      pl->nk = m_->f32(a + ".norm_key.weight", SH);
      pl->nq = m_->f32(a + ".norm_query.weight", SH);
      pl->nc = m_->f32(a + ".norm_conv.weight", SH);
      pl->conv = m_->f32(a + ".conv1d.weight", int64_t(SH) * pl->K);
      pl->key = m_->q4nx(a + ".key_proj.weight", SH, pl->edim);
      pl->val = m_->q4nx(a + ".value_proj.weight", H_, pl->edim);
      for (const auto& v : g["layer_multipliers"].a) pl->mult.push_back(v.as_int());
      for (const auto& v : g["ngram_heads_vocab_sizes"].a) pl->sizes.push_back(v.as_int());
      for (const auto& v : g["ngram_heads_offsets"].a) pl->offsets.push_back(v.as_int());
      if (int(pl->sizes.size()) != pl->heads || int(pl->mult.size()) < pl->ngram) throw std::runtime_error("n-gram meta mismatch");
      pl->table = m_->file("ngram");
      pl->rec = int(g["record_bytes"].as_int());
      pl->per = int(g["records_per_page"].as_int());
      pl->int8 = g["format"].as_str() == "int8";
      pl->nl4 = g["format"].as_str() == "nl4";
      if (pl->nl4) {
        if (g["codebook"].a.size() != 16 || pl->rec != pl->dim / 2 + 2) throw std::runtime_error("nl4 n-gram meta mismatch");
        for (int c = 0; c < 16; ++c) pl->cb[c] = float(g["codebook"].a[c].as_num());
      }
      pl->state.assign(size_t(pl->K - 1) * pl->dil * SH, 0.f);
      pl->e.resize(pl->edim), pl->key_v.resize(SH), pl->val_v.resize(H_), pl->qry.resize(SH);
      pl->gv.resize(SH), pl->gvn.resize(SH);
      ly->ple = std::move(pl);
    }
    layers_.push_back(std::move(ly));
  }
  mixer_ = std::make_unique<HyperConn>(load_hc("hyper_connection_mixer", false));
  const auto& eh = m_->header()["embed"];
  embed_ = m_->file("embed") + eh["offset"].as_int();
  embed_row_ = size_t(eh["row_bytes"].as_int());
  lm_head_ = m_->q4nx("lm_head.weight", vocab_, H_);

  if (opt_.mtp) {
    if (!m_->header()["files"].has("mtp") || !m_->header().has("mtp_experts"))
      throw std::runtime_error("no MTP in this export (export_weights.py --sections '' --mtp)");
    auto mt = std::make_unique<Mtp>();
    mt->nh = m_->f32("mtp.pre_fc_norm_hidden.weight", SH);
    mt->ne = m_->f32("mtp.pre_fc_norm_embedding.weight", H_);
    mt->fc_e = m_->q4nx("mtp.fc_embedding.weight", H_, H_);
    mt->fc_h = m_->q4nx("mtp.fc_hidden.weight", H_, H_);
    mt->attn_hc = load_hc("mtp.layers.0.attn_hyper_connection", true);
    mt->mlp_hc = load_hc("mtp.layers.0.mlp_hyper_connection", true);
    mt->mixer = load_hc("mtp.hyper_connection_mixer", false);
    QsaDims mq = qd;
    if (c.has("mtp") && c["mtp"].kind == json::Value::Obj) mq.theta = c["mtp"].get_num("rope_theta", mq.theta);
    const std::string a = "mtp.layers.0.self_attn";
    mt->f_qn = m_->f32(a + ".q_norm.weight", mq.d);
    mt->f_kn = m_->f32(a + ".k_norm.weight", mq.d);
    mt->f_iqn = m_->f32(a + ".indexer.q_layernorm.weight", mq.idim);
    mt->f_ikn = m_->f32(a + ".indexer.k_layernorm.weight", mq.idim);
    QsaWeights w;
    w.q = m_->q4nx(a + ".q_proj.weight", int64_t(mq.hq) * 2 * mq.d, H_);
    w.k = m_->q4nx(a + ".k_proj.weight", int64_t(mq.hkv) * mq.d, H_);
    w.v = m_->q4nx(a + ".v_proj.weight", int64_t(mq.hkv) * mq.d, H_);
    w.o = m_->q4nx(a + ".o_proj.weight", H_, int64_t(mq.hq) * mq.d);
    w.idx = m_->q4nx(a + ".indexer.index_qk_proj.weight", int64_t(mq.ihq + 1) * mq.idim, H_);
    w.q_norm = mt->f_qn.data(), w.k_norm = mt->f_kn.data(), w.iq_norm = mt->f_iqn.data(), w.ik_norm = mt->f_ikn.data();
    mt->qsa = std::make_unique<QsaLayer>(mq, w, opt_.threads);
    mt->qsa->exact_gemv = exact;
    mt->qc = std::make_unique<QsaCache>(mq, opt_.max_ctx, exact ? false : opt_.kv_bf16, !exact && opt_.kv_q8);
    MoeDims mdm = md;
    mdm.group = m_->header()["mtp_experts"].get_int("group", 32);
    if (size_t(m_->header()["mtp_experts"]["expert_bytes"].as_int()) != mdm.expert_bytes())
      throw std::runtime_error("mtp expert_bytes mismatch");
    mt->experts = std::make_unique<FlatExperts>(m_->file("mtp_experts"), mdm.experts, mdm.expert_bytes());
    const std::string b = "mtp.layers.0.mlp";
    MoeWeights mw;
    mw.router = m_->bf16(b + ".gate.weight", int64_t(md.experts) * H_);
    mw.sh_gate = m_->q4nx(b + ".shared_expert.gate_proj.weight", md.shared_inter, H_);
    mw.sh_up = m_->q4nx(b + ".shared_expert.up_proj.weight", md.shared_inter, H_);
    mw.sh_down = m_->q4nx(b + ".shared_expert.down_proj.weight", H_, md.shared_inter);
    mw.sh_gate_w = m_->bf16(b + ".shared_expert_gate.weight", H_);
    mt->moe = std::make_unique<MoeLayer>(mdm, mw, mt->experts.get(), 0, opt_.threads);
    mt->moe->exact_gemv = exact;
    mtp_ = std::move(mt);
  }

  x_.resize(SH), hn_.resize(SH), a_.resize(H_), b_.resize(H_), lr_.resize(lowrank), inj_.resize(S_), big_.resize(SH);
  q_hidden_ = std::make_unique<Q8Buf>(H_);
  q_hc_ = std::make_unique<Q8Buf>(SH);
  q_lr_ = std::make_unique<Q8Buf>(lowrank);
  q_ple_ = std::make_unique<Q8Buf>(SH);
  mpos_.assign(size_t(opt_.max_ctx) * 3, 0);
  int mh = 11, mw = 10;
  if (c.has("rope_parameters") && c["rope_parameters"].kind == json::Value::Obj && c["rope_parameters"].has("mrope_section")) {
    const auto& s = c["rope_parameters"]["mrope_section"];
    mh = int(s[1].as_int()), mw = int(s[2].as_int());
  }
  auto use_mpos = [&](QsaLayer* q) {
    q->mpos = mpos_.data(), q->mrope_h = mh, q->mrope_w = mw;
  };
  for (auto& l : layers_)
    if (l->qsa) use_mpos(l->qsa.get());
  if (mtp_) use_mpos(mtp_->qsa.get());
  reset();
}

Qwen4Model::~Qwen4Model() = default;

const MoeLayer& Qwen4Model::moe(int layer) const { return *layers_.at(layer)->moe; }

size_t Qwen4Model::dense_bytes() const {
  size_t b = 0;
  const int g = dense_group();
  auto add = [&](int n, int k) { b += q4nx_bytes(n, k, g) + 4096; };
  for (const auto& l : layers_) {
    if (l->gdn) {
      const auto& g = l->gdn->dims();
      add(g.conv_dim(), g.hidden), add(g.value_dim(), g.hidden), add(g.hidden, g.value_dim());
    }
    if (l->qsa) {
      const auto& q = l->qsa->dims();
      add(q.hq * 2 * q.d, q.hidden), add(q.hidden, q.hq * q.d);
    }
    for (const HyperConn* h : {&l->attn_hc, &l->mlp_hc}) add(h->lowrank, S_ * H_), add(S_ * H_, h->lowrank);
  }
  add(mixer_->lowrank, S_ * H_), add(S_ * H_, mixer_->lowrank);
  return b;
}

void Qwen4Model::set_dense_offload(DenseOffload* d) {
  dense_ = d;
  auto place_hc = [&](HyperConn& h) {
    h.down = d->place(h.down, h.lowrank, S_ * H_);
    h.up = d->place(h.up, S_ * H_, h.lowrank);
  };
  for (auto& l : layers_) place_hc(l->attn_hc), place_hc(l->mlp_hc);
  place_hc(*mixer_);
  for (auto& l : layers_) {
    if (l->gdn) {
      auto& w = l->gdn->weights();
      const auto& g = l->gdn->dims();
      w.qkv = d->place(w.qkv, g.conv_dim(), g.hidden);
      w.z = d->place(w.z, g.value_dim(), g.hidden);
      w.out = d->place(w.out, g.hidden, g.value_dim());
      l->gdn->dense = d;
    }
    if (l->qsa) {
      auto& w = l->qsa->weights();
      const auto& q = l->qsa->dims();
      w.q = d->place(w.q, q.hq * 2 * q.d, q.hidden);
      w.o = d->place(w.o, q.hidden, q.hq * q.d);
      l->qsa->dense = d;
    }
  }
}

const char* Qwen4Model::enable_gdn_gpu() {
  const GdnLayer* g = nullptr;
  for (auto& l : layers_)
    if (l->gdn) g = l->gdn.get();
  if (!g) return nullptr;
  const auto& d = g->dims();
  gdn_gpu_ = std::make_unique<IgpuGdn>(d.hk, d.hv, d.dk, d.dv, std::max(16, opt_.chunk));
  for (auto& l : layers_)
    if (l->gdn) l->gdn->gpu = gdn_gpu_.get();
  return gdn_gpu_->adapter();
}

const char* Qwen4Model::enable_qsa_gpu() {
  const QsaLayer* q = nullptr;
  for (auto& l : layers_)
    if (l->qsa && l->qc && l->qc->kv_bf16()) q = l->qsa.get();
  if (!q) return nullptr;
  const auto& d = q->dims();
  qsa_gpu_ = std::make_unique<IgpuQsa>(d.hq, d.hkv, d.d, std::max(16, opt_.chunk), d.budget + d.ratio, opt_.kv_q8);
  for (auto& l : layers_)
    if (l->qsa && l->qc && l->qc->kv_bf16()) l->qc->move_kv(*qsa_gpu_), l->qsa->gpu = qsa_gpu_.get();
  return qsa_gpu_->adapter();
}
double Qwen4Model::qsa_gpu_ms() const { return qsa_gpu_ ? qsa_gpu_->total_gpu_us / 1e3 : 0; }
double Qwen4Model::gdn_gpu_ms() const {
  double us = 0;
  for (auto& l : layers_)
    if (l->gdn) us += l->gdn->gpu_us;
  return us / 1e3;
}

void Qwen4Model::set_offload(ExpertOffload* o) {
  for (auto& ly : layers_) ly->moe->offload = o;
}

void Qwen4Model::set_expert_source(ExpertSource* src) {
  for (auto& ly : layers_) ly->moe->set_source(src ? src : experts_.get());
}


void Qwen4Model::set_prefetch(bool on, int k) {
  for (size_t l = 0; l < layers_.size(); ++l) {
    layers_[l]->moe->next = l + 1 < layers_.size() ? layers_[l + 1]->moe.get() : nullptr;
    layers_[l]->moe->prefetch_next = on;
    layers_[l]->moe->prefetch_k = k;
  }
}

std::pair<long long, long long> Qwen4Model::prediction_stats() const {
  long long a = 0, b = 0;
  for (auto& ly : layers_) a += ly->moe->predicted, b += ly->moe->predicted_right;
  return {a, b};
}

void Qwen4Model::queue_image(std::vector<float> emb, int gh, int gw) {
  if (emb.size() != size_t(gh) * gw * H_) throw std::runtime_error("queue_image: size");
  imgs_.push_back({std::move(emb), gh, gw});
}

void Qwen4Model::assign_positions(const int* ids, int T) {
  used_imgs_.clear();
  erow_.assign(size_t(T), nullptr);
  for (int t = 0; t < T; ++t) {
    const int slot = pos_ + t;
    if (slot >= opt_.max_ctx) break;  // the caches throw
    int32_t* m = mpos_.data() + size_t(slot) * 3;
    if ((ids[t] == image_id_ || ids[t] == video_id_) && (img_k_ > 0 || !imgs_.empty())) {
      ImgQ& q = imgs_.front();
      if (img_k_ == 0) img_start_ = slot + rdelta_;
      m[0] = img_start_, m[1] = img_start_ + img_k_ / q.gw, m[2] = img_start_ + img_k_ % q.gw;
      erow_[t] = q.e.data() + size_t(img_k_) * H_;
      if (++img_k_ == q.gh * q.gw) {
        rdelta_ = img_start_ + std::max(q.gh, q.gw) - (slot + 1);
        img_k_ = 0;
        used_imgs_.push_back(std::move(q));  // the rows stay where they are until the next forward()
        imgs_.pop_front();
      }
    } else {
      m[0] = m[1] = m[2] = slot + rdelta_;
    }
  }
}

void Qwen4Model::reset() {
  pos_ = 0;
  rdelta_ = 0, img_k_ = 0;
  imgs_.clear(), used_imgs_.clear(), erow_.clear();
  verifying_ = false;
  hid_.clear();
  if (mtp_) mtp_->qc->reset();
  for (auto& l : layers_) {
    if (l->gst) l->gst->reset();
    if (l->qc) l->qc->reset();
    if (l->ple) {
      auto& p = *l->ple;
      p.hist.assign(p.ngram - 1, eos_);  // the model pads the n-gram context with EOS
      p.last_eos = p.ngram - 2;
      std::fill(p.state.begin(), p.state.end(), 0.f);
    }
  }
}

// ------------------------------------------------------------------ compute

void Qwen4Model::gemv(const uint8_t* w, int n, int k, const float* x, Q8Buf& q, float* y) {
  if (opt_.exact) {
    q4nx_gemv_ref(w, n, k, x, y);
    return;
  }
  Q8Vec& v = q.vec();
  v.k = k;
  quantize_q8(x, v);
  q4nx_gemv(w, n, k, v, y, opt_.threads);
}

void Qwen4Model::lm_head_row(const float* x, float* logits) {
  if (!lm_gpu_ || opt_.exact) {
    gemv(lm_head_, vocab_, H_, x, *q_hidden_, logits);
    return;
  }
  // rows [0, g) on the iGPU, [g, n) on the CPU at the same time; the iGPU's clock drops while it
  // idles between tokens (3.9 ms busy vs 7.3 ms after 70 ms idle), so the split adapts per call
  const int nb = vocab_ / kQ4M;
  const int gb = std::clamp(int(lm_frac_ * nb + 0.5), 1, nb - 1);
  lm_gpu_->start(x, gb * kQ4M);
  const auto t1 = clk::now();
  Q8Vec& v = q_hidden_->vec();
  v.k = H_;
  quantize_q8(x, v);
  const size_t row_bytes = size_t(H_ / kQ4K) * kQ4BlockBytes;
  q4nx_gemv(lm_gpu_->weights() + size_t(gb) * row_bytes, (nb - gb) * kQ4M, H_, v, logits + size_t(gb) * kQ4M, opt_.threads);
  const double cpu = us_since(t1);
  const auto t2 = clk::now();
  lm_gpu_->finish(logits);
  const double wait = us_since(t2), gpu = lm_gpu_->last_gpu_us + 50.0;  // + submit
  const double rg = gb / gpu, rc = (nb - gb) / std::max(cpu, 1.0);
  lm_frac_ = std::clamp(0.7 * lm_frac_ + 0.3 * rg / (rg + rc), 0.05, 0.95);
}

void Qwen4Model::lm_head_rows(const float* X, int T, float* logits) {
  if (T == 1) return lm_head_row(X, logits);
  if (!lm_gpu_ || opt_.exact || T > IgpuGemv::kMaxVectors) {
    gemm(lm_head_, vocab_, H_, X, T, logits);
    return;
  }
  const int nb = vocab_ / kQ4M;
  double& frac = lm_frac_rows_[T];
  const int gb = std::clamp(int(frac * nb + 0.5), 1, nb - 1);
  lm_gpu_->start(X, T, gb * kQ4M);
  const auto t1 = clk::now();
  auto& q = qmat_[H_];
  if (!q || q->max_rows() < T) q = std::make_unique<Q8Mat>(std::max(T, opt_.chunk), H_);
  q->quantize(X, T, H_, opt_.threads);
  const size_t row_bytes = size_t(H_ / kQ4K) * kQ4BlockBytes;
  q4nx_gemm(lm_gpu_->weights() + size_t(gb) * row_bytes, (nb - gb) * kQ4M, H_, *q, 0, T, logits + size_t(gb) * kQ4M, vocab_,
            opt_.threads, 32);
  const double cpu = us_since(t1);
  lm_gpu_->finish(logits, vocab_);
  const double gpu = lm_gpu_->last_gpu_us + 50.0;
  const double rg = gb / gpu, rc = (nb - gb) / std::max(cpu, 1.0);
  frac = std::clamp(0.7 * frac + 0.3 * rg / (rg + rc), 0.05, 0.95);
}

void Qwen4Model::hc_mix(const HyperConn& hc, const float* x, float* out, float* inj) {
  const int SH = S_ * H_;
  rms_norm_groups(x, hc.norm.data(), hn_.data(), SH, H_, eps_);
  if (!opt_.exact) {
    // Fused decode path, one parallel region:
    //   A: down GEMV (lowrank/32 output blocks over K = S*H) and the S inject dot products
    //   B: silu, quantize the low-rank vector (one thread)
    //   C: per 32 hidden features i: the S up-GEMV blocks covering s*H + i, then sigmoid * hn, mean
    Q8Vec& qh = q_hc_->vec();
    qh.k = SH;
    quantize_q8(hn_.data(), qh);
    Q8Vec& ql = q_lr_->vec();
    ql.k = hc.lowrank;
    const int nbd = hc.lowrank / kQ4M, nbh = H_ / kQ4M;
    const int na = nbd + (inj ? S_ : 0);
#pragma omp parallel num_threads(opt_.threads)
    {
#pragma omp for schedule(dynamic, 1)
      for (int it = 0; it < na; ++it) {
        if (it < nbd)
          q4nx_gemv_blocks(hc.down, SH, qh, lr_.data(), it, it + 1);
        else
          bf16_gemv(hc.inject + size_t(it - nbd) * SH, 1, SH, hn_.data(), inj + (it - nbd));
      }
#pragma omp single
      {
        {  // as hc_mix_chunk (silu512): decode and verify rows bit-identical
          const __m512 sc = _mm512_set1_ps(1.f / S_);
          for (int i = 0; i < hc.lowrank; i += 16) _mm512_storeu_ps(&lr_[i], silu512(_mm512_mul_ps(_mm512_loadu_ps(&lr_[i]), sc)));
        }
        quantize_q8(lr_.data(), ql);
        if (inj)
          for (int s = 0; s < S_; ++s) inj[s] = 2.f * sigmoid(inj[s] / S_);
      }
#pragma omp for schedule(static)
      for (int c = 0; c < nbh / 4; ++c) {  // 4 output blocks per item: per stream one run of blocks (prefetched)
        const int ib0 = 4 * c;
        for (int s = 0; s < S_; ++s) q4nx_gemv_blocks(hc.up, hc.lowrank, ql, big_.data(), s * nbh + ib0, s * nbh + ib0 + 4);
        const __m512 sc = _mm512_set1_ps(1.f / S_);
        for (int i = ib0 * kQ4M; i < (ib0 + 4) * kQ4M; i += 16) {  // kQ4M % 16 == 0
          __m512 acc = _mm512_setzero_ps();
          for (int s = 0; s < S_; ++s)
            acc = _mm512_fmadd_ps(sigmoid512(_mm512_loadu_ps(&big_[size_t(s) * H_ + i])), _mm512_loadu_ps(&hn_[size_t(s) * H_ + i]), acc);
          _mm512_storeu_ps(out + i, _mm512_mul_ps(acc, sc));
        }
      }
    }
    return;
  }
  gemv(hc.down, hc.lowrank, SH, hn_.data(), *q_hc_, lr_.data());
  for (int i = 0; i < hc.lowrank; ++i) lr_[i] = silu(lr_[i] / S_);
  gemv(hc.up, SH, hc.lowrank, lr_.data(), *q_lr_, big_.data());
  for (int i = 0; i < H_; ++i) {
    float acc = 0.f;
    for (int s = 0; s < S_; ++s) acc += sigmoid(big_[size_t(s) * H_ + i]) * hn_[size_t(s) * H_ + i];
    out[i] = acc / S_;
  }
  if (inj) {
    bf16_gemv(hc.inject, S_, SH, hn_.data(), inj);
    for (int s = 0; s < S_; ++s) inj[s] = 2.f * sigmoid(inj[s] / S_);
  }
}

void Qwen4Model::ngram_rows(const Ple& p, const int* h, int i, int le, int64_t* rows) const {
  int64_t shifted[8];
  for (int s = 0; s < p.ngram; ++s) {
    const int src = i - s;
    shifted[s] = (s == 0 || (src >= 0 && src >= le + 1)) ? h[src] : eos_;
  }
  for (int n = 2; n <= p.ngram; ++n) {
    uint64_t mixed = uint64_t(shifted[0]) * uint64_t(p.mult[0]);  // int64 wrap-around, as torch
    for (int s = 1; s < n; ++s) mixed ^= uint64_t(shifted[s]) * uint64_t(p.mult[s]);
    const int64_t m = int64_t(mixed);
    for (int h = 0; h < p.heads_per; ++h) {
      const int idx = (n - 2) * p.heads_per + h;
      int64_t r = m % p.sizes[idx];
      if (r < 0) r += p.sizes[idx];  // floor modulo (torch.remainder)
      rows[idx] = r + p.offsets[idx];
    }
  }
}

void Qwen4Model::ple_prefetch(const Ple& p, const int* ids, int n) const {
  // replay the n-gram history (ple_rows) on a copy of its tail
  const int base = std::max(0, int(p.hist.size()) - (p.ngram - 1));
  std::vector<int> h(p.hist.begin() + base, p.hist.end());
  int le = p.last_eos - base;
  std::vector<const void*> pages;
  pages.reserve(size_t(n) * p.heads);
  int64_t rows[64];
  for (int t = 0; t < n; ++t) {
    const int i = int(h.size());
    h.push_back(ids[t]);
    ngram_rows(p, h.data(), i, le, rows);
    if (ids[t] == eos_) le = i;
    for (int k = 0; k < p.heads; ++k) pages.push_back(p.table + size_t(rows[k] / p.per) * 4096);
  }
  prefetch_pages(std::move(pages));
}

void Qwen4Model::ple_rows(Ple& p, int id, float* e_out) {
  const int SH = S_ * H_;
  // n-gram ids (see RefModel.ngram_ids): shifted tokens restart after each EOS
  const int i = int(p.hist.size());
  const int le = p.last_eos;  // last EOS strictly before i
  p.hist.push_back(id);
  if (id == eos_) p.last_eos = i;
  int64_t rows[64];
  ngram_rows(p, p.hist.data(), i, le, rows);
  for (int h = 0; h < p.heads; ++h) {
    const uint8_t* rec = p.table + size_t(rows[h] / p.per) * 4096 + size_t(rows[h] % p.per) * p.rec;
    float* e = e_out + size_t(h) * p.dim;
    if (p.nl4) {
      uint16_t sb;
      std::memcpy(&sb, rec + p.dim / 2, 2);
      const float sc = bf16_to_f32(sb);
      for (int j = 0; j < p.dim / 2; ++j) {
        e[2 * j] = p.cb[rec[j] & 15] * sc;
        e[2 * j + 1] = p.cb[rec[j] >> 4] * sc;
      }
    } else if (p.int8) {
      uint16_t sb;
      std::memcpy(&sb, rec + p.dim, 2);
      const float sc = bf16_to_f32(sb);
      for (int j = 0; j < p.dim; ++j) e[j] = float(int8_t(rec[j])) * sc;
    } else {
      for (int j = 0; j < p.dim; ++j) {
        uint16_t b;
        std::memcpy(&b, rec + 2 * j, 2);
        e[j] = bf16_to_f32(b);
      }
    }
  }
}

void Qwen4Model::ple_forward(Ple& p, int id, float* x) {
  const int SH = S_ * H_;
  ple_rows(p, id, p.e.data());
  gemv(p.key, SH, p.edim, p.e.data(), *q_ple_, p.key_v.data());
  gemv(p.val, H_, p.edim, p.e.data(), *q_ple_, p.val_v.data());
  ple_post(p, p.key_v.data(), p.val_v.data(), x);
}

// After the projections: key [S*H] (not yet normalized, modified), value [H]; updates x and the conv state.
void Qwen4Model::ple_post(Ple& p, float* key, const float* val, float* x) {
  const int SH = S_ * H_;
  rms_norm_groups(key, p.nk.data(), key, SH, H_, eps_);
  rms_norm_groups(x, p.nq.data(), p.qry.data(), SH, H_, eps_);
  for (int s = 0; s < S_; ++s) {
    double g = 0;
    for (int j = 0; j < H_; ++j) g += double(key[size_t(s) * H_ + j]) * p.qry[size_t(s) * H_ + j];
    float gf = float(g) / std::sqrt(float(H_));
    gf = std::sqrt(std::max(std::fabs(gf), 1e-6f)) * float((gf > 0) - (gf < 0));
    const float sg = sigmoid(gf);
    for (int j = 0; j < H_; ++j) p.gv[size_t(s) * H_ + j] = sg * val[j];
  }
  rms_norm_groups(p.gv.data(), p.nc.data(), p.gvn.data(), SH, H_, eps_);
  const int span = (p.K - 1) * p.dil;
  for (int ch = 0; ch < SH; ++ch) {
    const float* w = p.conv.data() + size_t(ch) * p.K;
    float acc = w[p.K - 1] * p.gvn[ch];
    for (int j = 0; j < p.K - 1; ++j) acc += w[j] * p.state[size_t(span - (p.K - 1 - j) * p.dil) * SH + ch];
    x[ch] += p.gv[ch] + silu(acc);
  }
  std::copy(p.state.begin() + SH, p.state.end(), p.state.begin());  // drop the oldest row
  std::copy(p.gvn.begin(), p.gvn.end(), p.state.end() - SH);
  if (p.record) p.spec_gvn.insert(p.spec_gvn.end(), p.gvn.begin(), p.gvn.end());
}

void Qwen4Model::step(int id, float* logits) {
  const int SH = S_ * H_;
  auto tr = [&](const char* n, int l, const float* d, int k) {
    if (trace) trace(n, l, d, k);
  };
  auto t0 = clk::now();
  if (id < 0 || id >= vocab_) throw std::runtime_error("token id out of range");
  const float* er = size_t(erow_off_) < erow_.size() ? erow_[erow_off_] : nullptr;
  if (er) {
    std::copy(er, er + H_, a_.begin());
  } else {
    const uint16_t* row = reinterpret_cast<const uint16_t*>(embed_ + size_t(id) * embed_row_);
    for (int i = 0; i < H_; ++i) a_[i] = bf16_to_f32(row[i]);
  }
  tr("embed", -1, a_.data(), H_);
  for (int s = 0; s < S_; ++s) std::copy(a_.begin(), a_.end(), x_.begin() + size_t(s) * H_);
   // this token's 16 n-gram rows: one parallel read instead of 16 page faults in a row
    for (auto& l : layers_)
      if (l->ple) ple_prefetch(*l->ple, &id, 1);
  timing.embed += us_since(t0);

  for (int l = 0; l < layers(); ++l) {
    Layer& ly = *layers_[l];
    if (ly.ple) {
      t0 = clk::now();
      ple_forward(*ly.ple, id, x_.data());
      timing.ple += us_since(t0);
      tr("ple_out", l, x_.data(), SH);
    }
    t0 = clk::now();
    hc_mix(ly.attn_hc, x_.data(), a_.data(), inj_.data());
    timing.hc += us_since(t0);
    tr("attn_in", l, a_.data(), H_);
    t0 = clk::now();
    if (ly.linear) {
      ly.gdn->decode(a_.data(), *ly.gst, b_.data());
      timing.gdn += us_since(t0);
    } else {
      ly.qsa->decode(a_.data(), *ly.qc, b_.data());
      timing.qsa += us_since(t0);
    }
    tr("attn_out", l, b_.data(), H_);
    for (int s = 0; s < S_; ++s)
      for (int i = 0; i < H_; ++i) x_[size_t(s) * H_ + i] += b_[i] * inj_[s];
    t0 = clk::now();
    hc_mix(ly.mlp_hc, x_.data(), a_.data(), inj_.data());
    timing.hc += us_since(t0);
    tr("mlp_in", l, a_.data(), H_);
    t0 = clk::now();
    ly.moe->decode(a_.data(), b_.data());
    timing.moe += us_since(t0);
    tr("mlp_out", l, b_.data(), H_);
    for (int s = 0; s < S_; ++s)
      for (int i = 0; i < H_; ++i) x_[size_t(s) * H_ + i] += b_[i] * inj_[s];
    tr("layer_out", l, x_.data(), SH);
  }
  if (mtp_) hid_.insert(hid_.end(), x_.begin(), x_.end());  // only the MTP reads them (32 KB a token)
  t0 = clk::now();
  hc_mix(*mixer_, x_.data(), a_.data(), nullptr);
  timing.mixer += us_since(t0);
  tr("final", -1, a_.data(), H_);
  t0 = clk::now();
  if (logits) lm_head_row(a_.data(), logits);
  timing.lm_head += us_since(t0);
  timing.tokens++;
  pos_++;
}

void Qwen4Model::forward(const int* ids, int T, float* logits, bool last_only) {
  const int C = std::max(1, opt_.chunk);
  hid_.clear();
  if (verifying_ && (pos_ - verify_pos_) + T > 4) throw std::runtime_error("verify: at most 4 tokens");
  assign_positions(ids, T);
  for (int t0 = 0; t0 < T;) {
    erow_off_ = t0;
    const int n = std::min(C, T - t0);
    float* out = nullptr;
    if (logits) {
      if (!last_only) out = logits + size_t(t0) * vocab_;
      else if (t0 + n == T) out = logits;
    }
    if (n == 1) step(ids[t0], out);
    else chunk(ids + t0, n, out, last_only);
    t0 += n;
  }
}

// Y[T][n] = W[n][k] X[T][k] (rows of X contiguous).
void Qwen4Model::gemm(const uint8_t* w, int n, int k, const float* X, int T, float* Y) {
  if (opt_.exact) {
    q4nx_gemm_ref(w, n, k, X, k, T, Y, n);
    return;
  }
  auto& q = qmat_[k];  // one buffer per K (S*H, lowrank, hidden, PLE dim)
  if (!q || q->max_rows() < T) q = std::make_unique<Q8Mat>(std::max(T, opt_.chunk), k);
  q->quantize(X, T, k, opt_.threads);
  q4nx_gemm(w, n, k, *q, 0, T, Y, n, opt_.threads);
}

// Hyper-connection mix for T rows: X [T][S*H] -> out [T][H], inj [T][S] (if hc.inject).
void Qwen4Model::hc_mix_chunk(const HyperConn& hc, const float* X, int T, float* out, float* inj) {
  const int SH = S_ * H_, R = hc.lowrank;
  cHN_.resize(size_t(T) * SH), cLR_.resize(size_t(T) * R);
  // NPU down: its input encoded here, row by row, while hot
  const bool npu_down = dense_ && !opt_.exact && dense_->hc_down_begin(hc.down, R, SH, T);
#pragma omp parallel for num_threads(opt_.threads)
  for (int t = 0; t < T; ++t) {
    const float* x = X + size_t(t) * SH;
    float* hn = cHN_.data() + size_t(t) * SH;
    rms_norm_groups(x, hc.norm.data(), hn, SH, H_, eps_);
    if (npu_down) dense_->hc_down_row(t, hn);
    if (inj) {
      bf16_gemv(hc.inject, S_, SH, hn, inj + size_t(t) * S_);
      for (int s = 0; s < S_; ++s) inj[size_t(t) * S_ + s] = 2.f * sigmoid(inj[size_t(t) * S_ + s] / S_);
    }
  }
  if (!(npu_down && dense_->hc_down(hc.down, R, SH, nullptr, T, cLR_.data())))
    gemm(hc.down, R, SH, cHN_.data(), T, cLR_.data());
  {
    const __m512 sc = _mm512_set1_ps(1.f / S_);
    float* lr = cLR_.data();
    const int64_t nlr = int64_t(T) * R;  // R % 16 == 0
#pragma omp parallel for num_threads(opt_.threads)
    for (int64_t j = 0; j < nlr; j += 16) _mm512_storeu_ps(lr + j, silu512(_mm512_mul_ps(_mm512_loadu_ps(lr + j), sc)));
  }
  const uint32_t* big16 = dense_ && !opt_.exact && H_ == 2048 ? dense_->hc_up(hc.up, SH, R, cLR_.data(), T) : nullptr;
  if (!big16) {
    cBIG_.resize(size_t(T) * SH);
    gemm(hc.up, SH, R, cLR_.data(), T, cBIG_.data());
  }
#pragma omp parallel for num_threads(opt_.threads)
  for (int t = 0; t < T; ++t) {
    const float* hn = cHN_.data() + size_t(t) * SH;
    const __m512 sc = _mm512_set1_ps(1.f / S_);
    if (big16) {  // bf16 pairs (features i, i + 1024 of stream s)
      const uint32_t* b = big16 + size_t(t) * (SH / 2);
      const __m512i hi = _mm512_set1_epi32(int(0xFFFF0000u));
      for (int i = 0; i < H_ / 2; i += 16) {
        __m512 lo_acc = _mm512_setzero_ps(), hi_acc = _mm512_setzero_ps();
        for (int s = 0; s < S_; ++s) {
          const __m512i w = _mm512_loadu_si512(b + size_t(s) * (H_ / 2) + i);
          const float* h = hn + size_t(s) * H_ + i;
          lo_acc = _mm512_fmadd_ps(sigmoid512(_mm512_castsi512_ps(_mm512_slli_epi32(w, 16))), _mm512_loadu_ps(h), lo_acc);
          hi_acc = _mm512_fmadd_ps(sigmoid512(_mm512_castsi512_ps(_mm512_and_si512(w, hi))), _mm512_loadu_ps(h + H_ / 2), hi_acc);
        }
        _mm512_storeu_ps(out + size_t(t) * H_ + i, _mm512_mul_ps(lo_acc, sc));
        _mm512_storeu_ps(out + size_t(t) * H_ + H_ / 2 + i, _mm512_mul_ps(hi_acc, sc));
      }
      continue;
    }
    const float* big = cBIG_.data() + size_t(t) * SH;
    for (int i = 0; i < H_; i += 16) {  // H % 16 == 0
      __m512 acc = _mm512_setzero_ps();
      for (int s = 0; s < S_; ++s)
        acc = _mm512_fmadd_ps(sigmoid512(_mm512_loadu_ps(big + size_t(s) * H_ + i)), _mm512_loadu_ps(hn + size_t(s) * H_ + i), acc);
      _mm512_storeu_ps(out + size_t(t) * H_ + i, _mm512_mul_ps(acc, sc));
    }
  }
}

// X[t][s][:] += B[t][:] * INJ[t][s]
void Qwen4Model::inject_rows(float* X, const float* B, const float* INJ, int T) {
  const int SH = S_ * H_;
#pragma omp parallel for num_threads(opt_.threads)
  for (int t = 0; t < T; ++t)
    for (int s = 0; s < S_; ++s) {
      float* x = X + size_t(t) * SH + size_t(s) * H_;
      const float* b = B + size_t(t) * H_;
      const float g = INJ[size_t(t) * S_ + s];
      for (int i = 0; i < H_; ++i) x[i] += b[i] * g;
    }
}

// T > 1 tokens: projections as GEMMs over the chunk, recurrences token by token inside the layers.
void Qwen4Model::chunk(const int* ids, int T, float* logits, bool last_only) {
  const int SH = S_ * H_;
  auto t0 = clk::now();
  cX_.resize(size_t(T) * SH), cA_.resize(size_t(T) * H_), cB_.resize(size_t(T) * H_), cINJ_.resize(size_t(T) * S_);
  float *X = cX_.data(), *A = cA_.data(), *B = cB_.data(), *INJ = cINJ_.data();
  auto tr = [&](const char* n, int l, const float* d, int k) {  // per token, same layout as step()
    if (!trace) return;
    for (int t = 0; t < T; ++t) trace(n, l, d + size_t(t) * k, k);
  };
  for (int t = 0; t < T; ++t) {
    if (ids[t] < 0 || ids[t] >= vocab_) throw std::runtime_error("token id out of range");
    float* a = A + size_t(t) * H_;
    const float* er = size_t(erow_off_ + t) < erow_.size() ? erow_[erow_off_ + t] : nullptr;
    if (er) {
      std::copy(er, er + H_, a);
    } else {
      const uint16_t* row = reinterpret_cast<const uint16_t*>(embed_ + size_t(ids[t]) * embed_row_);
      for (int i = 0; i < H_; ++i) a[i] = bf16_to_f32(row[i]);
    }
    for (int s = 0; s < S_; ++s) std::copy(a, a + H_, X + size_t(t) * SH + size_t(s) * H_);
  }
  tr("embed", -1, A, H_);
  timing.embed += us_since(t0);
  // a long prompt uses nearly every expert: the first two layers' reads now (the MoE of layer
  // l reads l + 1 and l + 2 ahead)
  if (T >= 512)
    for (int l = 0; l < std::min(2, layers()); ++l) layers_[l]->moe->prefetch_all();
  // the n-gram table (20 GB, mapped) is read by page faults one 4 KB row at a time: start all of
  // the prompt's rows now, as parallel I/O, while the layers before PLE run
  std::thread ple_pf;
  for (auto& l : layers_)
    if (l->ple) ple_pf = std::thread([this, &p = *l->ple, ids, T] { ple_prefetch(p, ids, T); });

  for (int l = 0; l < layers(); ++l) {
    Layer& ly = *layers_[l];
    if (ly.ple) {
      t0 = clk::now();
      if (ple_pf.joinable()) ple_pf.join();
      Ple& p = *ly.ple;
      cE_.resize(size_t(T) * p.edim), cK_.resize(size_t(T) * SH), cV_.resize(size_t(T) * H_);
      for (int t = 0; t < T; ++t) ple_rows(p, ids[t], cE_.data() + size_t(t) * p.edim);
      gemm(p.key, SH, p.edim, cE_.data(), T, cK_.data());
      gemm(p.val, H_, p.edim, cE_.data(), T, cV_.data());
      for (int t = 0; t < T; ++t) ple_post(p, cK_.data() + size_t(t) * SH, cV_.data() + size_t(t) * H_, X + size_t(t) * SH);
      timing.ple += us_since(t0);
      tr("ple_out", l, X, SH);
    }
    t0 = clk::now();
    hc_mix_chunk(ly.attn_hc, X, T, A, INJ);
    timing.hc += us_since(t0);
    tr("attn_in", l, A, H_);
    t0 = clk::now();
    if (ly.linear) {
      ly.gdn->forward(A, T, *ly.gst, B);
      timing.gdn += us_since(t0);
    } else {
      ly.qsa->forward(A, T, *ly.qc, B);
      timing.qsa += us_since(t0);
    }
    tr("attn_out", l, B, H_);
    inject_rows(X, B, INJ, T);
    t0 = clk::now();
    hc_mix_chunk(ly.mlp_hc, X, T, A, INJ);
    timing.hc += us_since(t0);
    tr("mlp_in", l, A, H_);
    t0 = clk::now();
    ly.moe->forward(A, T, B);
    timing.moe += us_since(t0);
    tr("mlp_out", l, B, H_);
    inject_rows(X, B, INJ, T);
    tr("layer_out", l, X, SH);
  }
  if (mtp_) hid_.insert(hid_.end(), X, X + size_t(T) * SH);
  t0 = clk::now();
  hc_mix_chunk(*mixer_, X, T, A, nullptr);
  timing.mixer += us_since(t0);
  tr("final", -1, A, H_);
  t0 = clk::now();
  if (logits) {
    if (last_only) lm_head_row(A + size_t(T - 1) * H_, logits);
    else lm_head_rows(A, T, logits);
  }
  timing.lm_head += us_since(t0);
  timing.tokens += T;
  pos_ += T;
}

// ------------------------------------------------------------------ speculative decoding

struct Qwen4Model::Snapshot {
  int pos = 0, rdelta = 0;
  struct L {
    std::unique_ptr<GdnState> g;
    QsaMark q;
    std::vector<int> hist;
    std::vector<float> state;
    int last_eos = -1;
  };
  std::vector<L> layers;
  QsaMark mtp;
};

std::shared_ptr<Qwen4Model::Snapshot> Qwen4Model::snapshot() const {
  if (verifying_) throw std::runtime_error("snapshot during verify");
  auto s = std::make_shared<Snapshot>();
  s->pos = pos_;
  s->rdelta = rdelta_;
  if (img_k_) throw std::runtime_error("snapshot inside an image");
  s->layers.resize(layers_.size());
  for (size_t i = 0; i < layers_.size(); ++i) {
    const Layer& l = *layers_[i];
    auto& o = s->layers[i];
    if (l.gst) o.g = std::make_unique<GdnState>(*l.gst);
    if (l.qc) l.qc->mark(o.q);
    if (l.ple) o.hist = l.ple->hist, o.state = l.ple->state, o.last_eos = l.ple->last_eos;
  }
  if (mtp_) mtp_->qc->mark(s->mtp);
  return s;
}

void Qwen4Model::restore(const Snapshot& s) {
  if (verifying_) throw std::runtime_error("restore during verify");
  if (s.layers.size() != layers_.size()) throw std::runtime_error("restore: snapshot of another model");
  pos_ = s.pos;
  rdelta_ = s.rdelta, img_k_ = 0;
  hid_.clear();
  for (size_t i = 0; i < layers_.size(); ++i) {
    Layer& l = *layers_[i];
    const auto& o = s.layers[i];
    if (l.gst) l.gst->copy_from(*o.g);
    if (l.qc) l.qc->restore(o.q);
    if (l.ple) l.ple->hist = o.hist, l.ple->state = o.state, l.ple->last_eos = o.last_eos;
  }
  if (mtp_) mtp_->qc->restore(s.mtp);
}

void Qwen4Model::begin_verify() {
  verifying_ = true;
  verify_pos_ = pos_;
  for (auto& l : layers_) {
    if (l->gdn) l->gdn->history = &l->ghist;
    if (l->qc) l->qc->mark(l->mark);
    if (l->ple) {
      Ple& p = *l->ple;
      p.record = true;
      p.spec_gvn.clear();
      p.saved_state = p.state;
      p.saved_hist = p.hist.size();
      p.saved_last_eos = p.last_eos;
    }
  }
}

void Qwen4Model::commit(int m) {
  if (!verifying_) throw std::runtime_error("commit without begin_verify");
  const int K = pos_ - verify_pos_;
  if (m < 1 || m > K) throw std::runtime_error("commit: bad count");
  auto t0 = clk::now();
  const int SH = S_ * H_;
  for (auto& l : layers_) {
    if (l->gdn) {
      l->gdn->history = nullptr;
      // forward() of K > 1 tokens stored the state after tokens 0 .. K-2; K == 1 went through decode
      if (m < K) l->gst->copy_from(l->ghist[m - 1]);
    }
    if (l->qc && m < K) l->qc->rollback(l->mark, verify_pos_ + m);
    if (l->ple) {
      Ple& p = *l->ple;
      p.record = false;
      if (m < K) {
        p.hist.resize(p.saved_hist + m);
        p.last_eos = p.saved_last_eos;
        for (size_t j = p.saved_hist; j < p.hist.size(); ++j)
          if (p.hist[j] == eos_) p.last_eos = int(j);
        p.state = p.saved_state;
        for (int j = 0; j < m; ++j) {
          std::copy(p.state.begin() + SH, p.state.end(), p.state.begin());
          std::copy_n(p.spec_gvn.begin() + size_t(j) * SH, SH, p.state.end() - SH);
        }
      }
    }
  }
  pos_ = verify_pos_ + m;
  verifying_ = false;
  timing.rollback += us_since(t0);
}

std::string Qwen4Model::sublayer_timing() {
  GdnTiming g;
  QsaTiming q;
  MoeTiming m;
  for (auto& l : layers_) {
    if (l->gdn) {
      auto& t = l->gdn->timing;
      g.proj_in += t.proj_in, g.conv += t.conv, g.recur += t.recur, g.proj_out += t.proj_out, t = {};
    }
    if (l->qsa) {
      auto& t = l->qsa->timing;
      q.proj += t.proj, q.index += t.index, q.attn += t.attn, q.proj_out += t.proj_out, t = {};
    }
    if (l->moe) {
      auto& t = l->moe->timing;
      m.router += t.router, m.fetch += t.fetch, m.gate_up += t.gate_up, m.down += t.down, m.combine += t.combine,
          m.offload_wait += t.offload_wait, t = {};
    }
  }
  char b[512];
  std::snprintf(b, sizeof b,
                "gdn proj_in %.0f conv %.0f recur %.0f proj_out %.0f | qsa proj %.0f index %.0f attn %.0f proj_out %.0f | "
                "moe router %.0f fetch %.0f cpu_rows %.0f shared %.0f combine %.0f npu_wait %.0f ms",
                g.proj_in / 1e3, g.conv / 1e3, g.recur / 1e3, g.proj_out / 1e3, q.proj / 1e3, q.index / 1e3, q.attn / 1e3,
                q.proj_out / 1e3, m.router / 1e3, m.fetch / 1e3, m.gate_up / 1e3, m.down / 1e3, m.combine / 1e3,
                m.offload_wait / 1e3);
  return b;
}

int Qwen4Model::mtp_position() const { return mtp_ ? mtp_->qc->size() : 0; }
const float* Qwen4Model::mtp_hidden_last() const { return mtp_->last.data(); }
void Qwen4Model::mtp_mark(int slot) { mtp_->qc->mark(mtp_->marks[slot]); }
void Qwen4Model::mtp_restore(int slot) { mtp_->qc->restore(mtp_->marks[slot]); }

void Qwen4Model::mtp_forward(const float* hidden, const int* next, int T, float* logits, bool all_rows) {
  if (!mtp_) throw std::runtime_error("MTP not loaded (Qwen4Options::mtp)");
  auto t0 = clk::now();
  Mtp& m = *mtp_;
  const int SH = S_ * H_;
  m.X.resize(size_t(T) * SH), m.A.resize(size_t(T) * H_), m.B.resize(size_t(T) * H_), m.INJ.resize(size_t(T) * S_);
  m.E.resize(size_t(T) * H_), m.F.resize(size_t(T) * SH);
  float *X = m.X.data(), *A = m.A.data(), *B = m.B.data(), *INJ = m.INJ.data();
  for (int t = 0; t < T; ++t) {
    if (next[t] < 0 || next[t] >= vocab_) throw std::runtime_error("token id out of range");
    rms_norm_groups(hidden + size_t(t) * SH, m.nh.data(), m.F.data() + size_t(t) * SH, SH, H_, eps_);
    const uint16_t* row = reinterpret_cast<const uint16_t*>(embed_ + size_t(next[t]) * embed_row_);
    float* a = A + size_t(t) * H_;
    for (int i = 0; i < H_; ++i) a[i] = bf16_to_f32(row[i]);
    rms_norm_groups(a, m.ne.data(), m.E.data() + size_t(t) * H_, H_, H_, eps_);
  }
  gemm(m.fc_e, H_, H_, m.E.data(), T, B);           // [T][H]
  gemm(m.fc_h, H_, H_, m.F.data(), T * S_, X);      // each stream: [T*S][H] = [T][S*H]
  for (int t = 0; t < T; ++t)
    for (int s = 0; s < S_; ++s) {
      float* x = X + size_t(t) * SH + size_t(s) * H_;
      const float* b = B + size_t(t) * H_;
      for (int i = 0; i < H_; ++i) x[i] += b[i];
    }
  hc_mix_chunk(m.attn_hc, X, T, A, INJ);
  m.qsa->forward(A, T, *m.qc, B);
  inject_rows(X, B, INJ, T);
  hc_mix_chunk(m.mlp_hc, X, T, A, INJ);
  m.moe->forward(A, T, B);
  inject_rows(X, B, INJ, T);
  m.last.assign(X + size_t(T - 1) * SH, X + size_t(T) * SH);
  hc_mix_chunk(m.mixer, X, T, A, nullptr);
  timing.mtp += us_since(t0);
  if (logits) {
    t0 = clk::now();
    if (all_rows) gemm(lm_head_, vocab_, H_, A, T, logits);
    else lm_head_row(A + size_t(T - 1) * H_, logits);
    timing.mtp += us_since(t0);
  }
}

size_t Qwen4Model::kv_bytes() const {
  size_t b = 0;
  for (const auto& l : layers_)
    if (l->qc) b += l->qc->bytes();
  if (mtp_ && mtp_->qc) b += mtp_->qc->bytes();
  return b;
}

int Qwen4Model::dense_group() const {
  const auto& t = m_->header()["tensors"];
  const char* qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
  return t.has(qkv) ? t[qkv].get_int("group", 32) : 32;
}

// File: lines "name k rows offset" (offset in floats into the data file path + ".f32"), mean x^2.
void Qwen4Model::save_dense_imatrix(const std::string& path) const {
  const auto entries = q4nx_imatrix_entries();
  FILE* idx = std::fopen(path.c_str(), "w");
  FILE* dat = std::fopen((path + ".f32").c_str(), "wb");
  if (!idx || !dat) throw std::runtime_error("cannot write " + path);
  size_t off = 0;
  int n = 0;
  for (const auto& [name, e] : m_->header()["tensors"].o) {
    if (e["format"].as_str() != "q4nx") continue;
    const std::string pre = "model.language_model.";
    const TensorView t = m_->tensor(name.rfind(pre, 0) == 0 ? name.substr(pre.size()) : name);
    std::vector<double> s;
    long long rows = 0;
    int k = 0;
    for (const auto& d : entries)  // every gemm on this tensor (also on its row ranges)
      if (d.w >= t.data && d.w < t.data + t.nbytes && d.k == int(t.shape[1])) {
        if (s.empty()) k = d.k, s.assign(k, 0.0);
        for (int c = 0; c < k; ++c) s[c] += d.sumsq[c];
        rows += d.rows;
      }
    if (!rows) continue;
    std::vector<float> m(k);
    for (int c = 0; c < k; ++c) m[c] = float(s[c] / double(rows));
    std::fprintf(idx, "%s %d %lld %zu\n", name.c_str(), k, rows, off);
    std::fwrite(m.data(), 4, k, dat);
    off += k;
    ++n;
  }
  std::fclose(idx);
  std::fclose(dat);
  std::printf("dense imatrix: %d tensors -> %s\n", n, path.c_str());
}

}  // namespace xe
