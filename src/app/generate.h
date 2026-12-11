// generate.h - one reply of a Qwen4Model, shared by the chat (chat.cpp) and the API server
// (server.cpp): prefill in pieces, sampling (temperature / top-k / top-p / min-p, presence,
// frequency and repetition penalties) and, with MTP, exact speculative sampling (accept the draft
// with probability min(1, p/q), else draw from max(p - q, 0)).
//
// The state right after the prompt is kept (snapshot, its last hidden row and logits), so the next
// request can go back there when the history it sends differs from the tokens of the reply (as
// the template re-renders it), or ask for another reply to the same prompt without a prefill.
#pragma once

#include <functional>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "model/qwen4.h"

namespace xe {

struct Sampling {
  float temp = 1, top_p = 1, min_p = 0, presence = 0, frequency = 0, rep = 1;
  int top_k = 0;  // 0: off (the 4096 best)
};

// The sampling distribution of one logits row: candidates (token, probability), sorted, normalized.
// temp <= 0: the argmax alone. seen: tokens of this reply so far (penalties).
std::vector<std::pair<int, float>> sample_dist(const float* logits, int V, const Sampling& s, const std::vector<int>& seen);
int sample_draw(const std::vector<std::pair<int, float>>& d, std::mt19937_64& rng);
// softmax probability of the most likely token (how sure an MTP draft is)
float top_prob(const float* logits, int V);

struct GenStats {
  int prompt = 0;     // tokens prefilled
  int emitted = 0;    // tokens given to on_token
  int passes = 0, accepted = 0;  // MTP verify passes, drafts accepted
  int plain = 0;                 // MTP: steps without a draft (the first one too unsure)
  double ttft = 0, decode_s = 0;  // seconds: prompt to first token, then the rest
  bool stop_token = false;        // ended by a stop token (else: limit, context, cancel or on_token)
};

class Generator {
 public:
  // mtp_k: at most this many drafts per verify pass (chained MTP steps). Draft i only while the
  // product of the MTP's top probabilities of drafts 1..i is >= mtp_p (a draft is worth verifying
  // when it is likely kept); none: a plain step, the MTP kept up to date
  // mtp_temp: drafts only for a sampling temperature <= this (under sampling at high temperatures
  // too few drafts are kept to pay for the verify passes); above it plain steps, their
  // MTP rows (hidden, next token) kept and fed to the MTP in batches (its state stays complete)
  Generator(Qwen4Model& m, std::vector<int> stops, bool mtp, int mtp_k = 1, float mtp_p = 0.f, float mtp_temp = 1e9f)
      : m_(m), stops_(std::move(stops)), mtp_(mtp), mtp_k_(mtp_k), mtp_p_(mtp_p), mtp_temp_(mtp_temp) {}

  // The state after the last prompt: restore() goes back there (position snapshot_pos()).
  bool has_snapshot() const { return bool(snap_); }
  int snapshot_pos() const { return snap_pos_; }
  void restore() { m_.restore(*snap_), pend_t_.clear(), pend_h_.clear(), tail_h_.clear(); }
  void forget() { snap_.reset(), fed.clear(), stop = -1, pend_t_.clear(), pend_h_.clear(), tail_h_.clear(), drop_prefix(); }  // after the model's reset()

  // Prefix cache (API requests with cache_prefix): states inside the last such prompt, kept while
  // only prefix requests run (any other run() drops them: it writes over their K/V rows).
  // prefix_begin(ids, marks): goes back to the latest kept state whose tokens ids starts with
  // (at most ids.size() - 1 of them), or resets the model; returns its position q, then
  // run(ids[q..], q > 0, ...). That run keeps states at marks (e.g. message starts), every 2048
  // tokens, where ids leaves the last prefix prompt, and one token before its end.
  int prefix_begin(const std::vector<int>& ids, const std::vector<int>& marks);
  int prefix_shared() const { return lcp_; }  // tokens ids shared with the last prefix prompt
  void drop_prefix() { psnaps_.clear(), pids_.clear(), marks_.clear(), prefix_run_ = false; }

  // Prefill `in` on the model's state, then sample until a stop token, `limit` tokens, a full
  // context, cancel() or on_token() returning false. restored: restore() came just before; then
  // `in` may be empty (a new reply to the same prompt). on_token(t) gets each token of the reply
  // (stop tokens excluded); a token it refuses is not fed. progress(done, total): long prompts.
  GenStats run(const std::vector<int>& in, bool restored, const Sampling& s, std::mt19937_64& rng, int limit,
               const std::function<bool(int)>& on_token, const std::function<bool()>& cancel = nullptr,
               const std::function<void(int, int)>& progress = nullptr);

  std::vector<int> fed;  // tokens of the last reply fed to the model
  int stop = -1;         // its stop token (sampled, not fed); -1: none

 private:
  bool is_stop(int t) const {
    for (int s : stops_)
      if (s == t) return true;
    return false;
  }
  Qwen4Model& m_;
  std::vector<int> stops_;
  bool mtp_;
  int mtp_k_;
  float mtp_p_, mtp_temp_;
  // MTP rows not fed yet (steps without drafts): hidden rows and the token after each
  std::vector<float> pend_h_;
  std::vector<int> pend_t_;
  void pend(const float* h, int t);
  void flush(bool keep_last = false);
  // The MTP entry of a reply's last fed token waits for the token that follows it: the next
  // prompt's first token, not the reply's last sample (a reply cut by max_tokens or a tool call
  // drops it). tail_h_: that token's hidden row (empty: none). With drafts, the last MTP call is
  // undone at the end (mark slot 1) and its rows but the last go to pend.
  std::vector<float> tail_h_;
  std::vector<float> last_h_;  // rows and tokens of the last mtp_forward() of the decode (drafts)
  std::vector<int> last_t_;
  void mtp_last(const float* h, const int* t, int n);
  std::shared_ptr<Qwen4Model::Snapshot> snap_;
  int snap_pos_ = 0;
  std::vector<float> carry_;   // last hidden row of the prompt (MTP after a restore)
  struct PrefixSnap {
    int pos;
    std::shared_ptr<Qwen4Model::Snapshot> snap;
    std::vector<float> carry;  // hidden row of token pos - 1 (its MTP entry waits for token pos)
  };
  std::vector<PrefixSnap> psnaps_;  // by position
  std::vector<int> pids_;           // the last prefix prompt
  std::vector<int> marks_;          // positions to keep during the next run's prefill
  bool prefix_run_ = false;
  int lcp_ = 0;
  std::vector<float> logits0_;  // logits of the prompt's last token
};

}  // namespace xe
