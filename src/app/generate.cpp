#include "generate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace xe {

std::vector<std::pair<int, float>> sample_dist(const float* logits, int V, const Sampling& s, const std::vector<int>& seen) {
  std::vector<float> l(logits, logits + V);  // copy: rows are used twice (MTP)
  if (s.rep != 1.f || s.presence != 0.f || s.frequency != 0.f) {
    std::unordered_map<int, int> count;
    for (int t : seen) ++count[t];
    for (const auto& [t, c] : count) {
      if (s.rep != 1.f) l[t] = l[t] > 0 ? l[t] / s.rep : l[t] * s.rep;
      l[t] -= s.presence + s.frequency * float(c);
    }
  }
  if (s.temp <= 0.f) {
    const int a = int(std::max_element(l.begin(), l.end()) - l.begin());
    return {{a, 1.f}};
  }
  const int k = s.top_k > 0 ? std::min(s.top_k, V) : std::min(V, 4096);  // no top-k: the 4096 best
  std::vector<int> idx;
  if (k <= 256) {  // one scan keeping the k best sorted (a sort of all V indices took ms per row)
    std::vector<std::pair<float, int>> top;
    top.reserve(size_t(k) + 1);
    float th = -INFINITY;
    for (int i = 0; i < V; ++i) {
      const float v = l[i];
      if (int(top.size()) == k && !(v > th)) continue;
      auto at = std::upper_bound(top.begin(), top.end(), v, [](float x, const std::pair<float, int>& e) { return x > e.first; });
      top.insert(at, {v, i});
      if (int(top.size()) > k) top.pop_back();
      if (int(top.size()) == k) th = top.back().first;
    }
    for (const auto& e : top) idx.push_back(e.second);
  } else {
    idx.resize(size_t(V));
    for (int i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return l[a] > l[b]; });
  }
  std::vector<std::pair<int, float>> c(static_cast<size_t>(k));
  const float mx = l[idx[0]];
  double sum = 0;
  for (int i = 0; i < k; ++i) {
    const float p = std::exp((l[idx[i]] - mx) / s.temp);
    c[i] = {idx[i], p};
    sum += p;
  }
  for (auto& e : c) e.second = float(e.second / sum);
  size_t keep = c.size();
  if (s.top_p < 1.f) {
    double acc = 0;
    for (size_t i = 0; i < c.size(); ++i) {
      acc += c[i].second;
      if (acc >= s.top_p) {
        keep = i + 1;
        break;
      }
    }
  }
  if (s.min_p > 0.f) {
    const float th = s.min_p * c[0].second;
    size_t m = 1;
    while (m < keep && c[m].second >= th) ++m;
    keep = m;
  }
  c.resize(keep);
  sum = 0;
  for (auto& e : c) sum += e.second;
  for (auto& e : c) e.second = float(e.second / sum);
  return c;
}

int sample_draw(const std::vector<std::pair<int, float>>& d, std::mt19937_64& rng) {
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng), acc = 0;
  for (const auto& e : d) {
    acc += e.second;
    if (r < acc) return e.first;
  }
  return d.back().first;
}

float top_prob(const float* l, int V) {
  const float mx = *std::max_element(l, l + V);
  double sum = 0;
  for (int i = 0; i < V; ++i) sum += std::exp(double(l[i] - mx));
  return float(1.0 / sum);
}

namespace {
float prob(const std::vector<std::pair<int, float>>& d, int t) {
  for (const auto& e : d)
    if (e.first == t) return e.second;
  return 0.f;
}
using clk = std::chrono::steady_clock;
double secs(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }
}  // namespace

void Generator::pend(const float* h, int t) {
  pend_h_.insert(pend_h_.end(), h, h + m_.hidden_width());
  pend_t_.push_back(t);
  if (pend_t_.size() > 256) flush(true);  // one batched MTP pass per 256 tokens (~8 MB of rows)
}

// keep_last: not the last row (it pairs the last fed token with a sample that may not be fed)
void Generator::flush(bool keep_last) {
  const int n = int(pend_t_.size()) - (keep_last ? 1 : 0);
  if (n <= 0) return;
  std::vector<float> ml(m_.vocab());
  const size_t SH = size_t(m_.hidden_width());
  m_.mtp_forward(pend_h_.data(), pend_t_.data(), n, ml.data());
  pend_h_.erase(pend_h_.begin(), pend_h_.begin() + n * SH);
  pend_t_.erase(pend_t_.begin(), pend_t_.begin() + n);
}

void Generator::mtp_last(const float* h, const int* t, int n) {
  m_.mtp_mark(1);
  last_h_.assign(h, h + size_t(n) * m_.hidden_width());
  last_t_.assign(t, t + n);
}

int Generator::prefix_begin(const std::vector<int>& ids, const std::vector<int>& marks) {
  constexpr int kMaxSnaps = 16;  // (~90 MB each)
  const int P = int(ids.size());
  int lcp = 0;
  while (lcp < std::min(P, int(pids_.size())) && ids[size_t(lcp)] == pids_[size_t(lcp)]) ++lcp;
  lcp_ = lcp;
  const int lim = std::min(lcp, P - 1);  // a token at least to feed (its logits)
  while (!psnaps_.empty() && psnaps_.back().pos > lim) psnaps_.pop_back();  // their rows get written over
  int q = 0;
  if (!psnaps_.empty()) {
    const PrefixSnap& s = psnaps_.back();
    m_.restore(*s.snap);
    carry_ = s.carry, q = s.pos;
  } else {
    m_.reset();
  }
  snap_.reset(), fed.clear(), stop = -1, pend_t_.clear(), pend_h_.clear(), tail_h_.clear();
  // new marks, most useful first: where this prompt leaves the last one, one before its end,
  // the given marks, every 2048 tokens; as many as fit
  std::vector<int> want = {lcp, P - 1};
  want.insert(want.end(), marks.begin(), marks.end());
  for (int p = 2048; p < P; p += 2048) want.push_back(p);
  std::vector<int> mk;
  for (int p : want) {
    if (int(psnaps_.size() + mk.size()) >= kMaxSnaps) break;
    if (p > q && p < P && std::find(mk.begin(), mk.end(), p) == mk.end()) mk.push_back(p);
  }
  std::sort(mk.begin(), mk.end());
  marks_ = std::move(mk), pids_ = ids, prefix_run_ = true;
  return q;
}

GenStats Generator::run(const std::vector<int>& in, bool restored, const Sampling& s, std::mt19937_64& rng, int limit,
                        const std::function<bool(int)>& on_token, const std::function<bool()>& cancel,
                        const std::function<void(int, int)>& progress) {
  const int V = m_.vocab(), SH = m_.hidden_width(), P = int(in.size());
  std::vector<float> logits(size_t(2) * V), ml(V);
  GenStats st;
  st.prompt = P;
  fed.clear(), stop = -1;
  if (!prefix_run_) psnaps_.clear(), pids_.clear(), marks_.clear();  // their K/V rows get written over
  prefix_run_ = false;
  std::vector<int> cut;  // marks as offsets into `in`
  for (int p : marks_)
    if (p - m_.position() > 0 && p - m_.position() < P) cut.push_back(p - m_.position());
  marks_.clear();
  const bool draft = mtp_ && s.temp <= mtp_temp_;  // else plain steps, the MTP rows batched (pend)
  if (mtp_ && !restored && !tail_h_.empty() && P > 0) pend(tail_h_.data(), in[0]);  // continued: the last fed token's entry
  tail_h_.clear();
  if (mtp_) flush();  // the last reply's rows (a restore() dropped them)
  const auto t0 = clk::now();
  if (P == 0) {  // another reply to the last prompt
    if (!restored || !snap_) throw std::logic_error("Generator: an empty prompt needs restore()");
    std::copy(logits0_.begin(), logits0_.end(), logits.begin());
  } else {
    if (mtp_ && restored) m_.mtp_forward(carry_.data(), in.data(), 1, ml.data());  // last prompt row of the restored state
    // prefill in pieces: forward() keeps the last-layer rows of all its tokens (32 KB each), so a
    // long prompt in one call would hold GBs of them
    const int piece = 4096;
    int last = 0;  // first row of the last piece
    size_t ci = 0;
    for (int off = 0, len = 0; off < P; off += len) {
      int end = std::min(off + piece, P);
      while (ci < cut.size() && cut[ci] <= off) ++ci;
      const bool at_mark = ci < cut.size() && cut[ci] <= end;  // (a mark is < P)
      if (at_mark) end = cut[ci];
      len = end - off;
      m_.forward(in.data() + off, len, logits.data(), true);
      last = off;
      // MTP pairs (hidden p, token p + 1); the prompt's last row waits for the sample, a mark's
      // last row for the snapshot (a request restoring it has another token there)
      const int rows = end < P && !at_mark ? len : len - 1;
      if (mtp_)
        for (int r = 0; r < rows; r += 256)
          m_.mtp_forward(m_.hidden_rows() + size_t(r) * SH, in.data() + off + r + 1, std::min(256, rows - r), ml.data());
      if (at_mark) {
        PrefixSnap ps{m_.position(), m_.snapshot(), {}};
        if (mtp_) {
          ps.carry.assign(m_.hidden_rows() + size_t(len - 1) * SH, m_.hidden_rows() + size_t(len) * SH);
          m_.mtp_forward(ps.carry.data(), in.data() + end, 1, ml.data());
        }
        psnaps_.push_back(std::move(ps));
      }
      if (progress && P > piece) progress(end, P);
    }
    snap_ = m_.snapshot();
    snap_pos_ = m_.position();
    if (mtp_)  // (the model keeps hidden rows only with the MTP head)
      carry_.assign(m_.hidden_rows() + size_t(P - 1 - last) * SH, m_.hidden_rows() + size_t(P - last) * SH);
    logits0_.assign(logits.begin(), logits.begin() + V);
  }
  std::vector<int> seen;
  int cur = sample_draw(sample_dist(logits.data(), V, s, seen), rng);
  st.ttft = secs(t0);
  if (draft)
    mtp_last(carry_.data(), &cur, 1), m_.mtp_forward(carry_.data(), &cur, 1, ml.data());
  else if (mtp_)
    pend(carry_.data(), cur);
  const int K = std::clamp(mtp_k_, 1, 3);  // drafts per verify pass (MTP; verify takes at most 4 tokens)
  if (draft) logits.resize(size_t(K + 1) * V);
  std::vector<float> hk;                       // hidden rows of a verify pass
  std::vector<int> vin(K + 1), drafts, nx;      // [cur, drafts...]; MTP tokens after a pass
  std::vector<std::vector<std::pair<int, float>>> qs;  // the draft distributions
  std::uniform_real_distribution<double> u(0.0, 1.0);
  const auto t1 = clk::now();
  // calibration of the drafts' confidence: kept drafts / the expected number (sum over drafts of
  // the confidence product), decayed over the passes. Under sampling, or on text the MTP guesses
  // badly, fewer are kept than the top probabilities say (measured); the gate uses conf * cal.
  double kept_sum = 2, expect_sum = 2;
  auto halt = [&] { return (cancel && cancel()) || st.emitted >= limit || m_.position() + K + 2 >= m_.max_ctx(); };
  for (;;) {
    if (is_stop(cur)) {
      st.stop_token = true;
      stop = cur;
      break;
    }
    // cur is sampled, not fed yet: stop here (it is dropped) or give it out and go on
    if (halt()) break;
    ++st.emitted;
    if (!on_token(cur)) break;
    seen.push_back(cur);
    if (!draft) {
      m_.forward(&cur, 1, logits.data(), true);
      fed.push_back(cur);
      cur = sample_draw(sample_dist(logits.data(), V, s, seen), rng);
      if (mtp_) pend(m_.hidden_rows(), cur);
      continue;
    }
    // speculative: drafts d1..dK ~ q1..qK from the MTP, each step on the MTP layer's own output
    // (its KV entries are dropped after the pass), then [cur, d1..dK] through the main model
    drafts.clear(), qs.clear();
    const size_t seen0 = seen.size();
    bool chained = false;
    double conf = 1;  // product of the drafts' top probabilities: roughly the chance all are kept
    const double cal = std::clamp(kept_sum / expect_sum, 0.1, 1.5);
    double expect = 0;
    for (int i = 0; i < K; ++i) {
      if (i > 0) {
        if (!chained) m_.mtp_mark(), chained = true;
        m_.mtp_forward(m_.mtp_hidden_last(), &drafts.back(), 1, ml.data());
      }
      conf *= top_prob(ml.data(), V);
      if (mtp_p_ > 0 && conf * cal < mtp_p_) break;  // unsure: verify what we have
      expect += conf;
      qs.push_back(sample_dist(ml.data(), V, s, seen));
      drafts.push_back(sample_draw(qs.back(), rng));
      if (is_stop(drafts.back())) break;  // nothing follows a stop token
      seen.push_back(drafts.back());
    }
    seen.resize(seen0);
    if (chained) m_.mtp_restore();
    const int D = int(drafts.size());
    if (D > 0) kept_sum *= 0.95, expect_sum = expect_sum * 0.95 + expect;
    if (D == 0) {  // no draft: a plain step (cheaper than a verify pass), then the MTP row for it
      m_.forward(&cur, 1, logits.data(), true);
      fed.push_back(cur);
      ++st.plain;
      kept_sum += 0.03 * (expect_sum - kept_sum);  // without passes the calibration drifts back to 1 (try again)
      const int nxt = sample_draw(sample_dist(logits.data(), V, s, seen), rng);
      mtp_last(m_.hidden_rows(), &nxt, 1);
      m_.mtp_forward(m_.hidden_rows(), &nxt, 1, ml.data());
      cur = nxt;
      continue;
    }
    vin[0] = cur;
    std::copy(drafts.begin(), drafts.end(), vin.begin() + 1);
    m_.begin_verify();
    m_.forward(vin.data(), D + 1, logits.data());
    ++st.passes;
    hk.assign(m_.hidden_rows(), m_.hidden_rows() + size_t(D + 1) * SH);
    // accept d_i with probability min(1, p_i(d_i) / q_i(d_i)); the first rejected one is replaced
    // by a draw from max(p_i - q_i, 0); all accepted: a bonus token from the last row
    int m = 1, next = -1;  // m: tokens kept (cur and the accepted drafts)
    bool done = false;
    for (int i = 0; i < D && next < 0 && !done; ++i) {
      const auto p = sample_dist(logits.data() + size_t(i) * V, V, s, seen);
      const float pq = prob(qs[i], drafts[i]), pp = prob(p, drafts[i]);
      if (!(pq > 0 && u(rng) < std::min(1.0, double(pp) / pq))) {
        std::vector<std::pair<int, float>> r;
        double sum = 0;
        for (const auto& [t, pt] : p) {
          const float v = std::max(0.f, pt - prob(qs[i], t));
          if (v > 0) r.push_back({t, v}), sum += v;
        }
        if (r.empty()) r = p, sum = 1;
        for (auto& e : r) e.second = float(e.second / sum);
        next = sample_draw(r, rng);
        break;
      }
      ++st.accepted;
      kept_sum += 1;
      if (is_stop(drafts[i])) {
        next = drafts[i];  // ends the reply, not fed
      } else if (halt()) {
        done = true;
      } else {
        ++st.emitted;
        if (!on_token(drafts[i])) {
          done = true;
        } else {
          seen.push_back(drafts[i]);
          ++m;
        }
      }
    }
    if (next < 0 && !done) next = sample_draw(sample_dist(logits.data() + size_t(D) * V, V, s, seen), rng);
    m_.commit(m);  // the state keeps cur and the accepted drafts
    fed.insert(fed.end(), vin.begin(), vin.begin() + m);
    if (done) {  // the MTP has no entries for vin[0..m): those but the last now, the last one waits
      for (int j = 0; j + 1 < m; ++j) pend(hk.data() + size_t(j) * SH, vin[j + 1]);
      tail_h_.assign(hk.data() + size_t(m - 1) * SH, hk.data() + size_t(m) * SH);
      break;
    }
    // MTP rows: (hidden of vin[j], token after it) for j < m
    nx.assign(vin.begin() + 1, vin.begin() + m);
    nx.push_back(next);
    mtp_last(hk.data(), nx.data(), m);
    m_.mtp_forward(hk.data(), nx.data(), m, ml.data());
    cur = next;
  }
  // the loop ends with cur sampled, not fed (or a stop token): the MTP entry pairing the last fed
  // token with it is taken back, it is made again with the next prompt's first token
  if (mtp_ && tail_h_.empty()) {
    if (!draft) {  // pend's last row is (last fed token, cur)
      tail_h_.assign(pend_h_.end() - SH, pend_h_.end());
      pend_h_.resize(pend_h_.size() - SH), pend_t_.pop_back();
    } else {
      m_.mtp_restore(1);
      const int n = int(last_t_.size());
      for (int j = 0; j + 1 < n; ++j) pend(last_h_.data() + size_t(j) * SH, last_t_[j]);
      tail_h_.assign(last_h_.end() - SH, last_h_.end());
    }
  }
  st.decode_s = secs(t1);
  return st;
}

}  // namespace xe
