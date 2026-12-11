#include "chat.h"

#include "generate.h"

#include "host/tokenizer.h"
#include "model/qwen4.h"
#include "model/vision.h"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe {
namespace {

std::atomic<bool> g_busy{false}, g_stop{false};

BOOL WINAPI on_ctrl(DWORD type) {
  if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT) return FALSE;
  if (g_busy) {  // stop the reply, keep the program
    g_stop = true;
    return TRUE;
  }
  return FALSE;  // idle: default (exit)
}

// console I/O in UTF-8
bool g_console_in = false;
void console_setup() {
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
  DWORD m = 0;
  if (GetConsoleMode(out, &m)) SetConsoleMode(out, m | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
  DWORD im = 0;
  g_console_in = GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &im) != 0;
  SetConsoleCtrlHandler(on_ctrl, TRUE);
}

bool read_line(std::string& line) {  // false at end of input
  line.clear();
  if (g_console_in) {  // ReadConsoleW: the A version loses non-ASCII input
    std::wstring w;
    wchar_t buf[512];
    for (;;) {
      DWORD n = 0;
      if (!ReadConsoleW(GetStdHandle(STD_INPUT_HANDLE), buf, 512, &n, nullptr) || n == 0) return !w.empty();
      w.append(buf, n);
      if (!w.empty() && w.back() == L'\n') break;
    }
    while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
    const int len = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    line.resize(size_t(len));
    WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), line.data(), len, nullptr, nullptr);
    return true;
  }
  char buf[4096];
  bool any = false;
  while (std::fgets(buf, sizeof buf, stdin)) {
    any = true;
    line += buf;
    if (!line.empty() && line.back() == '\n') break;
  }
  while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  return any;
}

// prints only whole UTF-8 sequences
struct Utf8Out {
  std::string pending;
  void put(const std::string& b) {
    pending += b;
    size_t n = pending.size(), cut = n;
    // keep an incomplete sequence at the end
    for (size_t k = 1; k <= 3 && k <= n; ++k) {
      const unsigned char c = pending[n - k];
      if ((c & 0xC0) == 0x80) continue;
      const size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
      if (need > k) cut = n - k;
      break;
    }
    std::fwrite(pending.data(), 1, cut, stdout);
    std::fflush(stdout);
    pending.erase(0, cut);
  }
  void flush() {
    std::fwrite(pending.data(), 1, pending.size(), stdout);
    std::fflush(stdout);
    pending.clear();
  }
};

using clk = std::chrono::steady_clock;
double secs(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

class Session {
 public:
  Session(Qwen4Model& m, const Tokenizer& tok, const ChatOptions& o)
      : m_(m), tok_(tok), o_(o), gen_(m, {tok.special("<|im_end|>"), tok.special("<|endoftext|>")}, o.mtp, o.mtp_k, o.mtp_p, o.mtp_temp) {
    im_start_ = tok.special("<|im_start|>"), im_end_ = tok.special("<|im_end|>");
    eot_ = tok.special("<|endoftext|>"), think_ = tok.special("<think>"), think_end_ = tok.special("</think>");
    if (im_start_ < 0 || im_end_ < 0 || think_ < 0 || think_end_ < 0) throw std::runtime_error("chat: special tokens missing");
    rng_.seed(o.seed ? o.seed : uint64_t(clk::now().time_since_epoch().count()));
    set_effort(o.effort);
    system_ = o.system;
  }

  void set_effort(const std::string& e) {
    if (e != "off" && e != "low" && e != "high" && e != "xhigh") throw std::runtime_error("effort: off, low, high or xhigh");
    effort_ = e;
    const bool think = e != "off";  // model card: thinking / non-thinking parameters
    s_.temp = o_.temp >= 0 ? o_.temp : think ? 1.0f : 0.7f;
    s_.top_p = o_.top_p >= 0 ? o_.top_p : think ? 0.95f : 0.8f;
    s_.top_k = o_.top_k >= 0 ? o_.top_k : 20;
    s_.min_p = o_.min_p >= 0 ? o_.min_p : 0.f;
    s_.presence = o_.presence >= 0 ? o_.presence : think ? 0.f : 1.5f;
    s_.rep = o_.rep >= 0 ? o_.rep : 1.f;
  }
  void set_system(const std::string& s) { system_ = s; }

  // /image <path>: encode now, attach to the next user message (before its text)
  void add_image(std::string path) {
    while (!path.empty() && (path.back() == ' ' || path.back() == '"')) path.pop_back();
    while (!path.empty() && (path.front() == ' ' || path.front() == '"')) path.erase(0, 1);
    if (path.empty()) throw std::runtime_error("/image <file>");
    const double t_load = load_encoder();
    const auto t1 = clk::now();
    VisionImage im = load_image(path, o_.image_max_pixels);
    Pending p;
    p.e = vis_->encode(im);
    p.gh = im.gh / 2, p.gw = im.gw / 2;
    std::printf("\x1b[90m[image %dx%d -> %dx%d px, %d tokens; encoded in %.2f s%s]\x1b[0m\n", im.src_w, im.src_h,
                im.gw * 16, im.gh * 16, p.gh * p.gw, secs(t1), t_load > 0.05 ? (", encoder loaded in " + fmt(t_load) + " s").c_str() : "");
    images_.push_back(std::move(p));
    release_encoder();
  }
  // /video <path>: sample frames (2 per second), encode every frame pair now, attach to the next message
  void add_video(std::string path) {
    while (!path.empty() && (path.back() == ' ' || path.back() == '"')) path.pop_back();
    while (!path.empty() && (path.front() == ' ' || path.front() == '"')) path.erase(0, 1);
    if (path.empty()) throw std::runtime_error("/video <file>");
    const double t_load = load_encoder();
    const auto t1 = clk::now();
    VisionImage v = load_video(path, o_.video_max_pixels, 4096, o_.video_fps);
    const double t_dec = secs(t1);
    const int pairs = v.frames / 2, T = (v.gh / 2) * (v.gw / 2);
    std::printf("\x1b[90m[video %dx%d, %d frames at %.2f fps (%.1f s): %d sampled -> %dx%d px, %d x %d = %d tokens; decoded in %.2f s]\x1b[0m\n",
                v.src_w, v.src_h, v.total_frames, v.fps, v.total_frames / v.fps, int(v.indices.size()), v.gw * 16, v.gh * 16, pairs,
                T, pairs * T, t_dec);
    const auto t2 = clk::now();
    std::vector<float> e = vis_->encode(v, [&](int d, int n) {
      std::printf("\r\x1b[90m[encoding frame pairs %d/%d, %.0f s]\x1b[0m", d, n, secs(t2));
      std::fflush(stdout);
    });
    std::printf("\n\x1b[90m[video encoded in %.2f s%s]\x1b[0m\n", secs(t2),
                t_load > 0.05 ? (", encoder loaded in " + fmt(t_load) + " s").c_str() : "");
    Pending p;
    p.video = true;
    p.gh = v.gh / 2, p.gw = v.gw / 2;
    p.e = std::move(e);
    p.ts = v.timestamps;
    images_.push_back(std::move(p));
    release_encoder();
  }
  void drop_images() { images_.clear(); }
  double load_encoder() {
    const auto t0 = clk::now();
    if (!vis_) {
      vis_ = std::make_unique<VisionEncoder>(o_.myllm);
      vt_ = {vis_->image_token(), vis_->video_token(), vis_->vision_start(), vis_->vision_end()};
      m_.set_image_token(vt_.image, vt_.video);
    }
    return secs(t0);
  }
  // the encoder's ~0.9 GB of weights go back after each use unless --vision-keep (reloading them
  // takes ~0.3 s while vision.bin is in the file cache)
  void release_encoder() {
    if (!o_.vision_keep) vis_.reset();
  }
  void set_show_think(bool on) { o_.show_think = on; }
  const std::string& effort() const { return effort_; }
  const Sampling& sampling() const { return s_; }

  void reset() {
    images_.clear();
    m_.reset();
    started_ = false;
    gen_.forget();
  }

  // One turn: the user's text in, the reply streamed out. The tokens are those of the model's
  // encoding_qwen4.py (render_tokens with add_generation_prompt): every segment encoded on its own,
  // control tokens only from the protocol, and the history re-rendered (see canonical()).
  void turn(const std::string& user) {
    std::vector<int> in;
    auto data = [&](const std::string& t) {
      const auto v = tok_.encode(t);
      in.insert(in.end(), v.begin(), v.end());
    };
    auto block = [&](const char* role, const std::string& content) {  // <|im_start|>role\n content <|im_end|>\n
      in.push_back(im_start_);
      data(std::string(role) + "\n");
      data(content);
      in.push_back(im_end_);
      data("\n");
    };
    const bool thinking = effort_ != "off";
    bool restore = false;
    if (!started_) {
      block("system", "Reasoning effort is set to " + effort_ + ".");
      if (!system_.empty()) block("system", system_);
    } else {
      // the last reply as the template renders it from (reasoning, content); the state holds the
      // sampled tokens: when they differ, go back to the start of the reply and feed the rendering
      in = canonical(thinking);
      std::vector<int> fed = gen_.fed;
      if (gen_.stop >= 0) fed.push_back(gen_.stop);
      restore = in != fed;
      if (!restore) in = {gen_.stop};
      data("\n");
    }
    if (images_.empty()) {
      block("user", user);
    } else {  // <|im_start|>user\n [<|vision_start|> pad x N <|vision_end|>]... text <|im_end|>\n
      in.push_back(im_start_);
      data("user\n");
      for (const auto& p : images_) {
        in.push_back(vt_.vs);
        if (!p.video) {
          in.insert(in.end(), size_t(p.gh) * p.gw, vt_.image);
        } else {  // the processor's replacement of the one <|video_pad|> (processing_qwen4 replace_video_token)
          for (double s : p.ts) {
            char b[48];
            std::snprintf(b, sizeof b, "<%.1f seconds>", s);
            data(b);
            in.push_back(vt_.vs);
            in.insert(in.end(), size_t(p.gh) * p.gw, vt_.video);
            in.push_back(vt_.ve);
          }
        }
        in.push_back(vt_.ve);
      }
      data(user);
      in.push_back(im_end_);
      data("\n");
    }
    in.push_back(im_start_);
    data("assistant\n");
    in.push_back(think_);
    if (!thinking) in.push_back(think_end_);

    const int at = restore ? gen_.snapshot_pos() : m_.position();
    if (at + int(in.size()) + 8 > m_.max_ctx()) {
      std::printf("\x1b[33m[context full: %d of %d tokens used; /reset starts a new conversation]\x1b[0m\n",
                  m_.position(), m_.max_ctx());
      return;
    }
    if (restore) gen_.restore(), ++restores_, seq_.resize(size_t(gen_.snapshot_pos()));
    else seq_.insert(seq_.end(), gen_.fed.begin(), gen_.fed.end());
    for (auto& p : images_) {
      const size_t T = size_t(p.gh) * p.gw, H = size_t(m_.hidden());
      const size_t n = p.e.size() / (T * H);  // frame pairs (an image: 1), each its own run of pads
      for (size_t g = 0; g < n; ++g)
        m_.queue_image(std::vector<float>(p.e.begin() + g * T * H, p.e.begin() + (g + 1) * T * H), p.gh, p.gw);
    }
    images_.clear();
    if (started_) msgs_.push_back({"asst", last_reply_bytes(thinking)});
    else {
      msgs_.clear(), seq_.clear();
      msgs_.push_back({"effort", effort_});
      if (!system_.empty()) msgs_.push_back({"sys", system_});
    }
    msgs_.push_back({"user", user});
    seq_.insert(seq_.end(), in.begin(), in.end());
    dump();
    started_ = true;
    reply(in, thinking, restore);
  }

 private:
  // reasoning  content of the last reply, raw bytes (the reference strips them itself)
  std::string last_reply_bytes(bool thinking) const {
    size_t k = 0;
    std::string r, c;
    if (thinking) {
      while (k < gen_.fed.size() && gen_.fed[k] != think_end_) r += tok_.decode_bytes(gen_.fed[k++]);
      if (k < gen_.fed.size()) ++k;
    }
    for (; k < gen_.fed.size(); ++k) c += tok_.decode_bytes(gen_.fed[k]);
    return r + '\x01' + c;
  }
  // XE_CHAT_DUMP=file: the token sequence of the model's state up to the generation prompt and the
  // messages, for tests/python/chat_template_check.py (strings in hex)
  void dump() const {
    const char* f = std::getenv("XE_CHAT_DUMP");
    if (!f) return;
    std::FILE* o = std::fopen(f, "wb");
    if (!o) return;
    std::fprintf(o, "ids");
    for (size_t i = 0; i < seq_.size(); ++i) std::fprintf(o, "%c%d", i ? ',' : ' ', seq_[i]);
    std::fprintf(o, "\n");
    for (const auto& [k, v] : msgs_) {
      std::fprintf(o, "%s ", k.c_str());
      for (unsigned char c : v) std::fprintf(o, "%02x", c);
      std::fprintf(o, "\n");
    }
    std::fclose(o);
  }
  // Python str.strip() whitespace
  static bool py_space(uint32_t c) {
    return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
  }
  // bytes -> valid UTF-8 (invalid bytes as U+FFFD, like bytes.decode(errors="replace")), then strip()
  static std::string clean_strip(const std::string& b) {
    std::vector<uint32_t> cps;
    for (size_t i = 0; i < b.size();) {
      const unsigned char c = b[i];
      int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
      uint32_t cp = n == 1 ? c : n == 2 ? c & 31 : n == 3 ? c & 15 : c & 7;
      int k = 1;
      for (; k < n && i + k < b.size() && (b[i + k] & 0xC0) == 0x80; ++k) cp = cp << 6 | (b[i + k] & 63);
      const bool ok = n > 0 && k == n && !(n == 2 && cp < 0x80) && !(n == 3 && (cp < 0x800 || (cp >= 0xD800 && cp < 0xE000))) &&
                      !(n == 4 && (cp < 0x10000 || cp > 0x10FFFF));
      cps.push_back(ok ? cp : 0xFFFD);
      i += ok ? n : std::max(1, k);
    }
    size_t a = 0, e = cps.size();
    while (a < e && py_space(cps[a])) ++a;
    while (e > a && py_space(cps[e - 1])) --e;
    std::string o;
    for (size_t i = a; i < e; ++i) {
      const uint32_t c = cps[i];
      if (c < 0x80) o += char(c);
      else if (c < 0x800) o += char(0xC0 | c >> 6), o += char(0x80 | (c & 63));
      else if (c < 0x10000) o += char(0xE0 | c >> 12), o += char(0x80 | (c >> 6 & 63)), o += char(0x80 | (c & 63));
      else o += char(0xF0 | c >> 18), o += char(0x80 | (c >> 12 & 63)), o += char(0x80 | (c >> 6 & 63)), o += char(0x80 | (c & 63));
    }
    return o;
  }
  // The last reply after the generation prompt, as _render_assistant writes it back:
  // [strip(reasoning) </think>] strip(content) <|im_end|>. Reasoning: the tokens before the first
  // </think> (all of them if it never came: an interrupted reply), as parse_assistant_response_ids.
  std::vector<int> canonical(bool thinking) const {
    size_t k = 0;
    std::string reasoning, content;
    if (thinking) {
      while (k < gen_.fed.size() && gen_.fed[k] != think_end_) reasoning += tok_.decode_bytes(gen_.fed[k++]);
      if (k < gen_.fed.size()) ++k;
    }
    for (; k < gen_.fed.size(); ++k) content += tok_.decode_bytes(gen_.fed[k]);
    std::vector<int> v;
    if (thinking) {
      v = tok_.encode(clean_strip(reasoning));
      v.push_back(think_end_);
    }
    const auto c = tok_.encode(clean_strip(content));
    v.insert(v.end(), c.begin(), c.end());
    v.push_back(im_end_);
    return v;
  }

  void reply(const std::vector<int>& in, bool thinking, bool restored) {
    const int P = int(in.size());
    Utf8Out out;
    bool in_think = thinking, first = true;
    auto emit = [&](int t) {  // print a token of the reply
      if (first) {
        first = false;
        if (in_think && o_.show_think) std::printf("\x1b[90m");
      }
      if (t == think_end_) {
        if (in_think) {
          out.flush();
          if (o_.show_think) std::printf("\x1b[0m\n");
          in_think = false;
        }
        return true;
      }
      if (tok_.is_special(t)) return true;
      if (in_think && !o_.show_think) return true;
      out.put(tok_.decode_bytes(t));
      return true;
    };
    const auto t0 = clk::now();
    auto progress = [&](int done, int total) {
      std::printf("\r\x1b[90m[prompt %d/%d tokens, %.0f s]\x1b[0m", done, total, secs(t0));
      static const bool prof = std::getenv("XE_CHAT_PROF") != nullptr;  // per piece breakdown
      if (prof) std::fprintf(stderr, "\npiece %d: %s\n", done, m_.sublayer_timing().c_str());
      if (done == total) std::printf("\n");
      std::fflush(stdout);
    };
    g_stop = false;
    g_busy = true;
    const int limit = o_.max_tokens > 0 ? o_.max_tokens : 1 << 30;
    const GenStats st = gen_.run(in, restored, s_, rng_, limit, emit, [] { return g_stop.load(); }, progress);
    g_busy = false;
    out.flush();
    if (in_think && o_.show_think) std::printf("\x1b[0m");
    std::printf("\n\x1b[90m[%d prompt tokens, first token %.2f s | %d tokens, %.2f tok/s", P, st.ttft, st.emitted,
                st.decode_s > 0 ? st.emitted / st.decode_s : 0.0);
    if (o_.mtp && st.passes) std::printf(", MTP %.2f drafts accepted/pass", double(st.accepted) / st.passes);
    std::printf(" | context %d/%d%s%s]\x1b[0m\n", m_.position() + 1, m_.max_ctx(), restored ? ", history re-rendered" : "",
                g_stop ? ", stopped" : !st.stop_token ? ", length limit" : "");
  }

  static std::string fmt(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f", v);
    return b;
  }
  struct Pending {
    std::vector<float> e;  // [pairs][gh * gw][hidden]
    int gh = 0, gw = 0;
    bool video = false;
    std::vector<double> ts;  // video: timestamp of each frame pair
  };
  std::unique_ptr<VisionEncoder> vis_;
  struct {
    int image = -1, video = -1, vs = -1, ve = -1;
  } vt_;  // token ids of the encoder's vision.json (kept when the encoder is released)
  std::vector<Pending> images_;  // attached to the next user message
  Qwen4Model& m_;
  const Tokenizer& tok_;
  ChatOptions o_;
  Sampling s_{};
  std::string effort_, system_;
  int im_start_, im_end_, eot_, think_, think_end_;
  Generator gen_;             // the last reply: its tokens fed to the model, its stop token
  std::vector<int> seq_;      // every token in the model's state (XE_CHAT_DUMP)
  std::vector<std::pair<std::string, std::string>> msgs_;
 public:
  int restores_ = 0;
 private:
  bool started_ = false;
  std::mt19937_64 rng_;
};

void help() {
  std::printf(
      "\x1b[90mcommands: /reset (new conversation), /effort off|low|high|xhigh, /system <text>, /think on|off,\n"
      "          /image <file>, /video <file> (attach to the next message), /noimage,\n"
      "          /quit. A line ending in \\ continues on the next line. Ctrl+C stops a reply.\x1b[0m\n");
}

}  // namespace

int run_chat(Qwen4Model& model, const ChatOptions& o) {
  console_setup();
  const auto t0 = clk::now();
  Tokenizer tok(o.tokenizer);
  Session s(model, tok, o);
  std::printf("\x1b[90mtokenizer loaded in %.2f s; effort %s, temperature %.2f, top-p %.2f, top-k %d%s, context %d (KV %.2f GB)\x1b[0m\n",
              secs(t0), s.effort().c_str(), s.sampling().temp, s.sampling().top_p, s.sampling().top_k,
              o.mtp ? ", MTP" : "", model.max_ctx(), double(model.kv_bytes()) / (1 << 30));
  help();
  std::ifstream script;
  if (!o.input.empty()) {
    script.open(o.input, std::ios::binary);
    if (!script) throw std::runtime_error("cannot open " + o.input);
  }
  for (;;) {
    std::printf("\n\x1b[1m> \x1b[0m");
    std::fflush(stdout);
    std::string line, part;
    bool more = true;
    while (more) {
      bool ok;
      if (script.is_open()) {
        ok = bool(std::getline(script, part));
        if (ok && !part.empty() && part.back() == '\r') part.pop_back();
        if (ok) std::printf("%s\n", part.c_str());
      } else {
        ok = read_line(part);
      }
      if (!ok) return 0;
      more = !part.empty() && part.back() == '\\';
      if (more) part.back() = '\n';
      line += part;
    }
    if (line.empty()) continue;
    if (line[0] == '/') {
      const size_t sp = line.find(' ');
      const std::string cmd = line.substr(0, sp), arg = sp == std::string::npos ? "" : line.substr(sp + 1);
      try {
        if (cmd == "/quit" || cmd == "/exit") return 0;
        if (cmd == "/reset") s.reset(), std::printf("\x1b[90m[new conversation]\x1b[0m\n");
        else if (cmd == "/effort") s.set_effort(arg), s.reset(), std::printf("\x1b[90m[effort %s, new conversation]\x1b[0m\n", arg.c_str());
        else if (cmd == "/system") s.set_system(arg), s.reset(), std::printf("\x1b[90m[system message set, new conversation]\x1b[0m\n");
        else if (cmd == "/image") s.add_image(arg);
        else if (cmd == "/video") s.add_video(arg);
        else if (cmd == "/noimage") s.drop_images(), std::printf("\x1b[90m[images dropped]\x1b[0m\n");
        else if (cmd == "/think") s.set_show_think(arg != "off"), std::printf("\x1b[90m[reasoning %s]\x1b[0m\n", arg != "off" ? "shown" : "hidden");
        else help();
      } catch (const std::exception& e) {
        std::printf("\x1b[31m%s\x1b[0m\n", e.what());
      }
      continue;
    }
    s.turn(line);
  }
}

}  // namespace xe
