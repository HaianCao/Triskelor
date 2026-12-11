#include "server.h"

#include "host/chat_template.h"
#include "host/api_json.h"
#include "host/tokenizer.h"
#include "model/qwen4.h"
#include "model/vision.h"
#include "api_compat.h"
#include "chat_page.h"
#include "generate.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace xe {
namespace {

using clk = std::chrono::steady_clock;
double secs(clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); }

// an error the client gets as {"error": {...}} with this HTTP status
using HttpError = ApiError;

std::string lower(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// ---------------------------------------------------------------- HTTP

bool send_all(SOCKET s, const std::string& d) {
  for (size_t off = 0; off < d.size();) {
    const int n = send(s, d.data() + off, int(std::min<size_t>(d.size() - off, size_t(1) << 20)), 0);
    if (n <= 0) return false;
    off += size_t(n);
  }
  return true;
}

// the client went away (closed or reset); it sends nothing more after its request
bool peer_gone(SOCKET s) {
  fd_set r;
  FD_ZERO(&r);
  FD_SET(s, &r);
  timeval tv{0, 0};
  if (select(0, &r, nullptr, nullptr, &tv) <= 0) return false;
  char c;
  return recv(s, &c, 1, MSG_PEEK) <= 0;
}

const char* status_text(int s) {
  switch (s) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
  }
}

std::string g_cors;  // ServerOptions::cors

std::string cors_headers() {
  return g_cors.empty() ? std::string() : "Access-Control-Allow-Origin: " + g_cors + "\r\nVary: Origin\r\n";
}

void respond(SOCKET s, int status, const std::string& body, const char* type = "application/json",
             const std::string& extra = "") {
  std::string h = "HTTP/1.1 " + std::to_string(status) + " " + status_text(status) + "\r\nContent-Type: " + type +
                  "\r\nContent-Length: " + std::to_string(body.size()) + "\r\n" + cors_headers() + extra +
                  "Connection: close\r\n\r\n";
  send_all(s, h + body);
}

std::string error_json(int status, const std::string& msg, Api api = Api::Chat) { return api_error_body(api, status, msg); }

struct Request {
  std::string method, path, body;
  std::vector<std::pair<std::string, std::string>> headers;  // names in lower case
  std::string header(const std::string& k) const {
    for (const auto& [n, v] : headers)
      if (n == k) return v;
    return "";
  }
};

const size_t kMaxBody = size_t(1) << 30;  // base64 videos can be large

// false: nothing usable (closed, timed out); HttpError: a malformed request
bool read_request(SOCKET s, Request& r) {
  std::string buf;
  char tmp[65536];
  size_t he;
  for (;;) {
    he = buf.find("\r\n\r\n");
    if (he != std::string::npos) break;
    if (buf.size() > 65536) throw HttpError(413, "request headers too large");
    const int n = recv(s, tmp, sizeof tmp, 0);
    if (n <= 0) return false;
    buf.append(tmp, size_t(n));
  }
  std::istringstream hs(buf.substr(0, he));
  std::string line;
  std::getline(hs, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  std::istringstream rl(line);
  std::string version;
  rl >> r.method >> r.path >> version;
  if (r.method.empty() || r.path.empty()) throw HttpError(400, "malformed request line");
  while (std::getline(hs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const size_t c = line.find(':');
    if (c == std::string::npos) continue;
    std::string v = line.substr(c + 1);
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(0, 1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t')) v.pop_back();
    r.headers.emplace_back(lower(line.substr(0, c)), v);
  }
  std::string rest = buf.substr(he + 4);
  if (lower(r.header("expect")) == "100-continue") send_all(s, "HTTP/1.1 100 Continue\r\n\r\n");
  auto more = [&]() {
    const int n = recv(s, tmp, sizeof tmp, 0);
    if (n <= 0) return false;
    rest.append(tmp, size_t(n));
    return true;
  };
  if (lower(r.header("transfer-encoding")).find("chunked") != std::string::npos) {
    size_t p = 0;
    for (;;) {
      size_t e;
      while ((e = rest.find("\r\n", p)) == std::string::npos)
        if (!more()) return false;
      const size_t n = std::strtoull(rest.substr(p, e - p).c_str(), nullptr, 16);
      if (r.body.size() + n > kMaxBody) throw HttpError(413, "request body too large");
      while (rest.size() < e + 2 + n + 2)
        if (!more()) return false;
      r.body.append(rest, e + 2, n);
      p = e + 2 + n + 2;
      if (n == 0) break;
    }
    return true;
  }
  const std::string cl = r.header("content-length");
  const size_t len = cl.empty() ? 0 : std::strtoull(cl.c_str(), nullptr, 10);
  if (len > kMaxBody) throw HttpError(413, "request body too large");
  r.body.reserve(len);
  while (rest.size() < len)
    if (!more()) return false;
  r.body = rest.substr(0, len);
  return true;
}

// ---------------------------------------------------------------- media

std::string base64_decode(const std::string& in) {
  static int8_t map[256];
  static bool init = false;
  if (!init) {
    std::memset(map, -1, sizeof map);
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) map[static_cast<unsigned char>(a[i])] = int8_t(i);
    map['-'] = 62, map['_'] = 63;  // url-safe
    init = true;
  }
  std::string out;
  out.reserve(in.size() * 3 / 4);
  uint32_t acc = 0;
  int bits = 0;
  for (unsigned char c : in) {
    if (c == '=') break;
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    if (map[c] < 0) throw HttpError(400, "invalid base64 in a media URL");
    acc = acc << 6 | uint32_t(map[c]);
    if ((bits += 6) >= 8) bits -= 8, out += char(acc >> bits & 0xFF);
  }
  return out;
}

std::string ext_of_mime(const std::string& m) {
  static const std::pair<const char*, const char*> t[] = {
      {"image/png", "png"},      {"image/jpeg", "jpg"},       {"image/jpg", "jpg"},         {"image/gif", "gif"},
      {"image/webp", "webp"},    {"image/bmp", "bmp"},        {"image/tiff", "tiff"},       {"image/heic", "heic"},
      {"video/mp4", "mp4"},      {"video/webm", "webm"},      {"video/quicktime", "mov"},   {"video/x-msvideo", "avi"},
      {"video/x-matroska", "mkv"}, {"video/x-ms-wmv", "wmv"}, {"video/mpeg", "mpg"},        {"video/3gpp", "3gp"}};
  for (const auto& [k, v] : t)
    if (m == k) return v;
  return "bin";
}

uint64_t fnv(const std::string& b, uint64_t h = 1469598103934665603ull) {
  for (unsigned char c : b) h = (h ^ c) * 1099511628211ull;
  return h;
}

struct Media {
  bool video = false;
  std::string bytes, ext;
  uint64_t key = 0;  // bytes and preprocessing options
  int gh = 0, gw = 0;  // patch grid
  std::vector<double> ts;  // video: timestamp of each frame pair
  std::unique_ptr<VisionImage> img;  // preprocessed (when it was decoded in this request)
  int pairs() const { return video ? int(ts.size()) : 1; }
};

struct MediaMeta {
  int gh, gw;
  std::vector<double> ts;
};

// one queued run of pad tokens: where it starts, which media (and frame pair) fills it
struct Run {
  int start;
  int media, pair;
  uint64_t key;
};

struct Prompt {
  std::vector<int> ids;
  std::vector<Run> runs;
};

// ---------------------------------------------------------------- the server

struct Job {
  Request req;
  Json body;
  Api api = Api::Chat;
  SOCKET s = INVALID_SOCKET;
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
};

std::string rand_hex(std::mt19937_64& g, int n) {
  static const char* h = "0123456789abcdef";
  std::string s;
  for (int i = 0; i < n; ++i) s += h[g() & 15];
  return s;
}

class Server {
 public:
  Server(Qwen4Model& m, const ServerOptions& o)
      : m_(m), o_(o), tok_(o.chat.tokenizer), tmpl_(tok_), gen_(m, {tmpl_.im_end, tmpl_.eot}, o.chat.mtp, o.chat.mtp_k, o.chat.mtp_p, o.chat.mtp_temp), ids_rng_(std::random_device{}()) {
    m_.set_image_token(tmpl_.image_pad, tmpl_.video_pad);
    // system_fingerprint: changes with the build and the settings that change outputs
    const std::string cfg = o.model_name + "|" + o.chat.myllm + "|" + std::to_string(o.chat.mtp) + "|" + __DATE__ " " __TIME__;
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : cfg) h = (h ^ c) * 1099511628211ull;
    char buf[32];
    std::snprintf(buf, sizeof buf, "fp_%012llx", (unsigned long long)(h & 0xFFFFFFFFFFFFull));
    fingerprint_ = buf;
  }
  void handle(Job& j);
  int served = 0;

 private:
  void complete(Job& j, bool& streaming);
  void load_source(const std::string& src, bool raw_b64, Media& md) const;
  VisionImage preprocess(const Media& md, int max_px, int min_px, long long vmax_px, double fps) const;
  bool same_prefix(const Prompt& a, const Prompt& b, int n) const;
  int splice_reply(std::vector<int>& ids) const;

  Qwen4Model& m_;
  ServerOptions o_;
  Tokenizer tok_;
  ChatTemplate tmpl_;
  Generator gen_;
  std::mt19937_64 ids_rng_;
  std::string fingerprint_;
  std::unique_ptr<ReplyWriter> writer_;  // of the request being served (after its begin())
  // Responses kept for previous_response_id: id -> the conversation (no instructions) with the reply
  std::unordered_map<std::string, Json> stored_;
  std::deque<std::string> stored_order_;
  // the model's state: prev_ is the last prompt (the generator's snapshot), state_ adds its reply
  Prompt prev_, state_;
  bool valid_ = false;
  bool gone_ = false;  // the last reply ended as its client went away (stop): the client may lack its last tokens
  std::unordered_map<uint64_t, MediaMeta> meta_;  // preprocessed grids of recent media
  std::unique_ptr<VisionEncoder> vis_;
};

void Server::load_source(const std::string& src, bool raw_b64, Media& md) const {
  if (raw_b64) {
    md.bytes = base64_decode(src), md.ext = "bin";
  } else if (src.compare(0, 5, "data:") == 0) {
    const size_t c = src.find(',');
    if (c == std::string::npos) throw HttpError(400, "malformed data: URL");
    const std::string head = lower(src.substr(5, c - 5));
    if (head.size() < 7 || head.compare(head.size() - 7, 7, ";base64") != 0) throw HttpError(400, "data: URLs must be base64");
    md.ext = ext_of_mime(head.substr(0, head.find(';')));
    md.bytes = base64_decode(src.substr(c + 1));
  } else if (src.compare(0, 7, "http://") == 0 || src.compare(0, 8, "https://") == 0) {
    throw HttpError(400, "remote media URLs are not fetched: send the image or video as a data: URL");
  } else {
    if (!o_.allow_files) throw HttpError(400, "media from local paths needs the server option --allow-files");
    std::string path = src;
    if (path.compare(0, 8, "file:///") == 0) path = path.substr(8);
    else if (path.compare(0, 7, "file://") == 0) path = path.substr(7);
    std::ifstream f(path, std::ios::binary);
    if (!f) throw HttpError(400, "cannot open " + path);
    md.bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    const size_t dot = path.find_last_of('.');
    md.ext = dot == std::string::npos ? "bin" : path.substr(dot + 1);
  }
  if (md.bytes.empty()) throw HttpError(400, "empty media");
}

VisionImage Server::preprocess(const Media& md, int max_px, int min_px, long long vmax_px, double fps) const {
  static std::atomic<int> counter{0};
  char dir[MAX_PATH];
  GetTempPathA(MAX_PATH, dir);
  const std::string path = std::string(dir) + "xe_serve_" + std::to_string(GetCurrentProcessId()) + "_" +
                           std::to_string(counter++) + "." + md.ext;
  {
    std::ofstream f(path, std::ios::binary);
    f.write(md.bytes.data(), std::streamsize(md.bytes.size()));
    if (!f) throw std::runtime_error("cannot write " + path);
  }
  try {
    VisionImage im = md.video ? load_video(path, vmax_px, 4096, fps) : load_image(path, max_px, min_px);
    DeleteFileA(path.c_str());
    return im;
  } catch (const std::exception& e) {
    DeleteFileA(path.c_str());
    throw HttpError(400, std::string(md.video ? "cannot decode the video: " : "cannot decode the image: ") + e.what());
  }
}

bool Server::same_prefix(const Prompt& a, const Prompt& b, int n) const {
  if (int(a.ids.size()) < n || int(b.ids.size()) < n) return false;
  if (!std::equal(a.ids.begin(), a.ids.begin() + n, b.ids.begin())) return false;
  for (size_t k = 0; k < a.runs.size() && a.runs[k].start < n; ++k)
    if (k >= b.runs.size() || b.runs[k].start != a.runs[k].start || b.runs[k].key != a.runs[k].key) return false;
  for (size_t k = 0; k < b.runs.size() && b.runs[k].start < n; ++k)
    if (k >= a.runs.size()) return false;
  return true;
}

// The last reply as this server generated it. A client sends back its text, and the template
// tokenizes it anew: the tokens can differ (a reply cut mid-word, other merges) though the text is
// the same, and then the state could not go on. When the rendered history holds the reply's text
// right after the last prompt (but for white space at its end, or for the last tokens of a reply
// its client stopped), those tokens are put back. Returns the tokens put back (0: none).
int Server::splice_reply(std::vector<int>& ids) const {
  const std::vector<int>& st = state_.ids;
  const int S = int(st.size()), P0 = int(prev_.ids.size());
  int L = 0;
  while (L < S && L < int(ids.size()) && st[L] == ids[L]) ++L;
  if (L == S || L < P0) return 0;  // the same tokens already, or a change before the reply
  // the reply's text as the client got it: a reply cut inside a character ends in U+FFFD
  std::string a, b;
  for (int i = P0; i < S; ++i) a += tok_.decode_bytes(st[i]);
  a = utf8_clean(a);
  for (int i = P0; i < L; ++i) b += tok_.decode_bytes(st[i]);
  // the rendered tokens while their text stays a prefix of the reply's; past it only white space
  // may be left (the template strips a reply's ends: a reply cut after a newline)
  size_t j = size_t(L);
  while (j < ids.size() && b.size() < a.size()) {
    const int t = ids[j];
    if (t == tmpl_.image_pad || t == tmpl_.video_pad) return 0;
    const std::string piece = tok_.decode_bytes(t);
    if (a.compare(b.size(), piece.size(), piece) != 0) break;
    b += piece, ++j;
  }
  bool space = true;
  for (size_t i = b.size(); i < a.size(); ++i) space = space && (a[i] == ' ' || a[i] == '\n' || a[i] == '\t' || a[i] == '\r');
  if (!space) {
    // a reply stopped by its client: the last few tokens were made after the client stopped reading
    // and never reached it; they stay in the state (up to 16 tokens)
    if (!gone_) return 0;
    size_t miss = a.size() - b.size(), got = 0;
    int k = 0;
    while (got < miss && k < S - P0) got += tok_.decode_bytes(st[size_t(S - 1 - k++)]).size();
    if (k > 16) return 0;
  }
  ids.erase(ids.begin() + L, ids.begin() + std::ptrdiff_t(j));
  ids.insert(ids.begin() + L, st.begin() + L, st.end());
  return S - L;
}

void Server::handle(Job& j) {
  bool streaming = false;
  writer_.reset();
  auto fail = [&](int status, const char* what) {
    std::printf("[request failed: %s]\n", what);
    if (streaming && writer_) writer_->stream_error(status, what);
    else respond(j.s, status, error_json(status, what, j.api));
  };
  try {
    complete(j, streaming);
  } catch (const HttpError& e) {
    fail(e.status, e.what());
  } catch (const std::exception& e) {
    valid_ = false;
    fail(500, e.what());
  }
  writer_.reset();
  std::fflush(stdout);
}

void Server::complete(Job& j, bool& streaming) {
  if (!j.body.is_obj()) throw HttpError(400, "the request body must be a JSON object");
  Json conv;               // the Chat body of a Responses / Messages request
  Json resp_items;         // Responses: the conversation so far (stored one + this input)
  bool resp_store = false;
  if (j.api == Api::Responses) {
    std::string system;
    Json items;
    conv = responses_to_chat(j.body, items, system);
    resp_items = Json::array();
    if (const Json* pid = j.body.get("previous_response_id"); pid && !pid->is_null()) {
      if (!pid->is_str()) throw HttpError(400, "previous_response_id must be a string");
      auto it = stored_.find(pid->s);
      if (it == stored_.end()) throw HttpError(404, "previous response '" + pid->s + "' not found (responses are kept in memory, the last 64)");
      resp_items = it->second;
    }
    for (Json& m : items.a) resp_items.push(std::move(m));
    Json msgs = Json::array();
    if (!system.empty()) {
      Json m = Json::object();
      m.set("role", Json::str("system"));
      m.set("content", Json::str(system));
      msgs.push(std::move(m));
    }
    for (const Json& m : resp_items.a) msgs.push(m);
    conv.set("messages", std::move(msgs));
    const Json* st = j.body.get("store");
    resp_store = !(st && st->t == Json::Bool && !st->b);
  } else if (j.api == Api::Messages || j.api == Api::CountTokens) {
    conv = messages_to_chat(j.body);
  }
  const Json& b = j.api == Api::Chat ? j.body : conv;
  const Json* messages = b.get("messages");
  if (!messages || !messages->is_arr() || messages->a.empty()) throw HttpError(400, "messages: a non-empty list is required");
  auto field = [&](const char* k) -> const Json* {
    const Json* v = b.get(k);
    return v && !v->is_null() ? v : nullptr;
  };
  auto number = [&](const Json* v, const char* k, double lo, double hi) {
    if (v->t != Json::Number) throw HttpError(400, std::string(k) + " must be a number");
    const double x = v->num();
    if (!(x >= lo && x <= hi)) throw HttpError(400, std::string(k) + " is out of range");
    return x;
  };
  if (const Json* n = field("n"); n && number(n, "n", 1, 1e9) != 1) throw HttpError(400, "n > 1 is not supported");
  if (const Json* lp = field("logprobs"); lp && lp->t == Json::Bool && lp->b) throw HttpError(400, "logprobs are not supported");
  if (const Json* rf = field("response_format")) {
    const Json* t = rf->get("type");
    if (!t || !t->is_str() || t->s != "text") throw HttpError(400, "response_format: only {\"type\": \"text\"} is supported");
  }
  bool parallel = true;  // false: the reply ends before a second tool call
  if (const Json* pc = field("parallel_tool_calls")) {
    if (pc->t != Json::Bool) throw HttpError(400, "parallel_tool_calls must be a boolean");
    parallel = pc->b;
  }

  // reasoning effort: reasoning_effort (OpenAI's names mapped), then chat_template_kwargs
  std::string effort = o_.chat.effort;
  if (const Json* re = field("reasoning_effort")) {
    if (!re->is_str()) throw HttpError(400, "reasoning_effort must be a string");
    const std::string v = lower(re->s);
    if (v == "none" || v == "off") effort = "off";
    else if (v == "minimal" || v == "low") effort = "low";
    else if (v == "medium" || v == "high") effort = "high";
    else if (v == "xhigh") effort = "xhigh";
    else throw HttpError(400, "unsupported reasoning_effort '" + re->s + "'");
  }
  bool preserve = true;
  const Json* kw = field("chat_template_kwargs");
  if (kw && !kw->is_obj()) throw HttpError(400, "chat_template_kwargs must be an object");
  try {
    effort = resolve_effort(kw ? kw->get("enable_thinking") : nullptr, kw ? kw->get("reasoning_effort") : nullptr, effort);
  } catch (const TemplateError& e) {
    throw HttpError(400, e.what());
  }
  if (const Json* pt = kw ? kw->get("preserve_thinking") : nullptr; pt && !pt->is_null()) {
    if (pt->t != Json::Bool) throw HttpError(400, "preserve_thinking must be true, false or null");
    preserve = pt->b;
  }
  const bool thinking = effort != "off";

  // sampling: the model card's values for thinking / not, unless the request or the server sets them
  Sampling s;
  const ChatOptions& co = o_.chat;
  s.temp = co.temp >= 0 ? co.temp : thinking ? 1.0f : 0.7f;
  s.top_p = co.top_p >= 0 ? co.top_p : thinking ? 0.95f : 0.8f;
  s.top_k = co.top_k >= 0 ? co.top_k : 20;
  s.min_p = co.min_p >= 0 ? co.min_p : 0.f;
  s.presence = co.presence >= 0 ? co.presence : thinking ? 0.f : 1.5f;
  s.rep = co.rep >= 0 ? co.rep : 1.f;
  if (const Json* v = field("temperature")) s.temp = float(number(v, "temperature", 0, 100));
  if (const Json* v = field("top_p")) s.top_p = float(number(v, "top_p", 0, 1));
  if (const Json* v = field("top_k")) s.top_k = std::max(0, int(number(v, "top_k", -1, 1e9)));
  if (const Json* v = field("min_p")) s.min_p = float(number(v, "min_p", 0, 1));
  if (const Json* v = field("presence_penalty")) s.presence = float(number(v, "presence_penalty", -2, 2));
  if (const Json* v = field("frequency_penalty")) s.frequency = float(number(v, "frequency_penalty", -2, 2));
  if (const Json* v = field("repetition_penalty")) s.rep = float(number(v, "repetition_penalty", 0.01, 100));
  int limit = co.max_tokens > 0 ? co.max_tokens : 1 << 30;
  if (const Json* v = field("max_completion_tokens")) limit = int(number(v, "max_completion_tokens", 1, 1e9));
  else if (const Json* v2 = field("max_tokens")) limit = int(number(v2, "max_tokens", 1, 1e9));
  std::mt19937_64 rng;
  if (const Json* v = field("seed")) rng.seed(uint64_t(number(v, "seed", -9.3e18, 1.8e19)));
  // cache_prompt: true goes on from the conversation state the last request left (continues it,
  // or its prompt again); the default starts every request from an empty state, so its reply
  // depends on its prompt only (the reused state is computed in other pieces: not bit-identical).
  // The chat page sends true.
  bool cache = false;
  if (const Json* v = field("cache_prompt")) {
    if (v->t != Json::Bool) throw HttpError(400, "cache_prompt must be true or false");
    cache = v->b;
  }
  // cache_prefix: true (API requests sharing a long start, e.g. fixed instructions before other
  // data): starts from the longest kept state of the last cache_prefix prompt that this prompt
  // begins with; the rest of the state is dropped. Its own states, kept only while cache_prefix
  // requests follow each other (Generator::prefix_begin): no other request's tokens reach it.
  bool prefix = false;
  if (const Json* v = field("cache_prefix")) {
    if (v->t != Json::Bool) throw HttpError(400, "cache_prefix must be true or false");
    prefix = v->b;
  }
  if (cache && prefix) throw HttpError(400, "cache_prompt and cache_prefix cannot both be true");
  else rng.seed(co.seed ? co.seed + uint64_t(served) : std::random_device{}() ^ uint64_t(clk::now().time_since_epoch().count()));
  std::vector<std::string> stops;
  if (const Json* v = field("stop")) {
    if (v->is_str()) stops.push_back(v->s);
    else if (v->is_arr())
      for (const Json& x : v->a) {
        if (!x.is_str()) throw HttpError(400, "stop must be a string or a list of strings");
        if (!x.s.empty()) stops.push_back(x.s);
      }
    else throw HttpError(400, "stop must be a string or a list of strings");
  }
  const Json* sv = field("stream");
  const bool stream = sv && sv->t == Json::Bool && sv->b;
  const Json* so = field("stream_options");
  const bool usage_chunk = stream && so && so->get("include_usage") && so->get("include_usage")->t == Json::Bool &&
                           so->get("include_usage")->b;

  // tools; tool_choice "none" leaves them out of the prompt
  const Json* tools = field("tools");
  if (const Json* tc = field("tool_choice")) {
    if (tc->is_str() && tc->s == "none") tools = nullptr;
    else if (!(tc->is_str() && tc->s == "auto")) throw HttpError(400, "tool_choice: only \"auto\" and \"none\" are supported");
  }
  std::vector<Json> tools_norm;
  try {
    tools_norm = ChatTemplate::normalize_tools(tools);
  } catch (const TemplateError& e) {
    throw HttpError(400, e.what());
  }

  // media options (mm_processor_kwargs: max_pixels / min_pixels for images, fps / video_max_pixels for videos)
  int max_px = co.image_max_pixels, min_px = 65536;
  long long vmax_px = co.video_max_pixels;
  double fps = co.video_fps;
  if (const Json* mk = field("mm_processor_kwargs")) {
    if (const Json* v = mk->get("max_pixels")) max_px = int(number(v, "max_pixels", 4096, 1e9));
    if (const Json* v = mk->get("min_pixels")) min_px = int(number(v, "min_pixels", 1024, 1e9));
    if (const Json* v = mk->get("fps")) fps = number(v, "fps", 0.01, 120);
    if (const Json* v = mk->get("video_max_pixels")) vmax_px = (long long)number(v, "video_max_pixels", 4096, 1e12);
  }

  // ---- render
  const auto t_req = clk::now();
  std::vector<Media> media;
  std::vector<Run> entries;
  auto expand = [&](int, const MediaRef& r, std::vector<int>& out) {
    Media md;
    md.video = r.video;
    const Json& p = *r.part;
    const std::string type = p.get("type")->s;
    std::string src;
    bool raw_b64 = false;
    if (type == "image_url" || type == "video_url") {
      const Json* u = p.get(type);
      if (u && u->is_obj()) u = u->get("url");
      if (u && u->is_str()) src = u->s;
    } else {
      for (const char* k : r.video ? std::vector<const char*>{"video", "url", "path"} : std::vector<const char*>{"image", "url", "path", "base64"})
        if (const Json* v = p.get(k); v && v->is_str()) {
          src = v->s, raw_b64 = std::strcmp(k, "base64") == 0;
          break;
        }
    }
    if (src.empty()) throw HttpError(400, "a " + type + " part without a URL");
    load_source(src, raw_b64, md);
    char opt[96];
    std::snprintf(opt, sizeof opt, "%d|%d|%d|%lld|%.4f", int(md.video), max_px, min_px, vmax_px, fps);
    md.key = fnv(opt, fnv(md.bytes));
    if (auto it = meta_.find(md.key); it != meta_.end()) {
      md.gh = it->second.gh, md.gw = it->second.gw, md.ts = it->second.ts;
    } else {
      md.img = std::make_unique<VisionImage>(preprocess(md, max_px, min_px, vmax_px, fps));
      md.gh = md.img->gh, md.gw = md.img->gw, md.ts = md.img->timestamps;
      if (meta_.size() > 256) meta_.clear();
      meta_[md.key] = {md.gh, md.gw, md.ts};
    }
    const size_t T = size_t(md.gh / 2) * size_t(md.gw / 2);
    const int mi = int(media.size());
    if (!md.video) {
      out.insert(out.end(), T, tmpl_.image_pad);
      entries.push_back({0, mi, 0, md.key});
    } else {  // the processor's replacement of the one <|video_pad|> (processing_qwen4 replace_video_token)
      for (size_t k = 0; k < md.ts.size(); ++k) {
        char b[48];
        std::snprintf(b, sizeof b, "<%.1f seconds>", md.ts[k]);
        const auto v = tok_.encode(b);
        out.insert(out.end(), v.begin(), v.end());
        out.push_back(tmpl_.vision_start);
        out.insert(out.end(), T, tmpl_.video_pad);
        out.push_back(tmpl_.vision_end);
        entries.push_back({0, mi, int(k), md.key * 1000003u + k});
      }
    }
    media.push_back(std::move(md));
  };
  Prompt pr;
  try {
    ChatTemplate::Options to;
    to.effort = effort, to.preserve_thinking = preserve;
    pr.ids = tmpl_.render(*messages, tools_norm.empty() ? nullptr : tools, to, expand);
  } catch (const TemplateError& e) {
    throw HttpError(400, e.what());
  }
  const int spliced = valid_ && cache ? splice_reply(pr.ids) : 0;
  for (size_t i = 0, k = 0; i < pr.ids.size(); ++i) {  // the runs of pads, in order
    const int t = pr.ids[i];
    if ((t == tmpl_.image_pad || t == tmpl_.video_pad) && (i == 0 || pr.ids[i - 1] != t)) {
      if (k >= entries.size()) throw std::logic_error("server: pad runs do not match the media");
      Run r = entries[k++];
      r.start = int(i);
      pr.runs.push_back(r);
    }
  }
  const int P = int(pr.ids.size());
  if (j.api == Api::CountTokens) {
    Json r = Json::object();
    r.set("input_tokens", Json::integer(P));
    respond(j.s, 200, r.dump());
    return;
  }
  if (P + 2 > m_.max_ctx())
    throw HttpError(400, "the prompt is " + std::to_string(P) + " tokens; the context holds " + std::to_string(m_.max_ctx()) +
                             " (server option --max-ctx)");

  // ---- the state: continue it, go back to the end of the last prompt, or start over
  int reuse = 0;
  bool restored = false;
  const char* how = cache ? "new" : prefix ? "new, cache_prefix: media" : "new, cache_prompt off";
  char how_b[96];
  if (prefix && pr.runs.empty()) {
    std::vector<int> starts;  // message starts
    for (int i = 1; i < P; ++i)
      if (pr.ids[size_t(i)] == tmpl_.im_start) starts.push_back(i);
    reuse = gen_.prefix_begin(pr.ids, starts);
    restored = reuse > 0;
    std::snprintf(how_b, sizeof how_b, "cache_prefix, %d shared with the last", gen_.prefix_shared());
    how = how_b;
  } else if (valid_ && cache) {
    const int S = int(state_.ids.size());
    if (P > S && same_prefix(state_, pr, S)) {  // (MTP: the last fed token's entry waits for pr.ids[S], Generator)
      reuse = S, how = "continued";
    } else if (gen_.has_snapshot() && P >= gen_.snapshot_pos() && same_prefix(prev_, pr, gen_.snapshot_pos())) {
      reuse = gen_.snapshot_pos(), restored = true, how = P == reuse ? "same prompt" : "after the last prompt";
    }
  }
  valid_ = false;  // until the reply is done
  if (prefix && pr.runs.empty()) {
  } else if (restored) gen_.restore();
  else if (!reuse) m_.reset(), gen_.forget();

  // ---- open the reply writer before vision/prefill so streaming clients receive live stage comments
  // and 15 s SSE keep-alive pings (prevents 100 s proxy/Cloudflare idle timeouts on long media/prefill)
  SOCKET sock = j.s;
  std::mutex send_mu;
  auto send_safe = [sock, &send_mu](const std::string& d) {
    std::lock_guard<std::mutex> lk(send_mu);
    return send_all(sock, d);
  };
  WriterEnv we;
  we.stream = stream, we.usage_chunk = usage_chunk;
  we.model = o_.model_name, we.fingerprint = fingerprint_;
  we.request = &j.body;
  we.stream_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n" + cors_headers() +
                   "Connection: close\r\n\r\n";
  we.send = send_safe;
  we.respond = [sock](int status, const std::string& body) { respond(sock, status, body); };
  we.rng = &ids_rng_;
  writer_ = make_writer(j.api, std::move(we));
  ReplyWriter& w = *writer_;
  const std::string id = w.id();
  {
    ReplyStart rs;
    rs.prompt_tokens = P, rs.cached_tokens = reuse, rs.temperature = s.temp, rs.top_p = s.top_p, rs.effort = effort;
    w.begin(rs);
    streaming = stream;
  }

  struct KeepAlive {
    std::mutex mu;
    std::condition_variable cv;
    bool stopped = false;
    std::thread th;
    void start(std::function<bool(const std::string&)> send) {
      th = std::thread([this, send = std::move(send)] {
        std::unique_lock<std::mutex> lk(mu);
        while (!cv.wait_for(lk, std::chrono::seconds(15), [this] { return stopped; })) {
          lk.unlock();
          if (!send(": ping\n\n")) {
            lk.lock();
            break;
          }
          lk.lock();
        }
      });
    }
    void stop() {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (stopped) return;
        stopped = true;
      }
      cv.notify_all();
      if (th.joinable()) th.join();
    }
    ~KeepAlive() { stop(); }
  } keepalive;
  if (stream) keepalive.start(send_safe);

  // encode the media whose pads are still to be fed, queue their rows
  int encoded = 0;
  double t_enc = 0;
  std::vector<std::vector<float>> emb(media.size());
  for (const Run& r : pr.runs) {
    if (r.start < reuse || !emb[size_t(r.media)].empty()) continue;
    Media& md = media[size_t(r.media)];
    if (stream) send_safe(md.video ? ": status encoding_video\n\n" : ": status encoding_image\n\n");
    const auto t0 = clk::now();
    if (!md.img) md.img = std::make_unique<VisionImage>(preprocess(md, max_px, min_px, vmax_px, fps));
    if (!vis_) vis_ = std::make_unique<VisionEncoder>(o_.chat.myllm);
    emb[size_t(r.media)] = vis_->encode(*md.img);
    md.img.reset();
    ++encoded, t_enc += secs(t0);
  }
  if (!o_.chat.vision_keep) vis_.reset();
  const size_t H = size_t(m_.hidden());
  for (const Run& r : pr.runs) {
    if (r.start < reuse) continue;
    const Media& md = media[size_t(r.media)];
    const size_t T = size_t(md.gh / 2) * size_t(md.gw / 2);
    const auto& e = emb[size_t(r.media)];
    m_.queue_image(std::vector<float>(e.begin() + ptrdiff_t(size_t(r.pair) * T * H), e.begin() + ptrdiff_t(size_t(r.pair + 1) * T * H)),
                   md.gh / 2, md.gw / 2);
  }
  media.clear();
  emb.clear();
  if (stream && P > reuse) send_safe(": status prefill 0/" + std::to_string(P - reuse) + "\n\n");

  // the reply's parts as parse_assistant_response_ids splits them: reasoning up to </think>, content
  // up to the first <tool_call>, then the calls (text between them is dropped)
  enum Phase { Think, Content, InCall, Between } phase = thinking ? Think : Content;
  int reasoning_tokens = 0;
  std::string rpend, cpend, call;
  std::string reasoning, content;  // complete UTF-8 so far
  size_t c_sent = 0;               // content given out (stop strings hold some back)
  bool stopped_by_string = false;
  std::string stop_str;  // the stop string that ended the reply
  std::vector<ReplyCall> calls;
  size_t max_stop = 0;
  for (const auto& x : stops) max_stop = std::max(max_stop, x.size());
  auto complete_len = [](const std::string& s) {  // the bytes that end on a whole UTF-8 character
    const size_t n = s.size();
    for (size_t k = 1; k <= 3 && k <= n; ++k) {
      const unsigned char c = static_cast<unsigned char>(s[n - k]);
      if ((c & 0xC0) == 0x80) continue;
      const size_t need = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
      return need > k ? n - k : n;
    }
    return n;
  };
  auto take = [&](std::string& pend, bool all) {
    const size_t n = all ? pend.size() : complete_len(pend);
    std::string t = utf8_clean(pend.substr(0, n));
    pend.erase(0, n);
    return t;
  };
  auto out_reasoning = [&](const std::string& t) {
    if (t.empty()) return;
    reasoning += t;
    if (stream) w.reasoning(t);
  };
  auto out_content = [&](bool final) {  // give out content up to a stop string / the held-back tail
    size_t upto = content.size();
    if (!stops.empty()) {
      const size_t from = c_sent > max_stop ? c_sent - max_stop : 0;
      size_t hit = std::string::npos;
      for (const auto& x : stops)
        if (const size_t at = content.find(x, from); at < hit) hit = at, stop_str = x;
      if (hit != std::string::npos) {
        content.resize(hit), upto = hit, stopped_by_string = true;
      } else if (!final) {
        upto = content.size() > max_stop - 1 ? content.size() - (max_stop - 1) : 0;
        while (upto > c_sent && (static_cast<unsigned char>(content[upto]) & 0xC0) == 0x80) --upto;
      }
    }
    if (upto > c_sent && stream) w.content(content.substr(c_sent, upto - c_sent));
    c_sent = std::max(c_sent, upto);
  };
  auto out_call = [&]() {
    ReplyCall c;
    if (!parse_tool_call(utf8_clean(call), tools_norm, c.name, c.args)) {
      std::printf("[dropped a malformed tool call: %s]\n", utf8_clean(call).c_str());
      return;
    }
    c.id = w.call_id();
    if (stream) w.call(c);
    calls.push_back(std::move(c));
  };
  auto on_token = [&](int t) {
    keepalive.stop();
    const std::string bytes = tok_.decode_bytes(t);
    if (phase == Think) ++reasoning_tokens;  // up to and with </think>
    switch (phase) {
      case Think:
        if (t == tmpl_.think_end) {
          out_reasoning(take(rpend, true));
          phase = Content;
        } else {
          rpend += bytes;
          out_reasoning(take(rpend, false));
        }
        break;
      case Content:
        if (t == tmpl_.tool_call) {
          content += take(cpend, true);
          out_content(true);
          if (stopped_by_string) return false;
          phase = InCall, call.clear();
        } else {
          cpend += bytes;
          content += take(cpend, false);
          out_content(false);
          if (stopped_by_string) return false;
        }
        break;
      case InCall:
        if (t == tmpl_.tool_call_end) out_call(), phase = Between;
        else call += bytes;
        break;
      case Between:
        if (t == tmpl_.tool_call) {
          if (!parallel && !calls.empty()) return false;  // one call only: not fed, the reply ends
          phase = InCall, call.clear();
        }
        break;
    }
    return !w.gone;
  };
  auto last_check = clk::now();
  auto cancel = [&]() {
    if (w.gone) return true;
    if (secs(last_check) > 0.25) {
      last_check = clk::now();
      if (peer_gone(j.s)) w.gone = true;
    }
    return w.gone;
  };
  const auto t_gen = clk::now();
  std::vector<int> in(pr.ids.begin() + reuse, pr.ids.end());
  const GenStats st = gen_.run(in, restored, s, rng, limit, on_token, cancel, [&](int done, int total) {
    if (stream) send_safe(": status prefill " + std::to_string(done) + "/" + std::to_string(total) + "\n\n");
    std::printf("\r[prompt %d/%d tokens, %.0f s]", done, total, secs(t_gen));
    if (done == total) std::printf("\n");
    std::fflush(stdout);
  });
  keepalive.stop();
  out_reasoning(take(rpend, true));
  if (phase == Content) {
    content += take(cpend, true);
    out_content(true);
  }
  prev_ = pr;
  state_ = pr;
  state_.ids.insert(state_.ids.end(), gen_.fed.begin(), gen_.fed.end());
  valid_ = true;
  ++served;

  const char* finish = !calls.empty() ? "tool_calls" : (st.stop_token || stopped_by_string) ? "stop" : "length";
  ReplyResult rr;
  rr.reasoning = reasoning, rr.content = content, rr.calls = calls, rr.finish = finish;
  rr.stop_string = stopped_by_string ? stop_str : "";
  rr.completion_tokens = st.emitted, rr.reasoning_tokens = reasoning_tokens;
  w.end(rr);
  const bool gone = w.gone;
  gone_ = gone;
  if (resp_store) {  // Responses: the conversation with this reply, for previous_response_id
    resp_items.push(assistant_message(reasoning, content, calls));
    stored_[id] = std::move(resp_items);
    stored_order_.push_back(id);
    while (stored_order_.size() > 64) stored_.erase(stored_order_.front()), stored_order_.pop_front();
  }
  std::printf("[%s: %d prompt tokens (%d reused, %s%s)%s, first token %.2f s | %d tokens, %.2f tok/s",
              id.c_str(), P, reuse, how, spliced ? ", the last reply's tokens kept" : "",
              encoded ? (", " + std::to_string(encoded) + " media encoded in " + std::to_string(int(t_enc * 1000)) + " ms").c_str() : "",
              st.ttft, st.emitted, st.decode_s > 0 ? st.emitted / st.decode_s : 0.0);
  if (o_.chat.mtp && st.passes + st.plain)
    std::printf(", MTP %.2f drafts accepted/pass, %d%% steps without a draft", st.passes ? double(st.accepted) / st.passes : 0.0,
                100 * st.plain / (st.passes + st.plain));
  std::printf(" | %s%s%s, %.1f s]\n", finish, calls.empty() ? "" : (" x" + std::to_string(calls.size())).c_str(),
              gone ? ", client gone" : "", secs(t_req));
}

// ---------------------------------------------------------------- connections and the queue

struct Queue {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Job>> q;
  bool busy = false;
};

void serve_connection(SOCKET s, const ServerOptions& o, Queue& Q, int max_ctx) {
  DWORD to = 120000;  // ms, reading the request
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&to), sizeof to);
  auto job = std::make_shared<Job>();
  job->s = s;
  Api eapi = Api::Chat;  // the shape of errors here
  try {
    if (!read_request(s, job->req)) {
      closesocket(s);
      return;
    }
    Request& r = job->req;
    std::string path = r.path.substr(0, r.path.find('?'));
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    bool post_api = true;
    if (path == "/v1/chat/completions") job->api = Api::Chat;
    else if (path == "/v1/responses") job->api = Api::Responses;
    else if (path == "/v1/messages") job->api = Api::Messages;
    else if (path == "/v1/messages/count_tokens") job->api = Api::CountTokens;
    else post_api = false;
    // Anthropic clients: their error and model list shapes
    const bool anthropic = job->api == Api::Messages || job->api == Api::CountTokens || !r.header("anthropic-version").empty();
    eapi = anthropic ? Api::Messages : Api::Chat;
    const bool key_ok = o.api_key.empty() || r.header("authorization") == "Bearer " + o.api_key || r.header("x-api-key") == o.api_key;
    if (r.method == "OPTIONS") {
      if (o.cors.empty()) throw HttpError(405, "CORS is off (triskelor --cors)");
      respond(s, 204, "", "text/plain",
              "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
              "Access-Control-Allow-Headers: Authorization, Content-Type, X-Api-Key, Anthropic-Version, Anthropic-Beta\r\n"
              "Access-Control-Max-Age: 86400\r\n");
    } else if (r.method == "GET" && (path == "/" || path == "/chat")) {  // the chat page (chat_page.h)
      respond(s, 200, chat_page_html(), "text/html; charset=utf-8");
    } else if (path == "/health") {
      respond(s, 200, "{\"status\":\"ok\"}");
    } else if (path.compare(0, 4, "/v1/") != 0 && path != "/v1") {
      throw HttpError(404, "unknown path " + path);
    } else if (!key_ok) {
      throw HttpError(401, "missing or wrong API key");
    } else if (path == "/v1/models") {
      Json list = Json::object(), data = Json::array(), m = Json::object();
      if (anthropic) {
        char when[32];
        const std::time_t now = std::time(nullptr);
        std::tm tm{};
        gmtime_s(&tm, &now);
        std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%SZ", &tm);
        m.set("type", Json::str("model"));
        m.set("id", Json::str(o.model_name));
        m.set("display_name", Json::str(o.model_name));
        m.set("created_at", Json::str(when));
        data.push(std::move(m));
        list.set("data", std::move(data));
        list.set("has_more", Json::boolean(false));
        list.set("first_id", Json::str(o.model_name));
        list.set("last_id", Json::str(o.model_name));
      } else {
        m.set("id", Json::str(o.model_name));
        m.set("object", Json::str("model"));
        m.set("created", Json::integer((long long)std::time(nullptr)));
        m.set("owned_by", Json::str("local"));
        m.set("max_model_len", Json::integer(max_ctx));
        data.push(std::move(m));
        list.set("object", Json::str("list"));
        list.set("data", std::move(data));
      }
      respond(s, 200, list.dump());
    } else if (post_api) {
      if (r.method != "POST") throw HttpError(405, "use POST");
      try {
        job->body = Json::parse(r.body);
      } catch (const std::exception& e) {
        throw HttpError(400, std::string("invalid JSON body: ") + e.what());
      }
      r.body.clear();
      r.body.shrink_to_fit();
      {
        std::lock_guard<std::mutex> l(Q.mu);
        if (int(Q.q.size()) >= o.max_queue) throw HttpError(503, "the queue is full (" + std::to_string(o.max_queue) + " waiting)");
        Q.q.push_back(job);
      }
      Q.cv.notify_all();
      std::unique_lock<std::mutex> l(job->mu);
      job->cv.wait(l, [&] { return job->done; });
    } else {
      throw HttpError(404, "unknown path " + path);
    }
  } catch (const HttpError& e) {
    respond(s, e.status, error_json(e.status, e.what(), eapi));
  } catch (const std::exception& e) {
    respond(s, 500, error_json(500, e.what(), eapi));
  }
  shutdown(s, SD_SEND);
  closesocket(s);
}

}  // namespace

int run_server(Qwen4Model& model, const ServerOptions& o) {
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
  const auto t0 = clk::now();
  g_cors = o.cors;
  Server srv(model, o);
  addrinfo hints{}, *ai = nullptr;
  hints.ai_family = AF_UNSPEC, hints.ai_socktype = SOCK_STREAM, hints.ai_flags = AI_PASSIVE;
  if (getaddrinfo(o.host.c_str(), std::to_string(o.port).c_str(), &hints, &ai) != 0 || !ai)
    throw std::runtime_error("cannot resolve " + o.host);
  SOCKET ls = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
  if (ls == INVALID_SOCKET) throw std::runtime_error("socket() failed");
  BOOL excl = TRUE;  // no other process on the same port
  setsockopt(ls, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&excl), sizeof excl);
  if (bind(ls, ai->ai_addr, int(ai->ai_addrlen)) != 0 || listen(ls, SOMAXCONN) != 0) {
    freeaddrinfo(ai);
    throw std::runtime_error("cannot listen on " + o.host + ":" + std::to_string(o.port) + " (in use?)");
  }
  freeaddrinfo(ai);
  std::printf("serving %s on http://%s:%d/v1 (context %d, KV %.2f GB, effort %s%s%s); queue up to %d; Ctrl+C stops\n",
              o.model_name.c_str(), o.host.c_str(), o.port, model.max_ctx(), double(model.kv_bytes()) / (1 << 30),
              o.chat.effort.c_str(), o.chat.mtp ? ", MTP" : "", o.api_key.empty() ? "" : ", API key required", o.max_queue);
  std::printf("tokenizer loaded in %.2f s\n", secs(t0));
  if (o.host != "127.0.0.1" && o.host != "localhost" && o.host != "::1" && o.api_key.empty())
    std::printf("warning: listening beyond this machine without --api-key\n");
  std::fflush(stdout);

  Queue Q;
  std::thread acceptor([&] {
    for (;;) {
      SOCKET c = accept(ls, nullptr, nullptr);
      if (c == INVALID_SOCKET) continue;
      std::thread(serve_connection, c, std::cref(o), std::ref(Q), model.max_ctx()).detach();
    }
  });
  acceptor.detach();
  for (;;) {  // the model's thread: one request at a time, in arrival order
    std::shared_ptr<Job> job;
    {
      std::unique_lock<std::mutex> l(Q.mu);
      Q.cv.wait(l, [&] { return !Q.q.empty(); });
      job = Q.q.front();
      Q.q.pop_front();
      if (!Q.q.empty()) std::printf("[%zu more waiting]\n", Q.q.size());
    }
    srv.handle(*job);
    {
      std::lock_guard<std::mutex> l(job->mu);
      job->done = true;
    }
    job->cv.notify_all();
  }
}

}  // namespace xe
