#include "tokenizer.h"

#include "json.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace xe {

namespace {
#include "unicode_tables.inc"

template <size_t N>
bool in(const uint32_t (&t)[N][2], uint32_t c) {
  size_t lo = 0, hi = N;
  while (lo < hi) {
    const size_t m = (lo + hi) / 2;
    if (c < t[m][0]) hi = m;
    else if (c > t[m][1]) lo = m + 1;
    else return true;
  }
  return false;
}
bool isL(uint32_t c) { return in(kUniL, c); }
bool isM(uint32_t c) { return in(kUniM, c); }
bool isN(uint32_t c) { return in(kUniN, c); }
bool isS(uint32_t c) { return in(kUniS, c); }
bool isNL(uint32_t c) { return c == '\r' || c == '\n'; }

// decoded text: code points with their byte offsets
struct Cps {
  std::vector<uint32_t> c;
  std::vector<size_t> off;  // off[i] = byte offset of c[i]; off[n] = size
};

Cps decode_utf8(const std::string& s) {
  Cps r;
  size_t i = 0;
  while (i < s.size()) {
    const unsigned char b = s[i];
    uint32_t cp;
    int n;
    if (b < 0x80) cp = b, n = 1;
    else if ((b >> 5) == 6) cp = b & 0x1F, n = 2;
    else if ((b >> 4) == 14) cp = b & 0x0F, n = 3;
    else if ((b >> 3) == 30) cp = b & 0x07, n = 4;
    else cp = 0xFFFD, n = 1;
    bool ok = i + n <= s.size();
    for (int k = 1; ok && k < n; ++k) {
      const unsigned char x = s[i + k];
      if ((x >> 6) != 2) ok = false;
      else cp = (cp << 6) | (x & 0x3F);
    }
    if (!ok) cp = 0xFFFD, n = 1;  // invalid byte: one "character" (its byte still goes to BPE)
    r.c.push_back(cp);
    r.off.push_back(i);
    i += n;
  }
  r.off.push_back(s.size());
  return r;
}

void put_utf8(std::string& o, uint32_t cp) {
  if (cp < 0x80) o += char(cp);
  else if (cp < 0x800) o += char(0xC0 | (cp >> 6)), o += char(0x80 | (cp & 0x3F));
  else if (cp < 0x10000)
    o += char(0xE0 | (cp >> 12)), o += char(0x80 | ((cp >> 6) & 0x3F)), o += char(0x80 | (cp & 0x3F));
  else
    o += char(0xF0 | (cp >> 18)), o += char(0x80 | ((cp >> 12) & 0x3F)), o += char(0x80 | ((cp >> 6) & 0x3F)),
        o += char(0x80 | (cp & 0x3F));
}

// end of the piece starting at i (leftmost-first alternation, as the regex engine does)
size_t match(const std::vector<uint32_t>& c, size_t i) {
  const size_t n = c.size();
  auto lower = [](uint32_t x) { return x >= 'A' && x <= 'Z' ? x + 32 : x; };
  // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (c[i] == '\'' && i + 1 < n) {
    const uint32_t a = lower(c[i + 1]);
    if (i + 2 < n) {
      const uint32_t b = lower(c[i + 2]);
      if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
  }
  // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
  {
    auto lm = [&](size_t j) { return j < n && (isL(c[j]) || isM(c[j])); };
    size_t j = i;
    if (!isNL(c[j]) && !isL(c[j]) && !isN(c[j]) && lm(j + 1)) ++j;  // the optional prefix, if letters follow
    if (lm(j)) {
      while (lm(j)) ++j;
      return j;
    }
  }
  // 3. \p{N}
  if (isN(c[i])) return i + 1;
  // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
  {
    auto other = [&](size_t j) { return j < n && !isS(c[j]) && !isL(c[j]) && !isM(c[j]) && !isN(c[j]); };
    size_t j = i;
    if (c[j] == ' ' && other(j + 1)) ++j;
    if (other(j)) {
      while (other(j)) ++j;
      while (j < n && isNL(c[j])) ++j;
      return j;
    }
  }
  if (isS(c[i])) {
    size_t e = i;
    while (e < n && isS(c[e])) ++e;  // the whitespace run [i, e)
    // 5. \s*[\r\n]+ : up to the last newline of the run, then the newlines after it
    size_t last = SIZE_MAX;
    for (size_t j = i; j < e; ++j)
      if (isNL(c[j])) last = j;
    if (last != SIZE_MAX) return last + 1;
    // 6. \s+(?!\S): the whole run at the end of the text, else all but its last char
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    // 7. \s+
    return e;
  }
  return i + 1;  // not reached for valid input (every char is in some branch)
}
}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const json::Value j = json::parse(ss.str());
  const auto& m = j["model"];
  if (m["type"].as_str() != "BPE") throw std::runtime_error("tokenizer: not BPE");
  int maxid = 0;
  for (const auto& [k, v] : m["vocab"].o) maxid = std::max(maxid, int(v.as_int()));
  for (const auto& a : j["added_tokens"].a) maxid = std::max(maxid, int(a["id"].as_int()));
  id_to_tok_.resize(size_t(maxid) + 1);
  special_.assign(size_t(maxid) + 1, 0);
  tok_to_id_.reserve(m["vocab"].o.size() * 2);
  for (const auto& [k, v] : m["vocab"].o) tok_to_id_[k] = int(v.as_int()), id_to_tok_[size_t(v.as_int())] = k;
  for (const auto& a : j["added_tokens"].a) {
    const int id = int(a["id"].as_int());
    id_to_tok_[size_t(id)] = a["content"].as_str();
    added_[a["content"].as_str()] = id;
    special_[size_t(id)] = 1;
  }
  const auto& merges = m["merges"].a;
  merge_rank_.reserve(merges.size() * 2);
  for (size_t r = 0; r < merges.size(); ++r) {
    const auto& e = merges[r];
    merge_rank_[e.kind == json::Value::Arr ? e[0].as_str() + " " + e[1].as_str() : e.as_str()] = int(r);
  }
  // GPT-2 bytes_to_unicode
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    const uint32_t cp = printable ? uint32_t(b) : uint32_t(256 + extra++);
    put_utf8(byte_char_[b], cp);
    char_byte_[cp] = uint8_t(b);
  }
}

Tokenizer::~Tokenizer() = default;

int Tokenizer::special(const std::string& text) const {
  const auto it = added_.find(text);
  return it == added_.end() ? -1 : it->second;
}

bool Tokenizer::is_special(int id) const { return id >= 0 && size_t(id) < special_.size() && special_[size_t(id)]; }

std::vector<std::pair<size_t, size_t>> Tokenizer::split(const std::string& utf8) const {
  const Cps cp = decode_utf8(utf8);
  std::vector<std::pair<size_t, size_t>> r;
  for (size_t i = 0; i < cp.c.size();) {
    const size_t e = match(cp.c, i);
    r.push_back({cp.off[i], cp.off[e]});
    i = e;
  }
  return r;
}

void Tokenizer::bpe(const std::string& piece, std::vector<int>& out) const {
  if (const auto it = tok_to_id_.find(piece); it != tok_to_id_.end()) {  // ignore_merges
    out.push_back(it->second);
    return;
  }
  if (const auto it = cache_.find(piece); it != cache_.end()) {
    out.insert(out.end(), it->second.begin(), it->second.end());
    return;
  }
  // symbols: the piece's characters
  std::vector<std::string> sym;
  for (size_t i = 0; i < piece.size();) {
    const unsigned char b = piece[i];
    const size_t n = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : 4;
    sym.push_back(piece.substr(i, n));
    i += n;
  }
  while (sym.size() > 1) {
    int best = INT_MAX;
    size_t at = 0;
    for (size_t i = 0; i + 1 < sym.size(); ++i) {
      const auto it = merge_rank_.find(sym[i] + " " + sym[i + 1]);
      if (it != merge_rank_.end() && it->second < best) best = it->second, at = i;
    }
    if (best == INT_MAX) break;
    // merge every occurrence of the pair, left to right
    const std::string a = sym[at], b = sym[at + 1];
    std::vector<std::string> nx;
    for (size_t i = 0; i < sym.size(); ++i) {
      if (i + 1 < sym.size() && sym[i] == a && sym[i + 1] == b) nx.push_back(a + b), ++i;
      else nx.push_back(sym[i]);
    }
    sym.swap(nx);
  }
  std::vector<int> ids;
  for (const auto& s : sym) {
    const auto it = tok_to_id_.find(s);
    if (it == tok_to_id_.end()) throw std::runtime_error("tokenizer: symbol not in vocab");
    ids.push_back(it->second);
  }
  out.insert(out.end(), ids.begin(), ids.end());
  if (cache_.size() < 200000) cache_.emplace(piece, std::move(ids));
}

std::vector<int> Tokenizer::encode(const std::string& utf8) const {
  std::vector<int> out;
  for (const auto& [a, b] : split(utf8)) {
    std::string mapped;
    for (size_t i = a; i < b; ++i) mapped += byte_char_[uint8_t(utf8[i])];
    bpe(mapped, out);
  }
  return out;
}

std::string Tokenizer::decode_bytes(int id) const {
  if (id < 0 || size_t(id) >= id_to_tok_.size()) return {};
  const std::string& t = id_to_tok_[size_t(id)];
  if (special_[size_t(id)]) return t;
  std::string r;
  const Cps cp = decode_utf8(t);
  for (uint32_t c : cp.c) {
    const auto it = char_byte_.find(c);
    if (it != char_byte_.end()) r += char(it->second);
  }
  return r;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
  std::string r;
  for (int id : ids) r += decode_bytes(id);
  return r;
}

}  // namespace xe
