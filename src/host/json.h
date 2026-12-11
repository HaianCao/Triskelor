// json.h - minimal JSON reader for header.json (objects, arrays, strings, numbers, bools, null).
// Integers are kept exactly as int64 (the n-gram multipliers need all 64 bits).
#pragma once
#include <cctype>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe::json {

struct Value {
  enum Kind { Null, Bool, Int, Num, Str, Arr, Obj } kind = Null;
  bool b = false;
  int64_t i = 0;
  double d = 0;
  std::string s;
  std::vector<Value> a;
  std::map<std::string, Value> o;

  bool has(const std::string& k) const { return kind == Obj && o.count(k); }
  const Value& operator[](const std::string& k) const {
    auto it = o.find(k);
    if (kind != Obj || it == o.end()) throw std::runtime_error("json: missing key '" + k + "'");
    return it->second;
  }
  const Value& operator[](size_t idx) const { return a.at(idx); }
  size_t size() const { return kind == Arr ? a.size() : o.size(); }
  int64_t as_int() const { return kind == Int ? i : kind == Num ? int64_t(d) : kind == Bool ? b : throw std::runtime_error("json: not a number"); }
  double as_num() const { return kind == Num ? d : kind == Int ? double(i) : throw std::runtime_error("json: not a number"); }
  bool as_bool() const { return kind == Bool ? b : as_int() != 0; }
  const std::string& as_str() const {
    if (kind != Str) throw std::runtime_error("json: not a string");
    return s;
  }
  int get_int(const std::string& k, int def) const { return has(k) && (*this)[k].kind != Null ? int((*this)[k].as_int()) : def; }
  double get_num(const std::string& k, double def) const { return has(k) && (*this)[k].kind != Null ? (*this)[k].as_num() : def; }
};

class Parser {
 public:
  explicit Parser(const std::string& t) : t_(t) {}
  Value parse() {
    Value v = value();
    ws();
    if (p_ != t_.size()) fail("trailing data");
    return v;
  }

 private:
  [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m + " at " + std::to_string(p_)); }
  void ws() {
    while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\n' || t_[p_] == '\r' || t_[p_] == '\t')) ++p_;
  }
  bool lit(const char* w) {
    size_t n = std::char_traits<char>::length(w);
    if (t_.compare(p_, n, w) == 0) return p_ += n, true;
    return false;
  }
  Value value() {
    ws();
    if (p_ >= t_.size()) fail("unexpected end");
    Value v;
    const char c = t_[p_];
    if (c == '{') {
      v.kind = Value::Obj;
      ++p_;
      ws();
      if (t_[p_] == '}') return ++p_, v;
      for (;;) {
        ws();
        std::string k = str();
        ws();
        if (t_[p_++] != ':') fail("expected ':'");
        v.o[k] = value();
        ws();
        if (t_[p_] == ',') { ++p_; continue; }
        if (t_[p_] == '}') { ++p_; break; }
        fail("expected ',' or '}'");
      }
    } else if (c == '[') {
      v.kind = Value::Arr;
      ++p_;
      ws();
      if (t_[p_] == ']') return ++p_, v;
      for (;;) {
        v.a.push_back(value());
        ws();
        if (t_[p_] == ',') { ++p_; continue; }
        if (t_[p_] == ']') { ++p_; break; }
        fail("expected ',' or ']'");
      }
    } else if (c == '"') {
      v.kind = Value::Str;
      v.s = str();
    } else if (lit("true")) {
      v.kind = Value::Bool, v.b = true;
    } else if (lit("false")) {
      v.kind = Value::Bool;
    } else if (lit("null")) {
    } else if (lit("NaN") || lit("Infinity") || lit("-Infinity")) {
      v.kind = Value::Num, v.d = 0;  // python json may write these for odd stats; unused here
    } else {
      const size_t s0 = p_;
      bool is_float = false;
      if (t_[p_] == '-') ++p_;
      while (p_ < t_.size() && (isdigit((unsigned char)t_[p_]) || t_[p_] == '.' || t_[p_] == 'e' || t_[p_] == 'E' || t_[p_] == '+' || t_[p_] == '-')) {
        if (!isdigit((unsigned char)t_[p_])) is_float = true;
        ++p_;
      }
      if (p_ == s0) fail("bad value");
      const std::string num = t_.substr(s0, p_ - s0);
      if (is_float)
        v.kind = Value::Num, v.d = std::stod(num);
      else
        v.kind = Value::Int, v.i = std::stoll(num);
    }
    return v;
  }
  std::string str() {
    if (t_[p_] != '"') fail("expected string");
    ++p_;
    std::string r;
    while (p_ < t_.size() && t_[p_] != '"') {
      char c = t_[p_++];
      if (c == '\\') {
        char e = t_[p_++];
        switch (e) {
          case 'n': r += '\n'; break;
          case 't': r += '\t'; break;
          case 'r': r += '\r'; break;
          case 'b': r += '\b'; break;
          case 'f': r += '\f'; break;
          case 'u': {
            unsigned cp = std::stoul(t_.substr(p_, 4), nullptr, 16);
            p_ += 4;
            if (cp < 0x80) r += char(cp);
            else if (cp < 0x800) r += char(0xC0 | (cp >> 6)), r += char(0x80 | (cp & 0x3F));
            else r += char(0xE0 | (cp >> 12)), r += char(0x80 | ((cp >> 6) & 0x3F)), r += char(0x80 | (cp & 0x3F));
            break;
          }
          default: r += e;
        }
      } else {
        r += c;
      }
    }
    if (p_ >= t_.size()) fail("unterminated string");
    ++p_;
    return r;
  }
  const std::string& t_;
  size_t p_ = 0;
};

inline Value parse(const std::string& text) { return Parser(text).parse(); }

}  // namespace xe::json
