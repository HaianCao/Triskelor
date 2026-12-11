#include "api_json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace xe {

namespace {

void put_utf8(std::string& o, uint32_t c) {
  if (c < 0x80) o += char(c);
  else if (c < 0x800) o += char(0xC0 | c >> 6), o += char(0x80 | (c & 63));
  else if (c < 0x10000) o += char(0xE0 | c >> 12), o += char(0x80 | (c >> 6 & 63)), o += char(0x80 | (c & 63));
  else o += char(0xF0 | c >> 18), o += char(0x80 | (c >> 12 & 63)), o += char(0x80 | (c >> 6 & 63)), o += char(0x80 | (c & 63));
}

struct Parser {
  const std::string& t;
  size_t i = 0;
  int depth = 0;

  [[noreturn]] void fail(const char* what) const {
    throw std::runtime_error("JSON: " + std::string(what) + " at offset " + std::to_string(i));
  }
  void ws() {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i;
  }
  bool lit(const char* w) {
    const size_t n = std::strlen(w);
    if (t.compare(i, n, w) != 0) return false;
    i += n;
    return true;
  }
  uint32_t hex4() {
    if (i + 4 > t.size()) fail("bad \\u escape");
    uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = t[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
      else fail("bad \\u escape");
    }
    return v;
  }
  std::string string() {
    if (t[i] != '"') fail("expected a string");
    ++i;
    std::string o;
    for (;;) {
      if (i >= t.size()) fail("unterminated string");
      const unsigned char c = static_cast<unsigned char>(t[i]);
      if (c == '"') {
        ++i;
        return utf8_clean(o);
      }
      if (c < 0x20) fail("control character in string");
      if (c != '\\') {
        o += char(c), ++i;
        continue;
      }
      if (++i >= t.size()) fail("unterminated string");
      const char e = t[i++];
      switch (e) {
        case '"': o += '"'; break;
        case '\\': o += '\\'; break;
        case '/': o += '/'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'n': o += '\n'; break;
        case 'r': o += '\r'; break;
        case 't': o += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && i + 1 < t.size() && t[i] == '\\' && t[i + 1] == 'u') {
            const size_t save = i;
            i += 2;
            const uint32_t lo = hex4();
            if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else i = save;
          }
          if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;  // a lone surrogate
          put_utf8(o, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
  }
  Json number() {
    const size_t s = i;
    if (t[i] == '-') ++i;
    if (i >= t.size()) fail("bad number");
    if (t[i] == '0') ++i;
    else if (t[i] >= '1' && t[i] <= '9') while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
    else fail("bad number");
    bool is_int = true;
    if (i < t.size() && t[i] == '.') {
      ++i, is_int = false;
      if (i >= t.size() || !std::isdigit(static_cast<unsigned char>(t[i]))) fail("bad number");
      while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
    }
    if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
      ++i, is_int = false;
      if (i < t.size() && (t[i] == '+' || t[i] == '-')) ++i;
      if (i >= t.size() || !std::isdigit(static_cast<unsigned char>(t[i]))) fail("bad number");
      while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
    }
    Json j;
    j.t = Json::Number, j.s = t.substr(s, i - s), j.is_int = is_int;
    return j;
  }
  Json value() {
    ws();
    if (i >= t.size()) fail("unexpected end");
    if (++depth > 512) fail("nested too deeply");
    Json j;
    const char c = t[i];
    if (c == '{') {
      ++i, j.t = Json::Object;
      ws();
      if (i < t.size() && t[i] == '}') ++i;
      else
        for (;;) {
          ws();
          if (i >= t.size()) fail("unexpected end");
          std::string k = string();
          ws();
          if (i >= t.size() || t[i] != ':') fail("expected ':'");
          ++i;
          j.set(k, value());
          ws();
          if (i < t.size() && t[i] == ',') { ++i; continue; }
          if (i < t.size() && t[i] == '}') { ++i; break; }
          fail("expected ',' or '}'");
        }
    } else if (c == '[') {
      ++i, j.t = Json::Array;
      ws();
      if (i < t.size() && t[i] == ']') ++i;
      else
        for (;;) {
          j.a.push_back(value());
          ws();
          if (i < t.size() && t[i] == ',') { ++i; continue; }
          if (i < t.size() && t[i] == ']') { ++i; break; }
          fail("expected ',' or ']'");
        }
    } else if (c == '"') {
      j.t = Json::String, j.s = string();
    } else if (c == '-' || (c >= '0' && c <= '9')) {
      j = number();
    } else if (lit("true")) {
      j.t = Json::Bool, j.b = true;
    } else if (lit("false")) {
      j.t = Json::Bool;
    } else if (lit("null")) {
    } else {
      fail("unexpected character");
    }
    --depth;
    return j;
  }
};

// repr() of a Python float: the shortest digits that round-trip, exponent form when the decimal
// point is more than 16 places right or 4 places left of the first digit
std::string py_float(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[48];
  for (int p = 1; p <= 17; ++p) {
    std::snprintf(buf, sizeof buf, "%.*e", p - 1, v);
    if (std::strtod(buf, nullptr) == v) break;
  }
  std::string m = buf, digits;
  const bool neg = m[0] == '-';
  const size_t e = m.find('e');
  for (size_t k = neg ? 1 : 0; k < e; ++k)
    if (m[k] != '.') digits += m[k];
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  const int exp = std::atoi(m.c_str() + e + 1), decpt = exp + 1, nd = int(digits.size());
  std::string o = neg ? "-" : "";
  if (decpt > 16 || decpt < -3) {
    o += digits[0];
    if (nd > 1) o += "." + digits.substr(1);
    char x[16];
    std::snprintf(x, sizeof x, "e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    o += x;
  } else if (decpt <= 0) {
    o += "0." + std::string(size_t(-decpt), '0') + digits;
  } else if (decpt >= nd) {
    o += digits + std::string(size_t(decpt - nd), '0') + ".0";
  } else {
    o += digits.substr(0, size_t(decpt)) + "." + digits.substr(size_t(decpt));
  }
  return o;
}

void write(const Json& j, std::string& o, bool py) {
  switch (j.t) {
    case Json::Null: o += "null"; break;
    case Json::Bool: o += j.b ? "true" : "false"; break;
    case Json::Number:
      if (!py) o += j.s;
      else if (j.is_int) o += j.s == "-0" ? "0" : j.s;
      else o += py_float(std::strtod(j.s.c_str(), nullptr));
      break;
    case Json::String: o += json_quote(j.s); break;
    case Json::Array:
      o += '[';
      for (size_t k = 0; k < j.a.size(); ++k) {
        if (k) o += py ? ", " : ",";
        write(j.a[k], o, py);
      }
      o += ']';
      break;
    case Json::Object:
      o += '{';
      for (size_t k = 0; k < j.o.size(); ++k) {
        if (k) o += py ? ", " : ",";
        o += json_quote(j.o[k].first);
        o += py ? ": " : ":";
        write(j.o[k].second, o, py);
      }
      o += '}';
      break;
  }
}

}  // namespace

std::string utf8_clean(const std::string& b) {
  std::string o;
  o.reserve(b.size());
  for (size_t i = 0; i < b.size();) {
    const unsigned char c = static_cast<unsigned char>(b[i]);
    if (c < 0x80) {
      o += char(c), ++i;
      continue;
    }
    const int n = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    uint32_t cp = n == 2 ? c & 31 : n == 3 ? c & 15 : c & 7;
    int k = 1;
    for (; k < n && i + k < b.size() && (b[i + k] & 0xC0) == 0x80; ++k) cp = cp << 6 | (b[i + k] & 63);
    const bool ok = n > 0 && k == n && !(n == 2 && cp < 0x80) && !(n == 3 && (cp < 0x800 || (cp >= 0xD800 && cp < 0xE000))) &&
                    !(n == 4 && (cp < 0x10000 || cp > 0x10FFFF));
    if (ok) o.append(b, i, size_t(n)), i += size_t(n);
    else put_utf8(o, 0xFFFD), i += size_t(n > 0 ? k : 1);
  }
  return o;
}

std::string json_quote(const std::string& raw) {
  const std::string s = utf8_clean(raw);
  std::string o = "\"";
  for (unsigned char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      case '\b': o += "\\b"; break;
      case '\f': o += "\\f"; break;
      default:
        if (c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof b, "\\u%04x", c);
          o += b;
        } else {
          o += char(c);
        }
    }
  }
  return o + "\"";
}

Json Json::parse(const std::string& text) {
  Parser p{text};
  Json j = p.value();
  p.ws();
  if (p.i != text.size()) p.fail("extra data");
  return j;
}

Json Json::str(std::string v) {
  Json j;
  j.t = String, j.s = std::move(v);
  return j;
}
Json Json::integer(long long v) {
  Json j;
  j.t = Number, j.s = std::to_string(v), j.is_int = true;
  return j;
}
Json Json::number(double v) {
  Json j;
  j.t = Number, j.s = py_float(v);
  if (!std::isfinite(v)) j.s = "null";  // the API has no NaN
  return j;
}
Json Json::boolean(bool v) {
  Json j;
  j.t = Bool, j.b = v;
  return j;
}
Json Json::array() {
  Json j;
  j.t = Array;
  return j;
}
Json Json::object() {
  Json j;
  j.t = Object;
  return j;
}

const Json* Json::get(const std::string& k) const {
  if (t != Object) return nullptr;
  for (const auto& [key, v] : o)
    if (key == k) return &v;
  return nullptr;
}
Json& Json::set(const std::string& k, Json v) {
  for (auto& [key, x] : o)
    if (key == k) return x = std::move(v);
  o.emplace_back(k, std::move(v));
  return o.back().second;
}
Json& Json::push(Json v) {
  a.push_back(std::move(v));
  return a.back();
}
double Json::num() const { return t == Bool ? (b ? 1.0 : 0.0) : std::strtod(s.c_str(), nullptr); }

std::string Json::dump() const {
  std::string o;
  write(*this, o, false);
  return o;
}
std::string Json::dump_py() const {
  std::string o;
  write(*this, o, true);
  return o;
}

}  // namespace xe
