// api_json.h - JSON values for the API server and the chat template.
// Objects keep their key order with Python dict semantics (a repeated key keeps its first position
// and takes the last value, as json.loads). Two writers: dump() (compact, the API's output) and
// dump_py() (Python's json.dumps(x, ensure_ascii=False): ", " and ": " separators, floats as repr(),
// which the chat template uses for tool schemas and non-string argument values).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace xe {

struct Json {
  enum Type { Null, Bool, Number, String, Array, Object };
  Type t = Null;
  bool b = false;
  std::string s;        // String: UTF-8 text; Number: the source text (or a generated one)
  bool is_int = false;  // Number: no fraction and no exponent
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o;

  static Json parse(const std::string& text);  // throws std::runtime_error with the position
  static Json str(std::string v);
  static Json integer(long long v);
  static Json number(double v);
  static Json boolean(bool v);
  static Json array();
  static Json object();

  bool is_null() const { return t == Null; }
  bool is_str() const { return t == String; }
  bool is_obj() const { return t == Object; }
  bool is_arr() const { return t == Array; }
  const Json* get(const std::string& k) const;  // member of an object, nullptr if absent (or not an object)
  Json& set(const std::string& k, Json v);       // add, or replace keeping the position
  Json& push(Json v);
  double num() const;  // Number (or Bool) as a double

  std::string dump() const;
  std::string dump_py() const;
};

// a string as a JSON string literal; invalid UTF-8 becomes U+FFFD
std::string json_quote(const std::string& s);
// bytes -> valid UTF-8 (invalid sequences as U+FFFD, like bytes.decode(errors="replace"))
std::string utf8_clean(const std::string& b);

}  // namespace xe
