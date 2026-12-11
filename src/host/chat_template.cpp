#include "chat_template.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "tokenizer.h"

namespace xe {

namespace {

// Python str.isspace() code points (what str.strip() removes)
bool py_space(uint32_t c) {
  return (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x20) || c == 0x85 || c == 0xa0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}
// decode one code point of valid UTF-8 at i; n: its length
uint32_t cp_at(const std::string& s, size_t i, int& n) {
  const unsigned char c = static_cast<unsigned char>(s[i]);
  n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
  uint32_t cp = n == 1 ? c : n == 2 ? c & 31 : n == 3 ? c & 15 : c & 7;
  for (int k = 1; k < n && i + k < s.size(); ++k) cp = cp << 6 | (static_cast<unsigned char>(s[i + k]) & 63);
  return cp;
}

// str(x) of the Python value (tool call ids)
std::string py_str(const Json& j) {
  if (j.t == Json::String) return j.s;
  if (j.t == Json::Bool) return j.b ? "True" : "False";
  if (j.t == Json::Null) return "None";
  return j.dump_py();
}
// _as_text: a string as is, anything else as json.dumps
std::string as_text(const Json& j) { return j.t == Json::String ? j.s : j.dump_py(); }

struct Seg {
  std::string text;
  bool special = false;  // scaffolding: control token strings recognized
  int media = -1;        // a vision placeholder: index into the media list
};

const char* const kRoles[] = {"system", "user", "assistant", "tool"};

std::string role_of(const Json& m) {
  const Json* r = m.get("role");
  if (!r || !r->is_str()) throw TemplateError("every message needs a role");
  return r->s;
}

}  // namespace

std::string py_strip(const std::string& s, bool left, bool right) {
  size_t a = 0, e = s.size();
  if (left)
    while (a < e) {
      int n;
      const uint32_t c = cp_at(s, a, n);
      if (!py_space(c)) break;
      a += size_t(n);
    }
  if (right)
    while (e > a) {
      size_t b = e - 1;
      while (b > a && (static_cast<unsigned char>(s[b]) & 0xC0) == 0x80) --b;
      int n;
      if (!py_space(cp_at(s, b, n))) break;
      e = b;
    }
  return s.substr(a, e - a);
}

std::string resolve_effort(const Json* et, const Json* re, const std::string& dflt) {
  if (et && et->is_null()) et = nullptr;
  if (re && re->is_null()) re = nullptr;
  if (et && et->t != Json::Bool) throw TemplateError("enable_thinking must be true, false or null");
  std::string r;
  if (re) {
    if (!re->is_str()) throw TemplateError("reasoning_effort must be a string");
    r = re->s;
    if (r != "off" && r != "low" && r != "high" && r != "xhigh")
      throw TemplateError("unsupported reasoning_effort '" + r + "', expected one of xhigh, high, low, off");
  }
  if (!et) return re ? r : dflt;
  if (et->b) {
    if (r == "off") throw TemplateError("conflicting thinking settings: enable_thinking=true with reasoning_effort=off");
    return re ? r : (dflt == "off" ? "high" : dflt);
  }
  if (re && r != "off") throw TemplateError("conflicting thinking settings: enable_thinking=false with reasoning_effort=" + r);
  return "off";
}

ChatTemplate::ChatTemplate(const Tokenizer& tok) : tok_(tok) {
  auto sp = [&](const char* s) {
    const int id = tok.special(s);
    if (id < 0) throw std::runtime_error(std::string("tokenizer has no ") + s);
    specials_.emplace_back(s, id);
    return id;
  };
  im_start = sp("<|im_start|>"), im_end = sp("<|im_end|>"), eot = sp("<|endoftext|>");
  think = sp("<think>"), think_end = sp("</think>"), tool_call = sp("<tool_call>"), tool_call_end = sp("</tool_call>");
  vision_start = sp("<|vision_start|>"), vision_end = sp("<|vision_end|>"), image_pad = sp("<|image_pad|>"), video_pad = sp("<|video_pad|>");
}

std::vector<Json> ChatTemplate::normalize_tools(const Json* tools) {
  std::vector<Json> out;
  if (!tools || tools->is_null()) return out;
  if (!tools->is_arr()) throw TemplateError("tools must be a list");
  for (const Json& t : tools->a) {
    if (!t.is_obj()) throw TemplateError("unsupported tool spec: " + t.dump());
    const Json* type = t.get("type");
    if (t.get("function") && type && type->is_str() && type->s == "function") {
      out.push_back(t);
    } else {
      Json w = Json::object();
      w.set("type", Json::str("function"));
      w.set("function", t.get("function") ? *t.get("function") : t);
      out.push_back(std::move(w));
    }
  }
  return out;
}

std::vector<int> ChatTemplate::render(const Json& messages, const Json* tools, const Options& o, const Expand& expand) const {
  if (!messages.is_arr()) throw TemplateError("messages must be a list");
  // ---- normalize_messages
  std::vector<Json> msgs = messages.a;
  for (Json& m : msgs) {
    if (!m.is_obj()) throw TemplateError("every message must be an object");
    std::string r = role_of(m);
    if (r == "developer") m.set("role", Json::str(r = "system"));
    if (std::find(std::begin(kRoles), std::end(kRoles), r) == std::end(kRoles))
      throw TemplateError("unsupported message role '" + r + "', expected system, developer, user, assistant or tool");
    if (!m.get("reasoning_content") && m.get("reasoning")) {
      Json v = *m.get("reasoning");
      m.o.erase(std::find_if(m.o.begin(), m.o.end(), [](const auto& kv) { return kv.first == "reasoning"; }));
      m.set("reasoning_content", std::move(v));
    }
  }
  if (!o.preserve_thinking) {
    int last_user = -1;
    for (int i = int(msgs.size()) - 1; i >= 0 && last_user < 0; --i)
      if (role_of(msgs[size_t(i)]) == "user") last_user = i;
    for (int i = 0; i < last_user; ++i)
      if (role_of(msgs[size_t(i)]) == "assistant") msgs[size_t(i)].set("reasoning_content", Json::array());
  }
  {  // _reorder_tool_results
    std::vector<Json> out;
    std::vector<std::pair<std::string, int>> ids;  // call id -> 1-based position
    for (size_t i = 0; i < msgs.size();) {
      const std::string r = role_of(msgs[i]);
      if (r == "assistant") {
        ids.clear();
        const Json* tc = msgs[i].get("tool_calls");
        if (tc && tc->is_arr())
          for (size_t k = 0; k < tc->a.size(); ++k) {
            const Json* id = tc->a[k].get("id");
            if (!tc->a[k].is_obj() || !id || id->is_null()) continue;
            const std::string key = py_str(*id);
            if (std::none_of(ids.begin(), ids.end(), [&](const auto& e) { return e.first == key; })) ids.emplace_back(key, int(k) + 1);
          }
      }
      if (r != "tool") {
        out.push_back(std::move(msgs[i++]));
        continue;
      }
      struct Item { int pos, off; size_t i; };
      std::vector<Item> run;
      bool unresolved = false;
      for (int off = 0; i < msgs.size() && role_of(msgs[i]) == "tool"; ++i, ++off) {
        const Json* cid = msgs[i].get("tool_call_id");
        if (!cid) cid = msgs[i].get("id");
        int pos = -1;
        if (cid && !cid->is_null()) {
          const std::string key = py_str(*cid);
          for (const auto& e : ids)
            if (e.first == key) pos = e.second;
        }
        if (pos < 0) unresolved = true;
        run.push_back({pos, off, i});
      }
      if (!unresolved) std::stable_sort(run.begin(), run.end(), [](const Item& a, const Item& b) { return a.pos < b.pos; });
      for (const Item& it : run) out.push_back(std::move(msgs[it.i]));
    }
    msgs = std::move(out);
  }

  // ---- encode: segments
  std::vector<Seg> segs;
  std::vector<MediaRef> media;
  auto sp = [&](std::vector<Seg>& v, const std::string& t) {
    if (!t.empty()) v.push_back({t, true});
  };
  auto dt = [&](std::vector<Seg>& v, const std::string& t) {
    if (!t.empty()) v.push_back({t, false});
  };
  auto content = [&](std::vector<Seg>& v, const Json* c) {
    if (!c || c->is_null()) return;
    if (c->is_str()) return dt(v, c->s);
    if (!c->is_arr()) return dt(v, as_text(*c));
    for (const Json& p : c->a) {
      if (p.is_str()) {
        dt(v, p.s);
        continue;
      }
      if (!p.is_obj()) throw TemplateError("content parts must be strings or objects");
      const Json* ty = p.get("type");
      const std::string type = ty && ty->is_str() ? ty->s : ty ? ty->dump() : "None";
      if (type == "text") {
        const Json* t = p.get("text");
        if (t && !t->is_null() && !t->is_str()) throw TemplateError("text parts need a string");
        if (t && t->is_str()) dt(v, t->s);
      } else if (type == "image" || type == "image_url" || type == "video" || type == "video_url") {
        const bool video = type[0] == 'v';
        v.push_back({video ? "<|vision_start|><|video_pad|><|vision_end|>" : "<|vision_start|><|image_pad|><|vision_end|>", true,
                     int(media.size())});
        media.push_back({video, &p});
      } else if (type == "audio" || type == "audio_url") {
        throw TemplateError("audio input is not supported (the model has no audio encoder)");
      } else {
        throw TemplateError("unsupported content part type '" + type + "'");
      }
    }
  };

  const std::vector<Json> tools_norm = normalize_tools(tools);
  {
    Json e = Json::object();
    e.set("role", Json::str("system"));
    e.set("content", Json::str("Reasoning effort is set to " + o.effort + "."));
    msgs.insert(msgs.begin(), std::move(e));
  }
  for (size_t i = 0; i < msgs.size(); ++i) {
    const Json& m = msgs[i];
    const std::string r = role_of(m);
    if (r == "system") {
      sp(segs, "<|im_start|>system\n");
      std::vector<Seg> cs;
      content(cs, m.get("content"));
      const bool any = std::any_of(cs.begin(), cs.end(), [](const Seg& s) { return !s.text.empty(); });
      segs.insert(segs.end(), cs.begin(), cs.end());
      if (i == 0 && !tools_norm.empty()) {
        if (any) sp(segs, "\n\n");
        sp(segs,
           "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (const Json& t : tools_norm) dt(segs, t.dump_py()), sp(segs, "\n");
        sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp(segs, "<tool_call>\n");
        dt(segs, "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        sp(segs, "</tool_call>");
      }
      sp(segs, "<|im_end|>\n");
    } else if (r == "user") {
      sp(segs, "<|im_start|>user\n");
      content(segs, m.get("content"));
      sp(segs, "<|im_end|>\n");
    } else if (r == "tool") {
      sp(segs, "<|im_start|>tool\n");
      content(segs, m.get("content"));
      sp(segs, "\n<|im_end|>\n");
    } else {  // assistant
      sp(segs, "<|im_start|>assistant\n");
      std::vector<Seg> cb;
      content(cb, m.get("content"));
      for (Seg& s : cb) {  // strip the outer text up to the first media / control segment
        if (s.text.empty()) continue;
        if (s.special) break;
        s.text = py_strip(s.text, true, false);
        if (!s.text.empty()) break;
      }
      for (auto it = cb.rbegin(); it != cb.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->special) break;
        it->text = py_strip(it->text, false, true);
        if (!it->text.empty()) break;
      }
      std::string reasoning;  // _reasoning_to_text
      const Json* rc = m.get("reasoning_content");
      if (rc && rc->is_str()) reasoning = rc->s;
      else if (rc && rc->is_arr())
        for (const Json& p : rc->a) {
          const Json* ty = p.is_obj() ? p.get("type") : nullptr;
          if (p.is_str()) reasoning += p.s;
          else if (p.is_obj() && (!ty || ty->is_null() || (ty->is_str() && ty->s == "text"))) {
            const Json* t = p.get("text");
            if (t && t->is_str()) reasoning += t->s;
          } else reasoning += as_text(p);
        }
      else if (rc && !rc->is_null()) reasoning = as_text(*rc);
      sp(segs, "<think>");
      dt(segs, py_strip(reasoning));
      sp(segs, "</think>");
      segs.insert(segs.end(), cb.begin(), cb.end());
      const Json* tcs = m.get("tool_calls");
      if (tcs && !tcs->is_null() && !tcs->is_arr()) throw TemplateError("tool_calls must be a list");
      if (tcs && tcs->is_arr())
        for (const Json& tc : tcs->a) {
          if (!tc.is_obj()) throw TemplateError("tool calls must be objects");
          const Json* fn = tc.get("function");
          const Json* src = fn && fn->is_obj() ? fn : &tc;
          const Json* name = src->get("name");
          const Json* args = src->get("arguments");
          if (name && !name->is_str()) throw TemplateError("a tool call's name must be a string");
          std::vector<std::pair<std::string, const Json*>> pairs;  // _normalize_arguments
          Json parsed;
          if (args && args->is_str()) {
            const std::string s = py_strip(args->s);
            if (!s.empty()) {
              try {
                parsed = Json::parse(s);
              } catch (const std::exception&) {
                throw TemplateError("tool arguments not valid JSON: " + args->s);
              }
              args = &parsed;
            } else {
              args = nullptr;
            }
          }
          if (args && args->is_obj()) {
            for (const auto& [k, v] : args->o) pairs.emplace_back(k, &v);
          } else if (args && args->is_arr()) {
            for (const Json& d : args->a) {
              if (!d.is_obj()) throw TemplateError("list argument elements must be objects");
              for (const auto& [k, v] : d.o) pairs.emplace_back(k, &v);
            }
          } else if (args && !args->is_null()) {
            throw TemplateError("unsupported tool arguments: " + args->dump());
          }
          std::string body = "<function=" + (name ? name->s : std::string()) + ">\n";
          for (const auto& [k, v] : pairs) body += "<parameter=" + k + ">\n" + as_text(*v) + "\n</parameter>\n";
          body += "</function>\n";
          sp(segs, "<tool_call>\n");
          dt(segs, body);
          sp(segs, "</tool_call>");
        }
      sp(segs, "<|im_end|>");
      sp(segs, "\n");
    }
  }
  if (o.generation_prompt) {
    sp(segs, "<|im_start|>assistant\n");
    sp(segs, "<think>");
    if (o.effort == "off") sp(segs, "</think>");
  }

  // ---- to_tokens
  std::vector<int> ids;
  auto data = [&](const std::string& t) {
    if (t.empty()) return;
    const auto v = tok_.encode(t);
    ids.insert(ids.end(), v.begin(), v.end());
  };
  for (const Seg& s : segs) {
    if (s.media >= 0) {
      const MediaRef& mr = media[size_t(s.media)];
      ids.push_back(vision_start);
      if (expand) expand(s.media, mr, ids);
      else ids.push_back(mr.video ? video_pad : image_pad);
      ids.push_back(vision_end);
      continue;
    }
    if (!s.special) {
      data(s.text);
      continue;
    }
    size_t start = 0;
    for (size_t p = 0; p < s.text.size();) {
      bool hit = false;
      if (s.text[p] == '<')
        for (const auto& [str, id] : specials_)
          if (s.text.compare(p, str.size(), str) == 0) {
            data(s.text.substr(start, p - start));
            ids.push_back(id);
            p += str.size(), start = p, hit = true;
            break;
          }
      if (!hit) ++p;
    }
    data(s.text.substr(start));
  }
  return ids;
}

namespace {

// _schema_type of the detector
std::string schema_type(const Json* s) {
  if (!s || !s->is_obj()) return "";
  const Json* d = s->get("type");
  auto lower = [](std::string v) {
    for (char& c : v) c = char(std::tolower(static_cast<unsigned char>(c)));
    return v;
  };
  if (d && d->is_str()) return lower(d->s);
  if (d && d->is_arr()) {
    for (const Json& x : d->a)
      if (!(x.is_str() && x.s == "null")) return lower(x.is_str() ? x.s : py_str(x));
    return "null";
  }
  for (const char* u : {"anyOf", "oneOf"}) {
    const Json* c = s->get(u);
    if (c && c->is_arr()) {
      for (const Json& x : c->a) {
        const std::string t = schema_type(&x);
        if (!t.empty() && t != "null") return t;
      }
      return "";
    }
  }
  if (s->get("properties")) return "object";
  if (s->get("items")) return "array";
  const Json* e = s->get("enum");
  if (e && e->is_arr()) {
    std::vector<const Json*> v;
    for (const Json& x : e->a)
      if (!x.is_null()) v.push_back(&x);
    if (v.empty()) return "null";
    auto all = [&](auto f) { return std::all_of(v.begin(), v.end(), f); };
    if (all([](const Json* x) { return x->is_str(); })) return "string";
    if (all([](const Json* x) { return x->t == Json::Bool; })) return "boolean";
    if (all([](const Json* x) { return x->t == Json::Number && x->is_int; })) return "integer";
    if (all([](const Json* x) { return x->t == Json::Number; })) return "number";
  }
  return "";
}

// _decode_value of the detector
Json decode_value(const std::string& raw, const Json* schema) {
  const std::string kind = schema_type(schema);
  if (kind == "string") return Json::str(raw);
  Json v;
  try {
    v = Json::parse(raw);
  } catch (const std::exception&) {
    return Json::str(raw);
  }
  if (kind == "integer") {
    if (v.t == Json::Number && v.is_int) return v;
    if (v.t == Json::Number) {
      const double d = v.num();
      if (std::isfinite(d) && d == std::floor(d)) {
        char b[400];
        std::snprintf(b, sizeof b, "%.0f", d);
        Json r;
        r.t = Json::Number, r.s = b, r.is_int = true;
        return r;
      }
    }
    return Json::str(raw);
  }
  if (kind == "number") return v.t == Json::Number ? v : Json::str(raw);
  if (kind == "boolean") return v.t == Json::Bool ? v : Json::str(raw);
  if (kind == "object") return v.is_obj() ? v : Json::str(raw);
  if (kind == "array") return v.is_arr() ? v : Json::str(raw);
  if (kind == "null") return v.is_null() ? v : Json::str(raw);
  return v;
}

}  // namespace

bool parse_tool_call(const std::string& inner, const std::vector<Json>& tools, std::string& name, std::string& arguments) {
  // fullmatch <tool_call>\r?\n<function=(name.*?)>\r?\n(body.*?)</function>\r?\n</tool_call>
  size_t p = inner.compare(0, 2, "\r\n") == 0 ? 2 : inner.compare(0, 1, "\n") == 0 ? 1 : std::string::npos;
  if (p == std::string::npos || inner.compare(p, 10, "<function=") != 0) return false;
  p += 10;
  size_t body_end;
  if (inner.size() >= 12 && inner.compare(inner.size() - 12, 12, "</function>\n") == 0) body_end = inner.size() - 12;
  else if (inner.size() >= 13 && inner.compare(inner.size() - 13, 13, "</function>\r\n") == 0) body_end = inner.size() - 13;
  else return false;
  size_t q = p, after = std::string::npos;
  for (; q < inner.size(); ++q)
    if (inner[q] == '>') {
      if (inner.compare(q + 1, 1, "\n") == 0) after = q + 2;
      else if (inner.compare(q + 1, 2, "\r\n") == 0) after = q + 3;
      if (after != std::string::npos) break;
    }
  if (after == std::string::npos || after > body_end) return false;
  name = py_strip(inner.substr(p, q - p));
  if (name.empty()) return false;
  std::string body;  // \r\n -> \n
  for (size_t k = after; k < body_end; ++k)
    if (!(inner[k] == '\r' && k + 1 < body_end && inner[k + 1] == '\n')) body += inner[k];

  const Json* props = nullptr;
  for (const Json& t : tools) {
    const Json* fn = t.get("function");
    const Json* n = fn ? fn->get("name") : nullptr;
    if (!n || !n->is_str() || n->s != name) continue;
    const Json* params = fn->get("parameters");
    props = params ? params->get("properties") : nullptr;
    break;
  }
  // finditer (?:^|\n)<parameter=(key.*?)>\n(value.*?)\n</parameter>
  Json args = Json::object();
  static const std::string open = "<parameter=", close = "\n</parameter>";
  size_t from = 0;
  for (;;) {
    size_t ks;
    if (from == 0 && body.compare(0, open.size(), open) == 0) ks = open.size();
    else {
      const size_t f = body.find("\n" + open, from);
      if (f == std::string::npos) break;
      ks = f + 1 + open.size();
    }
    const size_t gt = body.find(">\n", ks);
    const size_t r = gt == std::string::npos ? std::string::npos : body.find(close, gt + 2);
    if (r == std::string::npos) {  // no match from this start: try the next
      from = ks;
      if (from >= body.size()) break;
      continue;
    }
    const std::string key = body.substr(ks, gt - ks);
    args.set(key, decode_value(body.substr(gt + 2, r - gt - 2), props ? props->get(key) : nullptr));
    from = r + close.size();
  }
  arguments = args.dump_py();
  return true;
}

}  // namespace xe
