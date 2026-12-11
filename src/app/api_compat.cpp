#include "api_compat.h"

#include <cmath>
#include <ctime>

namespace xe {

namespace {

const Json* fld(const Json& b, const char* k) {
  const Json* v = b.get(k);
  return v && !v->is_null() ? v : nullptr;
}

std::string type_of(const Json& part) {
  const Json* t = part.get("type");
  return t && t->is_str() ? t->s : std::string();
}

void copy_fields(const Json& from, Json& to, std::initializer_list<const char*> keys) {
  for (const char* k : keys)
    if (const Json* v = fld(from, k)) to.set(k, *v);
}

Json text_part(const std::string& t) {
  Json p = Json::object();
  p.set("type", Json::str("text"));
  p.set("text", Json::str(t));
  return p;
}

Json image_part(const std::string& url) {
  Json p = Json::object(), u = Json::object();
  u.set("url", Json::str(url));
  p.set("type", Json::str("image_url"));
  p.set("image_url", std::move(u));
  return p;
}

std::string str_of(const Json* v, const char* what) {
  if (!v || !v->is_str()) throw ApiError(400, std::string(what) + " must be a string");
  return v->s;
}

Json tool_call(const std::string& id, const std::string& name, Json args) {
  Json f = Json::object(), c = Json::object();
  f.set("name", Json::str(name));
  f.set("arguments", std::move(args));
  c.set("id", Json::str(id));
  c.set("type", Json::str("function"));
  c.set("function", std::move(f));
  return c;
}

Json function_tool(const std::string& name, const Json* desc, const Json* params) {
  Json f = Json::object(), t = Json::object();
  f.set("name", Json::str(name));
  if (desc) f.set("description", *desc);
  f.set("parameters", params ? *params : Json::object());
  t.set("type", Json::str("function"));
  t.set("function", std::move(f));
  return t;
}

void append_str(Json& msg, const char* key, const std::string& t, const char* sep = "") {
  const Json* v = msg.get(key);
  std::string s = v && v->is_str() ? v->s : std::string();
  if (!s.empty() && !t.empty()) s += sep;
  msg.set(key, Json::str(s + t));
}

// ---------------------------------------------------------------- Responses input

// a Responses content part (or a whole string) of a user / system / tool message -> Chat parts
Json responses_parts(const Json& content, const char* where) {
  if (content.is_str()) return Json::str(content.s);
  if (!content.is_arr()) throw ApiError(400, std::string(where) + ": content must be a string or a list of parts");
  Json parts = Json::array();
  for (const Json& p : content.a) {
    const std::string t = type_of(p);
    if (t == "input_text" || t == "output_text" || t == "text" || t == "refusal") {
      parts.push(text_part(str_of(p.get(t == "refusal" ? "refusal" : "text"), "text")));
    } else if (t == "input_image") {
      const Json* u = fld(p, "image_url");
      if (!u) throw ApiError(400, std::string(where) + ": input_image needs image_url (file_id is not supported)");
      parts.push(image_part(str_of(u, "image_url")));
    } else {
      throw ApiError(400, std::string(where) + ": unsupported content part type '" + t + "'");
    }
  }
  return parts;
}

std::string responses_text(const Json& content) {  // the text of an assistant message's content
  if (content.is_str()) return content.s;
  std::string s;
  if (content.is_arr())
    for (const Json& p : content.a) {
      const std::string t = type_of(p);
      if (t == "output_text" || t == "text" || t == "input_text") s += str_of(p.get("text"), "text");
      else if (t == "refusal") s += str_of(p.get("refusal"), "refusal");
      else throw ApiError(400, "assistant message: unsupported content part type '" + t + "'");
    }
  return s;
}

}  // namespace

std::string api_error_body(Api api, int status, const std::string& msg) {
  Json e = Json::object(), d = Json::object();
  if (api == Api::Messages || api == Api::CountTokens) {
    const char* type = status == 401   ? "authentication_error"
                       : status == 403 ? "permission_error"
                       : status == 404 ? "not_found_error"
                       : status == 413 ? "request_too_large"
                       : status == 503 ? "overloaded_error"
                       : status >= 500 ? "api_error"
                                       : "invalid_request_error";
    d.set("type", Json::str(type));
    d.set("message", Json::str(msg));
    e.set("type", Json::str("error"));
    e.set("error", std::move(d));
    return e.dump();
  }
  const char* type = status == 401 ? "authentication_error" : status == 503 ? "server_busy" : status >= 500 ? "server_error"
                                                                                                          : "invalid_request_error";
  d.set("message", Json::str(msg));
  d.set("type", Json::str(type));
  d.set("param", Json());
  d.set("code", Json());
  e.set("error", std::move(d));
  return e.dump();
}

Json responses_to_chat(const Json& b, Json& items, std::string& system) {
  if (!b.is_obj()) throw ApiError(400, "the request body must be a JSON object");
  Json chat = Json::object();
  copy_fields(b, chat, {"temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty",
                        "seed", "stop", "stream", "parallel_tool_calls", "chat_template_kwargs", "mm_processor_kwargs",
                        "cache_prompt", "cache_prefix"});
  if (const Json* v = fld(b, "max_output_tokens")) chat.set("max_tokens", *v);
  if (const Json* v = fld(b, "background"); v && v->t == Json::Bool && v->b) throw ApiError(400, "background responses are not supported");
  if (const Json* r = fld(b, "reasoning")) {
    if (!r->is_obj()) throw ApiError(400, "reasoning must be an object");
    if (const Json* e = fld(*r, "effort")) chat.set("reasoning_effort", *e);
  }
  if (const Json* t = fld(b, "text")) {
    const Json* f = t->get("format");
    if (f && !f->is_null() && type_of(*f) != "text") throw ApiError(400, "text.format: only {\"type\": \"text\"} is supported");
  }
  if (const Json* tc = fld(b, "tool_choice")) {
    if (!(tc->is_str() && (tc->s == "auto" || tc->s == "none")))
      throw ApiError(400, "tool_choice: only \"auto\" and \"none\" are supported");
    chat.set("tool_choice", *tc);
  }
  if (const Json* tools = fld(b, "tools")) {
    if (!tools->is_arr()) throw ApiError(400, "tools must be a list");
    Json out = Json::array();
    for (const Json& t : tools->a) {
      if (type_of(t) != "function") throw ApiError(400, "tools: only function tools are supported (got '" + type_of(t) + "')");
      out.push(function_tool(str_of(t.get("name"), "tools[].name"), fld(t, "description"), fld(t, "parameters")));
    }
    if (!out.a.empty()) chat.set("tools", std::move(out));
  }
  system.clear();
  if (const Json* ins = fld(b, "instructions")) system = str_of(ins, "instructions");

  items = Json::array();
  const Json* input = fld(b, "input");
  if (!input) throw ApiError(400, "input is required");
  if (input->is_str()) {
    Json m = Json::object();
    m.set("role", Json::str("user"));
    m.set("content", Json::str(input->s));
    items.push(std::move(m));
    chat.set("messages", Json::array());
    return chat;
  }
  if (!input->is_arr()) throw ApiError(400, "input must be a string or a list of items");
  int open = -1;  // the assistant message that takes the next reasoning / text / function_call
  auto assistant = [&]() -> Json& {
    if (open < 0) {
      Json m = Json::object();
      m.set("role", Json::str("assistant"));
      m.set("content", Json::str(""));
      items.push(std::move(m));
      open = int(items.a.size()) - 1;
    }
    return items.a[size_t(open)];
  };
  for (const Json& it : input->a) {
    if (!it.is_obj()) throw ApiError(400, "input: items must be objects");
    std::string type = type_of(it);
    if (type.empty() && it.get("role")) type = "message";
    if (type == "message") {
      const std::string role = str_of(it.get("role"), "input[].role");
      const Json* content = it.get("content");
      if (!content) throw ApiError(400, "input: a message without content");
      if (role == "assistant") {
        append_str(assistant(), "content", responses_text(*content));
      } else if (role == "user" || role == "system" || role == "developer") {
        Json m = Json::object();
        m.set("role", Json::str(role));
        m.set("content", responses_parts(*content, "input message"));
        items.push(std::move(m));
        open = -1;
      } else {
        throw ApiError(400, "input: unsupported role '" + role + "'");
      }
    } else if (type == "reasoning") {
      std::string text;
      if (const Json* c = fld(it, "content"); c && c->is_arr())
        for (const Json& p : c->a)
          if (const Json* t = p.get("text"); t && t->is_str()) text += t->s;
      if (text.empty())
        if (const Json* s = fld(it, "summary"); s && s->is_arr())
          for (const Json& p : s->a)
            if (const Json* t = p.get("text"); t && t->is_str()) text += (text.empty() ? "" : "\n\n") + t->s;
      append_str(assistant(), "reasoning_content", text);
    } else if (type == "function_call") {
      Json& m = assistant();
      Json calls = m.get("tool_calls") ? *m.get("tool_calls") : Json::array();
      calls.push(tool_call(str_of(it.get("call_id"), "function_call.call_id"), str_of(it.get("name"), "function_call.name"),
                           Json::str(str_of(it.get("arguments"), "function_call.arguments"))));
      m.set("tool_calls", std::move(calls));
    } else if (type == "function_call_output") {
      const Json* out = it.get("output");
      if (!out) throw ApiError(400, "function_call_output needs output");
      Json m = Json::object();
      m.set("role", Json::str("tool"));
      m.set("tool_call_id", Json::str(str_of(it.get("call_id"), "function_call_output.call_id")));
      m.set("content", responses_parts(*out, "function_call_output"));
      items.push(std::move(m));
      open = -1;
    } else {
      throw ApiError(400, "input: unsupported item type '" + type + "'");
    }
  }
  chat.set("messages", Json::array());
  return chat;
}

Json messages_to_chat(const Json& b) {
  if (!b.is_obj()) throw ApiError(400, "the request body must be a JSON object");
  Json chat = Json::object();
  copy_fields(b, chat, {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "mm_processor_kwargs",
                        "cache_prompt", "cache_prefix"});
  if (const Json* v = fld(b, "max_tokens")) chat.set("max_tokens", *v);
  if (const Json* v = fld(b, "stop_sequences")) chat.set("stop", *v);
  // thinking: disabled -> off; enabled -> by budget; absent / adaptive -> the server's default
  if (const Json* th = fld(b, "thinking")) {
    const std::string t = type_of(*th);
    if (t == "disabled") {
      chat.set("reasoning_effort", Json::str("off"));
    } else if (t == "enabled") {
      const Json* bt = fld(*th, "budget_tokens");
      const double bud = bt && bt->t == Json::Number ? bt->num() : 16384;
      chat.set("reasoning_effort", Json::str(bud < 4096 ? "low" : bud < 32768 ? "high" : "xhigh"));
    } else if (t != "adaptive") {
      throw ApiError(400, "thinking.type must be enabled, disabled or adaptive");
    }
  }
  if (const Json* oc = fld(b, "output_config"))
    if (const Json* e = fld(*oc, "effort"); e && e->is_str())
      chat.set("reasoning_effort", Json::str(e->s == "max" ? "xhigh" : e->s == "medium" ? "high" : e->s));
  if (const Json* tc = fld(b, "tool_choice")) {
    const std::string t = type_of(*tc);
    if (t == "auto" || t == "none") chat.set("tool_choice", Json::str(t));
    else throw ApiError(400, "tool_choice: only {\"type\": \"auto\"} and {\"type\": \"none\"} are supported");
    if (const Json* d = fld(*tc, "disable_parallel_tool_use"); d && d->t == Json::Bool && d->b)
      chat.set("parallel_tool_calls", Json::boolean(false));
  }
  if (const Json* tools = fld(b, "tools")) {
    if (!tools->is_arr()) throw ApiError(400, "tools must be a list");
    Json out = Json::array();
    for (const Json& t : tools->a) {
      const std::string ty = type_of(t);
      if (!ty.empty() && ty != "custom") throw ApiError(400, "tools: server tools are not supported (got '" + ty + "')");
      out.push(function_tool(str_of(t.get("name"), "tools[].name"), fld(t, "description"), fld(t, "input_schema")));
    }
    if (!out.a.empty()) chat.set("tools", std::move(out));
  }

  Json msgs = Json::array();
  if (const Json* sys = fld(b, "system")) {
    std::string s;
    if (sys->is_str()) s = sys->s;
    else if (sys->is_arr())
      for (const Json& p : sys->a) s += (s.empty() ? "" : "\n") + str_of(p.get("text"), "system[].text");
    else throw ApiError(400, "system must be a string or a list of text blocks");
    Json m = Json::object();
    m.set("role", Json::str("system"));
    m.set("content", Json::str(s));
    msgs.push(std::move(m));
  }
  const Json* in = fld(b, "messages");
  if (!in || !in->is_arr() || in->a.empty()) throw ApiError(400, "messages: a non-empty list is required");
  auto image = [](const Json& blk) {
    const Json* src = blk.get("source");
    if (!src || !src->is_obj()) throw ApiError(400, "image: source is required");
    const std::string t = type_of(*src);
    if (t == "base64") return image_part("data:" + str_of(src->get("media_type"), "source.media_type") + ";base64," +
                                         str_of(src->get("data"), "source.data"));
    if (t == "url") return image_part(str_of(src->get("url"), "source.url"));
    throw ApiError(400, "image: unsupported source type '" + t + "'");
  };
  for (const Json& m : in->a) {
    const std::string role = str_of(m.get("role"), "messages[].role");
    const Json* content = m.get("content");
    if (!content) throw ApiError(400, "messages: a message without content");
    if (role == "user") {
      Json parts = Json::array();
      auto flush = [&] {
        if (parts.a.empty()) return;
        Json u = Json::object();
        u.set("role", Json::str("user"));
        u.set("content", std::move(parts));
        msgs.push(std::move(u));
        parts = Json::array();
      };
      if (content->is_str()) {
        parts.push(text_part(content->s));
      } else if (content->is_arr()) {
        for (const Json& blk : content->a) {
          const std::string t = type_of(blk);
          if (t == "text") {
            parts.push(text_part(str_of(blk.get("text"), "text")));
          } else if (t == "image") {
            parts.push(image(blk));
          } else if (t == "tool_result") {
            flush();
            Json tm = Json::object();
            tm.set("role", Json::str("tool"));
            tm.set("tool_call_id", Json::str(str_of(blk.get("tool_use_id"), "tool_result.tool_use_id")));
            const Json* c = fld(blk, "content");
            if (!c) {
              tm.set("content", Json::str(""));
            } else if (c->is_str()) {
              tm.set("content", Json::str(c->s));
            } else if (c->is_arr()) {
              Json tp = Json::array();
              for (const Json& x : c->a) {
                const std::string xt = type_of(x);
                if (xt == "text") tp.push(text_part(str_of(x.get("text"), "text")));
                else if (xt == "image") tp.push(image(x));
                else throw ApiError(400, "tool_result: unsupported content block '" + xt + "'");
              }
              tm.set("content", std::move(tp));
            } else {
              throw ApiError(400, "tool_result: content must be a string or a list of blocks");
            }
            msgs.push(std::move(tm));
          } else {
            throw ApiError(400, "user message: unsupported content block '" + t + "'");
          }
        }
      } else {
        throw ApiError(400, "content must be a string or a list of blocks");
      }
      flush();
    } else if (role == "assistant") {
      Json a = Json::object(), calls = Json::array();
      a.set("role", Json::str("assistant"));
      a.set("content", Json::str(""));
      if (content->is_str()) {
        a.set("content", Json::str(content->s));
      } else if (content->is_arr()) {
        for (const Json& blk : content->a) {
          const std::string t = type_of(blk);
          if (t == "text") append_str(a, "content", str_of(blk.get("text"), "text"));
          else if (t == "thinking") append_str(a, "reasoning_content", str_of(blk.get("thinking"), "thinking"));
          else if (t == "redacted_thinking") continue;
          else if (t == "tool_use") {
            const Json* input = blk.get("input");
            calls.push(tool_call(str_of(blk.get("id"), "tool_use.id"), str_of(blk.get("name"), "tool_use.name"),
                                 input && input->is_obj() ? *input : Json::object()));
          } else {
            throw ApiError(400, "assistant message: unsupported content block '" + t + "'");
          }
        }
      } else {
        throw ApiError(400, "content must be a string or a list of blocks");
      }
      if (!calls.a.empty()) a.set("tool_calls", std::move(calls));
      msgs.push(std::move(a));
    } else {
      throw ApiError(400, "messages: role must be user or assistant (got '" + role + "')");
    }
  }
  if (msgs.a.back().get("role")->s == "assistant")
    throw ApiError(400, "a last assistant message (prefill) is not supported");
  chat.set("messages", std::move(msgs));
  return chat;
}

Json assistant_message(const std::string& reasoning, const std::string& content, const std::vector<ReplyCall>& calls) {
  Json m = Json::object();
  m.set("role", Json::str("assistant"));
  m.set("content", Json::str(content));
  if (!reasoning.empty()) m.set("reasoning_content", Json::str(reasoning));
  if (!calls.empty()) {
    Json arr = Json::array();
    for (const ReplyCall& c : calls) arr.push(tool_call(c.id, c.name, Json::str(c.args)));
    m.set("tool_calls", std::move(arr));
  }
  return m;
}

std::string ReplyWriter::hex(int n) {
  static const char* h = "0123456789abcdef";
  std::string s;
  for (int i = 0; i < n; ++i) s += h[(*env.rng)() & 15];
  return s;
}

namespace {

// ---------------------------------------------------------------- Chat Completions

class ChatWriter : public ReplyWriter {
 public:
  explicit ChatWriter(WriterEnv e) : ReplyWriter(std::move(e)) {
    id_ = "chatcmpl-" + hex(24);
    created_ = (long long)std::time(nullptr);
  }
  std::string id() const override { return id_; }
  std::string call_id() override { return "call_" + hex(24); }
  void begin(const ReplyStart& s) override {
    st_ = s;
    if (!env.stream) return;
    put(env.stream_head);
    Json d = Json::object();
    d.set("role", Json::str("assistant"));
    d.set("content", Json::str(""));
    d.set("refusal", Json());
    chunk(std::move(d), nullptr);
  }
  void reasoning(const std::string& t) override {
    Json d = Json::object();
    d.set("reasoning_content", Json::str(t));
    chunk(std::move(d), nullptr);
  }
  void content(const std::string& t) override {
    Json d = Json::object();
    d.set("content", Json::str(t));
    chunk(std::move(d), nullptr);
  }
  void call(const ReplyCall& c) override {
    Json tc = tool_call(c.id, c.name, Json::str(c.args)), arr = Json::array(), d = Json::object();
    Json out = Json::object();
    out.set("index", Json::integer(ncalls_++));
    for (auto& [k, v] : tc.o) out.set(k, v);
    arr.push(std::move(out));
    d.set("tool_calls", std::move(arr));
    chunk(std::move(d), nullptr);
  }
  void end(const ReplyResult& r) override {
    Json usage = Json::object(), det = Json::object(), cdet = Json::object();
    usage.set("prompt_tokens", Json::integer(st_.prompt_tokens));
    usage.set("completion_tokens", Json::integer(r.completion_tokens));
    usage.set("total_tokens", Json::integer(st_.prompt_tokens + r.completion_tokens));
    det.set("cached_tokens", Json::integer(st_.cached_tokens));
    usage.set("prompt_tokens_details", std::move(det));
    cdet.set("reasoning_tokens", Json::integer(r.reasoning_tokens));
    usage.set("completion_tokens_details", std::move(cdet));
    if (env.stream) {
      chunk(Json::object(), r.finish.c_str());
      if (env.usage_chunk) {
        Json c = base("chat.completion.chunk");
        c.set("choices", Json::array());
        c.set("usage", usage);
        put("data: " + c.dump() + "\n\n");
      }
      put("data: [DONE]\n\n");
      return;
    }
    if (gone) return;
    Json msg = Json::object();
    msg.set("role", Json::str("assistant"));
    msg.set("content", r.content.empty() ? Json() : Json::str(r.content));
    msg.set("refusal", Json());
    if (st_.effort != "off") msg.set("reasoning_content", Json::str(r.reasoning));
    if (!r.calls.empty()) {
      Json arr = Json::array();
      for (const ReplyCall& c : r.calls) arr.push(tool_call(c.id, c.name, Json::str(c.args)));
      msg.set("tool_calls", std::move(arr));
    }
    Json resp = base("chat.completion"), ch = Json::object(), arr = Json::array();
    ch.set("index", Json::integer(0));
    ch.set("message", std::move(msg));
    ch.set("finish_reason", Json::str(r.finish));
    arr.push(std::move(ch));
    resp.set("choices", std::move(arr));
    resp.set("usage", std::move(usage));
    env.respond(200, resp.dump());
  }
  void stream_error(int status, const std::string& msg) override {
    put("data: " + api_error_body(Api::Chat, status, msg) + "\n\ndata: [DONE]\n\n");
  }

 private:
  Json base(const char* object) const {
    Json c = Json::object();
    c.set("id", Json::str(id_));
    c.set("object", Json::str(object));
    c.set("created", Json::integer(created_));
    c.set("model", Json::str(env.model));
    c.set("system_fingerprint", Json::str(env.fingerprint));
    return c;
  }
  void chunk(Json delta, const char* finish) {
    Json c = base("chat.completion.chunk"), ch = Json::object(), arr = Json::array();
    ch.set("index", Json::integer(0));
    ch.set("delta", std::move(delta));
    ch.set("finish_reason", finish ? Json::str(finish) : Json());
    arr.push(std::move(ch));
    c.set("choices", std::move(arr));
    put("data: " + c.dump() + "\n\n");
  }
  std::string id_;
  long long created_;
  ReplyStart st_;
  int ncalls_ = 0;
};

// ---------------------------------------------------------------- Responses

class ResponsesWriter : public ReplyWriter {
 public:
  explicit ResponsesWriter(WriterEnv e) : ReplyWriter(std::move(e)) {
    id_ = "resp_" + hex(32);
    created_ = (long long)std::time(nullptr);
  }
  std::string id() const override { return id_; }
  std::string call_id() override { return "call_" + hex(24); }
  void begin(const ReplyStart& s) override {
    st_ = s;
    if (!env.stream) return;
    put(env.stream_head);
    Json r = response("in_progress", Json::array(), nullptr, nullptr);
    event("response.created", obj("response", r));
    event("response.in_progress", obj("response", std::move(r)));
  }
  void reasoning(const std::string& t) override {
    if (kind_ != Kind::Reasoning) {
      close();
      open(Kind::Reasoning);
    }
    text_ += t;
    Json e = item_ref();
    e.set("content_index", Json::integer(0));
    e.set("delta", Json::str(t));
    event("response.reasoning_text.delta", std::move(e));
  }
  void content(const std::string& t) override {
    if (kind_ != Kind::Message) {
      close();
      open(Kind::Message);
    }
    text_ += t;
    Json e = item_ref();
    e.set("content_index", Json::integer(0));
    e.set("delta", Json::str(t));
    e.set("logprobs", Json::array());
    event("response.output_text.delta", std::move(e));
  }
  void call(const ReplyCall& c) override {
    close();
    item_id_ = "fc_" + hex(32);
    Json it = call_item(c, item_id_, "in_progress", "");
    Json e = Json::object();
    e.set("output_index", Json::integer(int(output_.a.size())));
    e.set("item", it);
    event("response.output_item.added", std::move(e));
    Json d = item_ref();
    d.set("delta", Json::str(c.args));
    event("response.function_call_arguments.delta", std::move(d));
    Json dn = item_ref();
    dn.set("name", Json::str(c.name));
    dn.set("arguments", Json::str(c.args));
    event("response.function_call_arguments.done", std::move(dn));
    done_item(call_item(c, item_id_, "completed", c.args));
  }
  void end(const ReplyResult& r) override {
    const bool incomplete = r.finish == "length";
    Json usage = usage_of(r);
    if (env.stream) {
      close();
      Json resp = response(incomplete ? "incomplete" : "completed", output_, &usage, incomplete ? "max_output_tokens" : nullptr);
      event(incomplete ? "response.incomplete" : "response.completed", obj("response", std::move(resp)));
      return;
    }
    if (gone) return;
    Json out = Json::array();
    if (!r.reasoning.empty()) out.push(reasoning_item("rs_" + hex(32), r.reasoning));
    if (!r.content.empty() || r.calls.empty()) out.push(message_item("msg_" + hex(32), r.content, "completed"));
    for (const ReplyCall& c : r.calls) out.push(call_item(c, "fc_" + hex(32), "completed", c.args));
    env.respond(200, response(incomplete ? "incomplete" : "completed", std::move(out), &usage,
                              incomplete ? "max_output_tokens" : nullptr)
                         .dump());
  }
  void stream_error(int status, const std::string& msg) override {
    Json e = Json::object();
    e.set("code", Json::str(status >= 500 ? "server_error" : "invalid_request_error"));
    e.set("message", Json::str(msg));
    e.set("param", Json());
    event("error", std::move(e));
    Json err = Json::object();
    err.set("code", Json::str(status >= 500 ? "server_error" : "invalid_request"));
    err.set("message", Json::str(msg));
    Json resp = response("failed", output_, nullptr, nullptr);
    resp.set("error", std::move(err));
    event("response.failed", obj("response", std::move(resp)));
  }

 private:
  enum class Kind { None, Reasoning, Message };
  static Json obj(const char* k, Json v) {
    Json o = Json::object();
    o.set(k, std::move(v));
    return o;
  }
  void event(const char* type, Json data) {
    Json e = Json::object();
    e.set("type", Json::str(type));
    for (auto& [k, v] : data.o) e.set(k, std::move(v));
    e.set("sequence_number", Json::integer(seq_++));
    put(std::string("event: ") + type + "\ndata: " + e.dump() + "\n\n");
  }
  Json item_ref() const {
    Json e = Json::object();
    e.set("item_id", Json::str(item_id_));
    e.set("output_index", Json::integer(int(output_.a.size())));
    return e;
  }
  static Json text_part_of(const char* type, const std::string& t) {
    Json p = Json::object();
    p.set("type", Json::str(type));
    p.set("text", Json::str(t));
    if (std::string(type) == "output_text") {
      p.set("annotations", Json::array());
      p.set("logprobs", Json::array());
    }
    return p;
  }
  static Json reasoning_item(const std::string& id, const std::string& text) {
    Json it = Json::object(), c = Json::array();
    it.set("id", Json::str(id));
    it.set("type", Json::str("reasoning"));
    it.set("summary", Json::array());
    c.push(text_part_of("reasoning_text", text));
    it.set("content", std::move(c));
    it.set("status", Json::str("completed"));
    return it;
  }
  static Json message_item(const std::string& id, const std::string& text, const char* status) {
    Json it = Json::object(), c = Json::array();
    it.set("id", Json::str(id));
    it.set("type", Json::str("message"));
    it.set("status", Json::str(status));
    it.set("role", Json::str("assistant"));
    if (std::string(status) == "completed") c.push(text_part_of("output_text", text));
    it.set("content", std::move(c));
    return it;
  }
  static Json call_item(const ReplyCall& c, const std::string& id, const char* status, const std::string& args) {
    Json it = Json::object();
    it.set("id", Json::str(id));
    it.set("type", Json::str("function_call"));
    it.set("status", Json::str(status));
    it.set("call_id", Json::str(c.id));
    it.set("name", Json::str(c.name));
    it.set("arguments", Json::str(args));
    return it;
  }
  void open(Kind k) {
    kind_ = k, text_.clear();
    const bool r = k == Kind::Reasoning;
    item_id_ = (r ? "rs_" : "msg_") + hex(32);
    Json it;
    if (r) {
      it = Json::object();
      it.set("id", Json::str(item_id_));
      it.set("type", Json::str("reasoning"));
      it.set("summary", Json::array());
      it.set("content", Json::array());
      it.set("status", Json::str("in_progress"));
    } else {
      it = message_item(item_id_, "", "in_progress");
    }
    Json e = Json::object();
    e.set("output_index", Json::integer(int(output_.a.size())));
    e.set("item", std::move(it));
    event("response.output_item.added", std::move(e));
    Json p = item_ref();
    p.set("content_index", Json::integer(0));
    p.set("part", text_part_of(r ? "reasoning_text" : "output_text", ""));
    event("response.content_part.added", std::move(p));
  }
  void close() {
    if (kind_ == Kind::None) return;
    const bool r = kind_ == Kind::Reasoning;
    Json d = item_ref();
    d.set("content_index", Json::integer(0));
    d.set("text", Json::str(text_));
    if (!r) d.set("logprobs", Json::array());
    event(r ? "response.reasoning_text.done" : "response.output_text.done", std::move(d));
    Json p = item_ref();
    p.set("content_index", Json::integer(0));
    p.set("part", text_part_of(r ? "reasoning_text" : "output_text", text_));
    event("response.content_part.done", std::move(p));
    done_item(r ? reasoning_item(item_id_, text_) : message_item(item_id_, text_, "completed"));
    kind_ = Kind::None;
  }
  void done_item(Json it) {
    Json e = Json::object();
    e.set("output_index", Json::integer(int(output_.a.size())));
    e.set("item", it);
    event("response.output_item.done", std::move(e));
    output_.push(std::move(it));
  }
  Json usage_of(const ReplyResult& r) const {
    Json u = Json::object(), in = Json::object(), out = Json::object();
    u.set("input_tokens", Json::integer(st_.prompt_tokens));
    in.set("cached_tokens", Json::integer(st_.cached_tokens));
    u.set("input_tokens_details", std::move(in));
    u.set("output_tokens", Json::integer(r.completion_tokens));
    out.set("reasoning_tokens", Json::integer(r.reasoning_tokens));
    u.set("output_tokens_details", std::move(out));
    u.set("total_tokens", Json::integer(st_.prompt_tokens + r.completion_tokens));
    return u;
  }
  Json response(const char* status, Json output, const Json* usage, const char* incomplete) const {
    const Json& q = *env.request;
    auto echo = [&](const char* k, Json dflt) { return fld(q, k) ? *fld(q, k) : dflt; };
    Json r = Json::object();
    r.set("id", Json::str(id_));
    r.set("object", Json::str("response"));
    r.set("created_at", Json::integer(created_));
    r.set("status", Json::str(status));
    r.set("background", Json::boolean(false));
    r.set("error", Json());
    if (incomplete) {
      Json d = Json::object();
      d.set("reason", Json::str(incomplete));
      r.set("incomplete_details", std::move(d));
    } else {
      r.set("incomplete_details", Json());
    }
    r.set("instructions", echo("instructions", Json()));
    r.set("max_output_tokens", echo("max_output_tokens", Json()));
    r.set("model", Json::str(env.model));
    r.set("output", std::move(output));
    r.set("parallel_tool_calls", echo("parallel_tool_calls", Json::boolean(true)));
    r.set("previous_response_id", echo("previous_response_id", Json()));
    Json rs = Json::object();
    rs.set("effort", Json::str(st_.effort));
    rs.set("summary", Json());
    r.set("reasoning", std::move(rs));
    r.set("store", echo("store", Json::boolean(true)));
    r.set("temperature", Json::number(std::round(double(st_.temperature) * 1e4) / 1e4));
    Json fmt = Json::object(), tx = Json::object();
    fmt.set("type", Json::str("text"));
    tx.set("format", std::move(fmt));
    r.set("text", std::move(tx));
    r.set("tool_choice", echo("tool_choice", Json::str("auto")));
    r.set("tools", echo("tools", Json::array()));
    r.set("top_p", Json::number(std::round(double(st_.top_p) * 1e4) / 1e4));
    r.set("truncation", Json::str("disabled"));
    r.set("usage", usage ? *usage : Json());
    r.set("user", echo("user", Json()));
    r.set("metadata", echo("metadata", Json::object()));
    return r;
  }
  std::string id_, item_id_, text_;
  long long created_;
  ReplyStart st_;
  Kind kind_ = Kind::None;
  Json output_ = Json::array();
  int seq_ = 0;
};

// ---------------------------------------------------------------- Anthropic Messages

class MessagesWriter : public ReplyWriter {
 public:
  explicit MessagesWriter(WriterEnv e) : ReplyWriter(std::move(e)) { id_ = "msg_" + hex(24); }
  std::string id() const override { return id_; }
  std::string call_id() override { return "toolu_" + hex(24); }
  void begin(const ReplyStart& s) override {
    st_ = s;
    if (!env.stream) return;
    put(env.stream_head);
    Json m = message(Json::array(), nullptr, Json(), 0);
    Json e = Json::object();
    e.set("message", std::move(m));
    event("message_start", std::move(e));
  }
  void reasoning(const std::string& t) override {
    if (kind_ != Kind::Thinking) {
      close();
      Json b = Json::object();
      b.set("type", Json::str("thinking"));
      b.set("thinking", Json::str(""));
      b.set("signature", Json::str(""));
      start(std::move(b), Kind::Thinking);
    }
    Json d = Json::object();
    d.set("type", Json::str("thinking_delta"));
    d.set("thinking", Json::str(t));
    delta(std::move(d));
  }
  void content(const std::string& t) override {
    if (kind_ != Kind::Text) {
      close();
      Json b = Json::object();
      b.set("type", Json::str("text"));
      b.set("text", Json::str(""));
      start(std::move(b), Kind::Text);
    }
    Json d = Json::object();
    d.set("type", Json::str("text_delta"));
    d.set("text", Json::str(t));
    delta(std::move(d));
  }
  void call(const ReplyCall& c) override {
    close();
    Json b = Json::object();
    b.set("type", Json::str("tool_use"));
    b.set("id", Json::str(c.id));
    b.set("name", Json::str(c.name));
    b.set("input", Json::object());
    start(std::move(b), Kind::Tool);
    Json d = Json::object();
    d.set("type", Json::str("input_json_delta"));
    d.set("partial_json", Json::str(c.args));
    delta(std::move(d));
    close();
  }
  void end(const ReplyResult& r) override {
    const std::string reason = !r.calls.empty() ? "tool_use" : r.finish == "length" ? "max_tokens"
                               : !r.stop_string.empty()                             ? "stop_sequence"
                                                                                    : "end_turn";
    const Json seq = r.stop_string.empty() ? Json() : Json::str(r.stop_string);
    if (env.stream) {
      close();
      Json e = Json::object(), d = Json::object(), u = Json::object();
      d.set("stop_reason", Json::str(reason));
      d.set("stop_sequence", seq);
      e.set("delta", std::move(d));
      u.set("output_tokens", Json::integer(r.completion_tokens));
      e.set("usage", std::move(u));
      event("message_delta", std::move(e));
      event("message_stop", Json::object());
      return;
    }
    if (gone) return;
    Json content = Json::array();
    if (!r.reasoning.empty()) {
      Json b = Json::object();
      b.set("type", Json::str("thinking"));
      b.set("thinking", Json::str(r.reasoning));
      b.set("signature", Json::str(""));
      content.push(std::move(b));
    }
    if (!r.content.empty()) {
      Json b = Json::object();
      b.set("type", Json::str("text"));
      b.set("text", Json::str(r.content));
      content.push(std::move(b));
    }
    for (const ReplyCall& c : r.calls) {
      Json b = Json::object();
      b.set("type", Json::str("tool_use"));
      b.set("id", Json::str(c.id));
      b.set("name", Json::str(c.name));
      Json in;
      try {
        in = Json::parse(c.args);
      } catch (const std::exception&) {
        in = Json::object();
      }
      b.set("input", in.is_obj() ? std::move(in) : Json::object());
      content.push(std::move(b));
    }
    const std::string rs = reason;
    env.respond(200, message(std::move(content), rs.c_str(), seq, r.completion_tokens).dump());
  }
  void stream_error(int status, const std::string& msg) override {
    put("event: error\ndata: " + api_error_body(Api::Messages, status, msg) + "\n\n");
  }

 private:
  enum class Kind { None, Thinking, Text, Tool };
  void event(const char* type, Json data) {
    Json e = Json::object();
    e.set("type", Json::str(type));
    for (auto& [k, v] : data.o) e.set(k, std::move(v));
    put(std::string("event: ") + type + "\ndata: " + e.dump() + "\n\n");
  }
  void start(Json block, Kind k) {
    Json e = Json::object();
    e.set("index", Json::integer(index_));
    e.set("content_block", std::move(block));
    event("content_block_start", std::move(e));
    kind_ = k;
  }
  void delta(Json d) {
    Json e = Json::object();
    e.set("index", Json::integer(index_));
    e.set("delta", std::move(d));
    event("content_block_delta", std::move(e));
  }
  void close() {
    if (kind_ == Kind::None) return;
    if (kind_ == Kind::Thinking) {
      Json d = Json::object();
      d.set("type", Json::str("signature_delta"));
      d.set("signature", Json::str(""));
      delta(std::move(d));
    }
    Json e = Json::object();
    e.set("index", Json::integer(index_++));
    event("content_block_stop", std::move(e));
    kind_ = Kind::None;
  }
  Json message(Json content, const char* stop_reason, Json stop_seq, int out_tokens) const {
    Json m = Json::object(), u = Json::object();
    m.set("id", Json::str(id_));
    m.set("type", Json::str("message"));
    m.set("role", Json::str("assistant"));
    m.set("model", Json::str(env.model));
    m.set("content", std::move(content));
    m.set("stop_reason", stop_reason ? Json::str(stop_reason) : Json());
    m.set("stop_sequence", std::move(stop_seq));
    u.set("input_tokens", Json::integer(st_.prompt_tokens - st_.cached_tokens));
    u.set("cache_creation_input_tokens", Json::integer(0));
    u.set("cache_read_input_tokens", Json::integer(st_.cached_tokens));
    u.set("output_tokens", Json::integer(out_tokens));
    m.set("usage", std::move(u));
    return m;
  }
  std::string id_;
  ReplyStart st_;
  Kind kind_ = Kind::None;
  int index_ = 0;
};

}  // namespace

std::unique_ptr<ReplyWriter> make_writer(Api api, WriterEnv env) {
  switch (api) {
    case Api::Responses: return std::make_unique<ResponsesWriter>(std::move(env));
    case Api::Messages: return std::make_unique<MessagesWriter>(std::move(env));
    default: return std::make_unique<ChatWriter>(std::move(env));
  }
}

}  // namespace xe
