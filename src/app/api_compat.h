// api_compat.h - the three request / response shapes of the server:
//   /v1/chat/completions (OpenAI Chat Completions), /v1/responses (OpenAI Responses),
//   /v1/messages (Anthropic Messages).
// A Responses or Messages request is turned into a Chat Completions body (messages, tools, sampling)
// that the server renders as before; the reply goes out through a ReplyWriter of the request's API.
#pragma once

#include <functional>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "host/api_json.h"

namespace xe {

enum class Api { Chat, Responses, Messages, CountTokens };

// a request error: HTTP status and message (the server writes it in the API's error shape)
struct ApiError : std::runtime_error {
  int status;
  ApiError(int st, const std::string& m) : std::runtime_error(m), status(st) {}
};

// The error body of each API.
std::string api_error_body(Api api, int status, const std::string& msg);

// Request -> Chat Completions body. Responses: the conversation items only (no instructions), so a
// stored conversation can go before them (previous_response_id); `system` gets the instructions.
Json responses_to_chat(const Json& b, Json& items, std::string& system);
Json messages_to_chat(const Json& b);  // /v1/messages and /v1/messages/count_tokens

// The assistant turn of a reply as a Chat Completions message (reasoning_content, content, tool_calls).
struct ReplyCall {
  std::string id, name, args;  // args: JSON text
};
Json assistant_message(const std::string& reasoning, const std::string& content, const std::vector<ReplyCall>& calls);

struct ReplyStart {
  int prompt_tokens = 0, cached_tokens = 0;
  float temperature = 1.f, top_p = 1.f;
  std::string effort;  // off, low, high, xhigh
};

struct ReplyResult {
  std::string reasoning, content;
  std::vector<ReplyCall> calls;
  std::string finish;       // stop, length, tool_calls
  std::string stop_string;  // the stop string that ended the reply ("" if none)
  int completion_tokens = 0, reasoning_tokens = 0;
};

struct WriterEnv {
  bool stream = false;
  bool usage_chunk = false;  // Chat: stream_options.include_usage
  std::string model, fingerprint;
  const Json* request = nullptr;          // the request as sent (Responses echoes some fields)
  std::string stream_head;                // the HTTP head of an SSE reply
  std::function<bool(const std::string&)> send;           // bytes to the client; false: it is gone
  std::function<void(int, const std::string&)> respond;   // a whole JSON response (status, body)
  std::mt19937_64* rng = nullptr;                          // ids
};

class ReplyWriter {
 public:
  explicit ReplyWriter(WriterEnv e) : env(std::move(e)) {}
  virtual ~ReplyWriter() = default;
  virtual std::string call_id() = 0;  // a new tool call id
  virtual void begin(const ReplyStart& s) = 0;  // stream: the head and the opening events
  virtual void reasoning(const std::string& t) = 0;  // stream deltas (non-empty)
  virtual void content(const std::string& t) = 0;
  virtual void call(const ReplyCall& c) = 0;
  virtual void end(const ReplyResult& r) = 0;  // stream: the closing events; else the response
  virtual void stream_error(int status, const std::string& msg) = 0;  // after begin()
  virtual std::string id() const = 0;  // the response's id
  bool gone = false;  // the client went away (a send failed)

 protected:
  bool put(const std::string& bytes) {
    if (!gone && !env.send(bytes)) gone = true;
    return !gone;
  }
  std::string hex(int n);
  WriterEnv env;
};

std::unique_ptr<ReplyWriter> make_writer(Api api, WriterEnv env);

}  // namespace xe
