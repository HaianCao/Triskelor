// server.h - an OpenAI-compatible HTTP server on a Qwen4Model (triskelor --serve):
//   POST /v1/chat/completions (stream or not), GET /v1/models, GET /health.
// One model, one request at a time: requests wait in a FIFO queue (--max-queue, then 503).
// The prompt is the model's chat encoding of the messages (host/chat_template.h), tools
// included; replies come back as reasoning_content, content and tool_calls (the client runs the
// tools: the server only formats and parses them). Images and videos come as data: URLs (or local
// paths with --allow-files); remote URLs are not fetched.
// The state of the last conversation stays in RAM: a request that continues it feeds only its new
// tokens (or goes back to the end of the previous prompt when the history it sends differs from
// the tokens of the reply); anything else starts from an empty state.
#pragma once

#include <string>

#include "chat.h"

namespace xe {
class Qwen4Model;

struct ServerOptions {
  ChatOptions chat;  // tokenizer, effort (default), mtp, seed, max_tokens, image / video options, myllm
  std::string host = "127.0.0.1";
  int port = 8000;
  std::string api_key;  // non-empty: requests need "Authorization: Bearer <key>"
  std::string model_name = "qwen4-35b-a3b";
  int max_queue = 16;        // requests waiting beyond the running one
  bool allow_files = false;  // media given as local paths / file:// URLs
  // non-empty: Access-Control-Allow-Origin for browser clients ("*" or one origin), and OPTIONS
  // preflights answered. Off by default: any page open in a browser could otherwise use the server.
  std::string cors;
};

int run_server(Qwen4Model& model, const ServerOptions& o);

}  // namespace xe
