// chat_template.h - the Qwen4 chat encoding from OpenAI-style messages, and the parsing of replies.
//
// render(): Qwen4ChatEncoder.encode + to_tokens of the model's encoding_qwen4.py (re-implemented from
// its source, which is not run): roles system / developer (as system) / user / assistant / tool,
// content as a string or parts (text, image / image_url, video / video_url), assistant
// reasoning_content (or reasoning), tool_calls (arguments as a JSON string, an object or a list of
// objects), tools (the "# Tools" block in the first system turn), reasoning effort and
// preserve_thinking, tool results reordered by tool_call_id. Every segment is tokenized on its own;
// control tokens come only from the protocol (message text never becomes one).
//
// parse_tool_call(): one <tool_call> body as parse_assistant_response_ids reads it, with the
// arguments typed by the tool's JSON schema like the model's SGLang detector (qwen4_detector.py),
// as the JSON text json.dumps(arguments, ensure_ascii=False) gives.
#pragma once

#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "api_json.h"

namespace xe {
class Tokenizer;

// a request the template cannot render (the API answers 400)
struct TemplateError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// THINKING_MAPPING of the encoder: (enable_thinking, reasoning_effort) -> effort; nulls take dflt
std::string resolve_effort(const Json* enable_thinking, const Json* reasoning_effort, const std::string& dflt);

struct MediaRef {
  bool video = false;
  const Json* part = nullptr;  // the content part ({"type": "image_url", ...})
};

class ChatTemplate {
 public:
  explicit ChatTemplate(const Tokenizer& tok);

  struct Options {
    std::string effort = "high";  // off, low, high, xhigh
    bool preserve_thinking = true;
    bool generation_prompt = true;
  };
  // expand(i, media, out): the tokens that replace the one <|image_pad|> / <|video_pad|> of media i
  // (in placeholder order); without it the pad stays single (the tokenizer's own ids)
  using Expand = std::function<void(int, const MediaRef&, std::vector<int>&)>;
  std::vector<int> render(const Json& messages, const Json* tools, const Options& o, const Expand& expand = nullptr) const;

  // tools as the encoder writes them ({"type": "function", "function": {...}})
  static std::vector<Json> normalize_tools(const Json* tools);

  int im_start, im_end, eot, think, think_end, tool_call, tool_call_end, vision_start, vision_end, image_pad, video_pad;

 private:
  const Tokenizer& tok_;
  std::vector<std::pair<std::string, int>> specials_;
};

// The text between <tool_call> and </tool_call> -> name and arguments (JSON text). False if the
// markup is not <function=...> ... </function> or the name is empty (the call is dropped).
bool parse_tool_call(const std::string& inner, const std::vector<Json>& tools, std::string& name, std::string& arguments);

// Python str.strip() on UTF-8 text
std::string py_strip(const std::string& s, bool left = true, bool right = true);

}  // namespace xe
