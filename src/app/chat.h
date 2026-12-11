// chat.h - interactive chat on a Qwen4Model (triskelor --chat): Qwen4 chat template, multi-turn
// (the model's state is kept between turns; a turn feeds only its new tokens), streaming output,
// sampling (temperature / top-k / top-p / min-p / presence and repetition penalties) and, with
// --mtp, speculative sampling with the MTP head (exact: accept min(1, p/q), else the residual).
#pragma once

#include <cstdint>
#include <string>

namespace xe {
class Qwen4Model;

struct ChatOptions {
  std::string tokenizer;      // tokenizer.json
  std::string effort = "high";  // reasoning effort: off, low, high, xhigh
  std::string system;         // extra system message
  bool mtp = false;           // speculative decoding with the MTP head (the model must load it)
  int mtp_k = 3;              // MTP drafts per verify pass (at most 3)
  float mtp_temp = 2.f;        // MTP drafts only for a temperature <= this (above: plain steps, MTP rows batched);
                               // drafts win or tie at temperatures 0..1 (docs/performance.md), so by default always
  float mtp_p = 0.5f;         // a further draft only while the MTP's top probability is >= this
  bool show_think = true;     // print the reasoning (dimmed)
  int max_tokens = 0;         // per reply; 0: until the context is full
  // sampling; < 0: the model card's value for the effort (thinking / not)
  float temp = -1, top_p = -1, min_p = -1, presence = -1, rep = -1;
  int top_k = -1;
  uint64_t seed = 0;  // 0: from the clock
  std::string input;  // file of user turns (one per line) instead of the console, for tests
  std::string myllm;  // model directory (vision.json / vision.bin for /image)
  int image_max_pixels = 1024 * 1024;  // images are resized to at most this many pixels (1024 px = 1 token)
  // videos: pixel budget over all sampled frames (video_preprocessor_config longest_edge; 2048 px = 1 token)
  long long video_max_pixels = 25165824;
  bool vision_keep = false;  // keep the vision encoder (~0.9 GB) loaded between images
  double video_fps = 2.0;  // frames sampled per second (Qwen3VLVideoProcessor fps)
};

int run_chat(Qwen4Model& model, const ChatOptions& o);

}  // namespace xe
