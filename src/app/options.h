// options.h - the command line of the triskelor executable.
#pragma once

#include <string>
#include <vector>

#include "model/qwen4.h"
#include "server.h"

namespace xe {

enum class Mode {
  Chat,      // interactive chat in the terminal
  Serve,     // HTTP API server
  Generate,  // greedy decoding of token ids (tests, benchmarks)
  Perplexity,
};

struct AppOptions {
  Mode mode = Mode::Generate;
  bool exit_ok = false;  // --help or --version handled
  std::string model_dir;  // a .myllm export

  Qwen4Options model;
  ServerOptions server;  // server.chat holds the chat options

  // Devices
  std::string npu_dir;  // compiled NPU designs (src/kernels_npu); empty: no NPU
  int npu_slots = 0;    // expert slots in RAM; 0: as many as fit (runtime.cpp)
  int npu_cols = 5;     // experts per layer decoded on the NPU (design ffnx<N>); the rest run on the CPU
  bool prefetch = true;  // read the next layer's likely experts ahead
  int prefetch_k = 8;

  // Generate
  std::vector<int> ids;
  int decode = 0;               // greedy tokens after the prompt
  std::string dump;             // write traced tensors here (compare with tools/ref_model.py)
  std::string layers = "all";   // layers to dump: all, none or a list "0,3"

  // Perplexity
  std::vector<std::string> ppl_files;
  std::string ppl_out = "ppl_out";
  int ppl_every = 8;    // keep the log-probabilities of every n-th position
  bool hidden = false;  // also save the last layer's output
};

// Comma-separated integers.
std::vector<int> parse_list(const std::string& s);
// The same from a file; empty if it cannot be read.
std::vector<int> read_ids(const std::string& path);

void print_usage(const char* exe);
void print_version();

// False (after printing why) on a bad command line; sets exit_ok on --help/--version.
bool parse_options(int argc, char** argv, AppOptions& o);

}  // namespace xe
