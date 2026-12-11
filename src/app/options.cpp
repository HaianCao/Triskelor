#include "options.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

namespace xe {

std::vector<int> parse_list(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');)
    if (t.find_first_of("0123456789") != std::string::npos) v.push_back(std::atoi(t.c_str()));
  return v;
}

std::vector<int> read_ids(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return parse_list(std::string(std::istreambuf_iterator<char>(f), {}));
}

void print_version() {
#ifndef TRISKELOR_VERSION
#define TRISKELOR_VERSION "1.0.0"
#endif
#ifdef XE_HAVE_NPU
  constexpr const char* kBackends = "AVX-512, D3D12, XRT/NPU";
#else
  constexpr const char* kBackends = "AVX-512, D3D12";
#endif
  std::printf("triskelor %s (%s)\n", TRISKELOR_VERSION, kBackends);
}

void print_usage(const char* exe) {
  std::printf(
      "usage: %s <model dir> <mode> [options]\n"
      "\n"
      "modes\n"
      "  --chat                 interactive chat in the terminal\n"
      "  --serve                OpenAI / Anthropic compatible HTTP server\n"
      "  --ids a,b,c | @FILE    run a prompt of token ids, then --decode N greedy tokens\n"
      "  --ppl FILE...          perplexity over token id files\n"
      "\n"
      "engine\n"
      "  --npu DIR              compiled NPU designs; without it everything runs on CPU and iGPU\n"
      "  --npu-slots N          expert cache slots (default: as many as fit)\n"
      "  --npu-cols N           experts per layer decoded on the NPU (default 5)\n"
      "  --max-ctx N            context length (default 16384 for chat and server, else 4096)\n"
      "  --threads N            CPU threads (default 8)\n"
      "  --mtp                  speculative decoding with the model's MTP head\n"
      "  --kv16                 K/V cache in bf16 instead of int8\n"
      "  --chunk N              prefill chunk size in tokens\n"
      "  --exact                float CPU path that matches the reference model\n"
      "  --no-prefetch          do not read next-layer experts ahead\n"
      "  --prefetch-k N         experts read ahead per layer (default 8)\n"
      "\n"
      "chat and server\n"
      "  --tokenizer FILE       tokenizer.json (default: <model dir>/tokenizer.json)\n"
      "  --effort LEVEL         reasoning effort: off, low, high (default), xhigh\n"
      "  --system TEXT          system message\n"
      "  --temp --top-p --top-k --min-p --presence --rep --seed    sampling\n"
      "  --max-tokens N         limit per reply\n"
      "  --mtp-k N              drafts per verify pass, 1-3 (default 3)\n"
      "  --mtp-p P              draft further only while the MTP is this sure (default 0.5)\n"
      "  --mtp-temp T           draft only up to this temperature (default 2)\n"
      "  --hide-think           do not print the reasoning (chat)\n"
      "  --input FILE           read the user turns from a file (chat)\n"
      "  --image-max-pixels N, --video-max-pixels N, --video-fps F, --vision-keep\n"
      "\n"
      "server\n"
      "  --host ADDR            default 127.0.0.1\n"
      "  --port N               default 8000\n"
      "  --api-key KEY          require it (or set XE_API_KEY)\n"
      "  --model-name NAME      name reported to clients\n"
      "  --max-queue N          waiting requests before 503 (default 16)\n"
      "  --allow-files          accept local paths for images and videos\n"
      "  --cors ORIGIN          allow browser clients from ORIGIN\n"
      "\n"
      "evaluation\n"
      "  --dump DIR, --layers all|none|LIST     write traced tensors (--ids)\n"
      "  --out DIR, --every N, --hidden         outputs of --ppl\n"
      "\n"
      "info\n"
      "  -h, --help             show this help message and exit\n"
      "  -v, --version          show version and enabled backends\n",
      exe);
}

bool parse_options(int argc, char** argv, AppOptions& o) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
      print_usage(argv[0]);
      o.exit_ok = true;
      return false;
    }
    if (std::strcmp(argv[i], "-v") == 0 || std::strcmp(argv[i], "--version") == 0) {
      print_version();
      o.exit_ok = true;
      return false;
    }
  }
  if (argc < 3) {
    print_usage(argv[0]);
    return false;
  }
  o.model_dir = argv[1];
  o.model.kv_q8 = true;  // int8 K/V: half the memory of bf16, perplexity +0.2% at 9k tokens
  ServerOptions& so = o.server;
  ChatOptions& co = so.chat;
  bool chat = false, serve = false, max_ctx_given = false, chunk_given = false;

  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    auto num = [&]() { return std::atoi(next().c_str()); };
    auto real = [&]() { return float(std::atof(next().c_str())); };

    // modes
    if (a == "--chat") chat = true;
    else if (a == "--serve") serve = true;
    else if (a == "--ids") {
      const std::string v = next();
      o.ids = v.size() > 1 && v[0] == '@' ? read_ids(v.substr(1)) : parse_list(v);
    } else if (a == "--ppl") {
      while (i + 1 < argc && argv[i + 1][0] != '-') o.ppl_files.push_back(argv[++i]);
    }
    // engine
    else if (a == "--npu") o.npu_dir = next();
    else if (a == "--npu-slots") o.npu_slots = num();
    else if (a == "--npu-cols") o.npu_cols = num();
    else if (a == "--max-ctx") o.model.max_ctx = num(), max_ctx_given = true;
    else if (a == "--threads") o.model.threads = num();
    else if (a == "--mtp") co.mtp = true, o.model.mtp = true;
    else if (a == "--kv16") o.model.kv_q8 = false;
    else if (a == "--chunk") o.model.chunk = num(), chunk_given = true;
    else if (a == "--exact") o.model.exact = true;
    else if (a == "--no-prefetch") o.prefetch = false;
    else if (a == "--prefetch-k") o.prefetch = true, o.prefetch_k = num();
    // chat and server
    else if (a == "--tokenizer") co.tokenizer = next();
    else if (a == "--effort") co.effort = next();
    else if (a == "--system") co.system = next();
    else if (a == "--temp") co.temp = real();
    else if (a == "--top-p") co.top_p = real();
    else if (a == "--top-k") co.top_k = num();
    else if (a == "--min-p") co.min_p = real();
    else if (a == "--presence") co.presence = real();
    else if (a == "--rep") co.rep = real();
    else if (a == "--seed") co.seed = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--max-tokens") co.max_tokens = num();
    else if (a == "--mtp-k") co.mtp_k = std::clamp(num(), 1, 3);  // a verify pass takes at most 4 tokens
    else if (a == "--mtp-p") co.mtp_p = real();
    else if (a == "--mtp-temp") co.mtp_temp = real();
    else if (a == "--hide-think") co.show_think = false;
    else if (a == "--input") co.input = next();
    else if (a == "--image-max-pixels") co.image_max_pixels = num();
    else if (a == "--video-max-pixels") co.video_max_pixels = std::atoll(next().c_str());
    else if (a == "--video-fps") co.video_fps = std::atof(next().c_str());
    else if (a == "--vision-keep") co.vision_keep = true;
    // server
    else if (a == "--host") so.host = next();
    else if (a == "--port") so.port = num();
    else if (a == "--api-key") so.api_key = next();
    else if (a == "--model-name") so.model_name = next();
    else if (a == "--max-queue") so.max_queue = num();
    else if (a == "--allow-files") so.allow_files = true;
    else if (a == "--cors") so.cors = next();
    // evaluation
    else if (a == "--decode") o.decode = num();
    else if (a == "--dump") o.dump = next();
    else if (a == "--layers") o.layers = next();
    else if (a == "--out") o.ppl_out = next();
    else if (a == "--every") o.ppl_every = num();
    else if (a == "--hidden") o.hidden = true;
    else {
      std::fprintf(stderr, "unknown argument %s (run without arguments for help)\n", a.c_str());
      return false;
    }
  }

  o.mode = serve ? Mode::Serve : chat ? Mode::Chat : !o.ppl_files.empty() ? Mode::Perplexity : Mode::Generate;
  if (o.mode == Mode::Serve || o.mode == Mode::Chat) {
    if (!max_ctx_given) o.model.max_ctx = 16384;
    if (!chunk_given) o.model.chunk = 2048;
  } else if (o.mode == Mode::Generate) {
    if (o.ids.empty()) {
      std::fprintf(stderr, "choose a mode: --chat, --serve, --ids or --ppl\n");
      return false;
    }
    // the prompt in one chunk: every expert is read once and the NPU sees long blocks
    // (--ppl keeps the small default: it holds the logits of every position of a chunk)
    if (!chunk_given) o.model.chunk = std::max(64, std::min(int(o.ids.size()), o.model.max_ctx));
  }

  co.myllm = o.model_dir;
  if (co.tokenizer.empty()) co.tokenizer = (std::filesystem::path(o.model_dir) / "tokenizer.json").string();
  if (so.api_key.empty())
    if (const char* k = std::getenv("XE_API_KEY")) so.api_key = k;
  return true;
}

}  // namespace xe
