#include "eval.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>

#include "model/moe.h"

namespace xe {

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

void save_npy(const std::string& path, const char* descr, const std::vector<size_t>& shape, const void* data, size_t bytes) {
  std::string dict = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (";
  for (size_t i = 0; i < shape.size(); ++i)
    dict += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
  dict += "), }";
  const size_t total = 10 + dict.size() + 1;  // magic + length + dict + newline, padded to 64
  dict.append((64 - total % 64) % 64, ' ');
  dict += '\n';
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
  const uint16_t length = uint16_t(dict.size());
  std::fwrite(magic, 1, 8, f);
  std::fwrite(&length, 2, 1, f);
  std::fwrite(dict.data(), 1, dict.size(), f);
  std::fwrite(data, 1, bytes, f);
  std::fclose(f);
}

void write_floats(const std::string& path, const std::vector<float>& v) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  std::fwrite(v.data(), 4, v.size(), f);
  std::fclose(f);
}

}  // namespace

int run_perplexity(Qwen4Model& model, const AppOptions& o) {
  std::filesystem::create_directories(o.ppl_out);
  const int V = model.vocab(), chunk = o.model.chunk;
  for (const auto& path : o.ppl_files) {
    const std::vector<int> ids = read_ids(path);
    const int N = int(ids.size());
    if (N < 2) {
      std::fprintf(stderr, "cannot read %s\n", path.c_str());
      return 2;
    }
    const std::string name = std::filesystem::path(path).stem().string();
    model.reset();
    std::vector<double> nll(N - 1);
    std::vector<int32_t> top1(N - 1);
    std::vector<float> logprobs, hidden, logits(size_t(chunk) * V);
    int rows = 0;
    if (o.hidden) {
      const int last = model.layers() - 1;
      model.trace = [&hidden, last](const char* tensor, int layer, const float* d, int n) {
        if (layer == last && std::strcmp(tensor, "layer_out") == 0) hidden.insert(hidden.end(), d, d + n);
      };
    }
    const auto t0 = Clock::now();
    for (int c0 = 0; c0 < N; c0 += chunk) {
      const int T = std::min(chunk, N - c0);
      model.forward(ids.data() + c0, T, logits.data());
      for (int j = 0; j < T && c0 + j < N - 1; ++j) {
        const int t = c0 + j;
        const float* l = logits.data() + size_t(j) * V;
        const int best = int(std::max_element(l, l + V) - l);
        const double max = l[best];
        double sum = 0;
        for (int v = 0; v < V; ++v) sum += std::exp(double(l[v]) - max);
        const double log_z = max + std::log(sum);
        nll[t] = log_z - l[ids[t + 1]];
        top1[t] = best;
        if (t % o.ppl_every == 0) {
          for (int v = 0; v < V; ++v) logprobs.push_back(float(double(l[v]) - log_z));
          ++rows;
        }
      }
      const int done = std::min(c0 + T, N - 1);
      double total = 0;
      for (int t = 0; t < done; ++t) total += nll[t];
      std::printf("[%7.1fs] %s: %d/%d tokens, ppl so far %.4f\n", seconds_since(t0), name.c_str(), std::min(c0 + T, N), N,
                  std::exp(total / done));
      std::fflush(stdout);
    }
    double total = 0;
    for (double v : nll) total += v;
    std::printf("%s: N=%d ppl %.4f  (%.0f s)\n", name.c_str(), N, std::exp(total / (N - 1)), seconds_since(t0));
    const std::string prefix = o.ppl_out + "/" + name;
    save_npy(prefix + ".nll.npy", "<f8", {size_t(N - 1)}, nll.data(), nll.size() * 8);
    save_npy(prefix + ".top1.npy", "<i4", {size_t(N - 1)}, top1.data(), top1.size() * 4);
    save_npy(prefix + ".lp.npy", "<f4", {size_t(rows), size_t(V)}, logprobs.data(), logprobs.size() * 4);
    if (o.hidden) save_npy(prefix + ".hid.npy", "<f4", {size_t(N), hidden.size() / N}, hidden.data(), hidden.size() * 4);
  }
  model.trace = nullptr;
  // importance matrices for the exporter, when XE_IMATRIX / XE_IMATRIX_DENSE ask for them
  imatrix_save(model.layers());
  if (const char* f = std::getenv("XE_IMATRIX_DENSE")) model.save_dense_imatrix(f);
  return 0;
}

int run_generate(Qwen4Model& model, const AppOptions& o) {
  const int V = model.vocab();
  std::set<int> dump_layers;
  if (o.layers == "all")
    for (int l = 0; l < model.layers(); ++l) dump_layers.insert(l);
  else if (o.layers != "none")
    for (int l : parse_list(o.layers)) dump_layers.insert(l);

  std::map<std::string, std::vector<float>> traced;  // per step: tensor -> its rows
  const bool dumping = !o.dump.empty();
  if (dumping) {
    std::filesystem::create_directories(o.dump);
    model.trace = [&](const char* tensor, int layer, const float* d, int n) {
      if (layer >= 0 && !dump_layers.count(layer)) return;
      char key[96];
      std::snprintf(key, sizeof key, layer >= 0 ? "%s_L%02d" : "%s", tensor, layer);
      auto& v = traced[key];
      v.insert(v.end(), d, d + n);
    };
  }

  std::vector<float> logits;
  std::vector<int> generated;
  int next = -1;
  for (int step = 0; step <= o.decode; ++step) {
    const std::vector<int> in = step == 0 ? o.ids : std::vector<int>{next};
    // logits of the last position only, unless dumping (a long prompt's rows take gigabytes)
    logits.resize((dumping ? in.size() : 1) * V);
    model.timing = {};
    const auto t0 = Clock::now();
    model.forward(in.data(), int(in.size()), logits.data(), !dumping);
    const double s = seconds_since(t0);
    const float* last = logits.data() + (dumping ? in.size() - 1 : 0) * V;
    next = int(std::max_element(last, last + V) - last);
    const auto& t = model.timing;
    std::printf("step %d: %zu token(s) %.3f s (%.1f ms/token: gdn %.1f qsa %.1f moe %.1f hc %.1f ple %.1f lm_head %.1f) "
                "-> next %d (%.3f)\n",
                step, in.size(), s, s * 1e3 / in.size(), t.gdn / 1e3 / t.tokens, t.qsa / 1e3 / t.tokens,
                t.moe / 1e3 / t.tokens, (t.hc + t.mixer) / 1e3 / t.tokens, t.ple / 1e3 / t.tokens,
                t.lm_head / 1e3 / t.tokens, next, last[next]);
    if (dumping) {
      char prefix[160];
      std::snprintf(prefix, sizeof prefix, "%s/s%03d_", o.dump.c_str(), step);
      for (const auto& [name, v] : traced) write_floats(prefix + name + ".bin", v);
      write_floats(std::string(prefix) + "logits.bin", logits);
      traced.clear();
    }
    generated.push_back(next);
  }
  std::printf("generated:");
  for (int t : generated) std::printf(" %d", t);
  std::printf("\n");
  return 0;
}

}  // namespace xe
