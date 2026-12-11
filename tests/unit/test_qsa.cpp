// test_qsa.cpp - C++ QSA attention vs ref_model.py golden (tests/python/make_qsa_golden.py).
//
// Usage: test_qsa <golden dir> <budget> [threads] [bench contexts, e.g. 1024,4096,16384,32768]
//   1. exact GEMV + f32 KV:  must match the golden to float rounding
//   2. fast GEMV + bf16 KV:  production path
//   3. decode timing vs context length with the real budget (2048 tokens), random inputs
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "model/qsa.h"

using namespace xe;

template <class T>
static std::vector<T> load(const std::string& dir, const char* name) {
  std::ifstream f(dir + "/" + name, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "cannot open %s/%s\n", dir.c_str(), name);
    std::exit(2);
  }
  const size_t n = size_t(f.tellg());
  std::vector<T> v(n / sizeof(T));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), n);
  return v;
}

struct Cmp {
  double max_rel, cos, sqnr_db, worst_tok_cos;
};
static Cmp compare(const float* a, const float* ref, int T, int H) {
  double maxd = 0, maxr = 0, dot = 0, na = 0, nr = 0, err = 0, worst = 1;
  for (int t = 0; t < T; ++t) {
    double td = 0, ta = 0, tr = 0;
    for (int i = 0; i < H; ++i) {
      const size_t j = size_t(t) * H + i;
      const double d = double(a[j]) - ref[j];
      maxd = std::max(maxd, std::fabs(d));
      maxr = std::max(maxr, std::fabs(double(ref[j])));
      dot += double(a[j]) * ref[j], na += double(a[j]) * a[j], nr += double(ref[j]) * ref[j], err += d * d;
      td += double(a[j]) * ref[j], ta += double(a[j]) * a[j], tr += double(ref[j]) * ref[j];
    }
    worst = std::min(worst, td / std::sqrt(ta * tr));
  }
  return {maxd / maxr, dot / std::sqrt(na * nr), 10 * std::log10(nr / std::max(err, 1e-300)), worst};
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <golden dir> <budget> [threads] [bench contexts]\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const int budget = std::atoi(argv[2]);
  const int threads = argc > 3 ? std::atoi(argv[3]) : 8;
  std::vector<int> contexts;
  if (argc > 4) {
    std::stringstream ss(argv[4]);
    for (std::string s; std::getline(ss, s, ',');) contexts.push_back(std::atoi(s.c_str()));
  }

  QsaDims d;
  d.budget = budget;
  auto q = load<uint8_t>(dir, "q.q4nx");
  auto k = load<uint8_t>(dir, "k.q4nx");
  auto v = load<uint8_t>(dir, "v.q4nx");
  auto o = load<uint8_t>(dir, "o.q4nx");
  auto idx = load<uint8_t>(dir, "idx.q4nx");
  auto qn = load<float>(dir, "q_norm.f32");
  auto kn = load<float>(dir, "k_norm.f32");
  auto iqn = load<float>(dir, "iq_norm.f32");
  auto ikn = load<float>(dir, "ik_norm.f32");
  auto x = load<float>(dir, "x.f32");
  auto y_ref = load<float>(dir, "y.f32");
  if (q.size() != q4nx_bytes(d.hq * 2 * d.d, d.hidden) || idx.size() != q4nx_bytes((d.ihq + 1) * d.idim, d.hidden)) {
    std::fprintf(stderr, "size mismatch: golden is not at Qwen4 sizes\n");
    return 2;
  }
  const int T = int(x.size() / d.hidden);
  QsaWeights w{q.data(), k.data(), v.data(), o.data(), idx.data(), qn.data(), kn.data(), iqn.data(), ikn.data()};
  bool ok = true;

  std::vector<float> y(size_t(T) * d.hidden);
  // modes: 0 exact GEMV + f32 KV (strict), 1 exact GEMV + bf16 KV, 2 fast GEMV + f32 KV, 3 fast GEMV + bf16 KV
  const char* names[4] = {"exact GEMV + f32 KV ", "exact GEMV + bf16 KV", "fast GEMV + f32 KV  ", "fast GEMV + bf16 KV "};
  for (int mode = 0; mode < 4; ++mode) {
    const bool fast = mode >= 2;
    QsaLayer layer(d, w, threads);
    layer.exact_gemv = !fast;
    QsaCache cache(d, T, /*kv_bf16=*/mode & 1);
    layer.forward(x.data(), T, cache, y.data());
    const Cmp c = compare(y.data(), y_ref.data(), T, d.hidden);
    // Top-k group selection is discrete: rounding noise can swap a borderline group, which moves
    // that token's output (the reference itself is not more "right" there). Hence the loose bound.
    const bool pass = mode == 0 ? c.max_rel < 1e-4 : (c.cos > 0.999 && c.worst_tok_cos > 0.95);
    ok &= pass;
    std::printf("qsa %s (%d tokens, budget %d, avg %.0f tokens attended): max rel %.2e  cos %.7f  SQNR %.1f dB  "
                "worst token cos %.6f  %s\n",
                names[mode], T, budget, double(layer.timing.selected) / T,
                c.max_rel, c.cos, c.sqnr_db, c.worst_tok_cos, pass ? "OK" : "FAIL");
  }

  if (!contexts.empty()) {  // decode speed vs context, real budget
    QsaDims db;  // budget 2048
    const int max_ctx = contexts.back() + 64;
    QsaLayer layer(db, w, threads);
    QsaCache cache(db, max_ctx, true);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float> xs(size_t(256) * d.hidden), ys(xs.size());
    for (auto& e : xs) e = nd(rng);
    for (int ctx : contexts) {
      while (cache.size() < ctx) {  // fill (fast path, 256-token pieces of random input)
        const int n = std::min(256, ctx - cache.size());
        layer.forward(xs.data(), n, cache, ys.data());
      }
      layer.timing = {};
      const int iters = 32;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) layer.decode(xs.data() + size_t(i) * d.hidden, cache, ys.data());
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
      const auto& tm = layer.timing;
      std::printf("decode @ ctx %6d: %7.1f us/token  (proj %.0f  indexer %.0f  attention %.0f  o_proj %.0f; "
                  "%.0f tokens attended)  x 10 QSA layers: %.2f ms\n",
                  cache.size(), us, tm.proj / iters, tm.index / iters, tm.attn / iters, tm.proj_out / iters,
                  double(tm.selected) / iters, us * 10 / 1000);
    }
    std::printf("cache for %d tokens: %.1f MB per layer\n", max_ctx, cache.bytes() / 1e6);
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}
