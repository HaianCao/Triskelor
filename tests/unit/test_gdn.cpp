// test_gdn.cpp - C++ Gated DeltaNet vs ref_model.py golden (tests/python/make_gdn_golden.py).
//
// Usage: test_gdn <golden dir> [threads] [bench_tokens]
//   1. GEMV: fast q4nx path vs exact float path on W_qkv
//   2. GDN, exact GEMV:  must match the golden to float rounding (state carried over T tokens)
//   3. GDN, fast GEMV:   int8 activations, expect ~1e-3 relative error
//   4. decode timing per token (weights of one layer, 21 MB, > L3)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "model/gdn.h"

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
  double max_rel, cos, sqnr_db;
};
static Cmp compare(const float* a, const float* ref, size_t n) {
  double maxd = 0, maxr = 0, dot = 0, na = 0, nr = 0, err = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = double(a[i]) - ref[i];
    maxd = std::max(maxd, std::fabs(d));
    maxr = std::max(maxr, std::fabs(double(ref[i])));
    dot += double(a[i]) * ref[i], na += double(a[i]) * a[i], nr += double(ref[i]) * ref[i], err += d * d;
  }
  return {maxd / maxr, dot / std::sqrt(na * nr), 10 * std::log10(nr / std::max(err, 1e-300))};
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <golden dir> [threads] [bench_tokens]\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const int threads = argc > 2 ? std::atoi(argv[2]) : 8;
  const int bench = argc > 3 ? std::atoi(argv[3]) : 200;

  GdnDims d;  // Qwen4 sizes; make_gdn_golden.py uses the real config
  auto qkv = load<uint8_t>(dir, "qkv.q4nx");
  auto z = load<uint8_t>(dir, "z.q4nx");
  auto out = load<uint8_t>(dir, "out.q4nx");
  auto a = load<uint16_t>(dir, "a.bf16");
  auto b = load<uint16_t>(dir, "b.bf16");
  auto conv = load<float>(dir, "conv.f32");
  auto a_log = load<float>(dir, "a_log.f32");
  auto dt_bias = load<float>(dir, "dt_bias.f32");
  auto norm = load<float>(dir, "norm.f32");
  auto x = load<float>(dir, "x.f32");
  auto y_ref = load<float>(dir, "y.f32");
  if (qkv.size() != q4nx_bytes(d.conv_dim(), d.hidden) || out.size() != q4nx_bytes(d.hidden, d.value_dim())) {
    std::fprintf(stderr, "size mismatch: golden is not at Qwen4 sizes\n");
    return 2;
  }
  const int T = int(x.size() / d.hidden);
  GdnWeights w{qkv.data(), z.data(), out.data(), a.data(), b.data(), conv.data(), a_log.data(), dt_bias.data(), norm.data()};
  bool ok = true;

  {  // 1. GEMV paths
    std::vector<float> y1(d.conv_dim()), y2(d.conv_dim());
    Q8Buf q(d.hidden);
    quantize_q8(x.data(), q.vec());
    q4nx_gemv(qkv.data(), d.conv_dim(), d.hidden, q.vec(), y1.data(), threads);
    q4nx_gemv_ref(qkv.data(), d.conv_dim(), d.hidden, x.data(), y2.data());
    const Cmp c = compare(y1.data(), y2.data(), y1.size());
    const bool pass = c.cos > 0.9999;
    ok &= pass;
    std::printf("gemv q4nx int8-x vs exact: max rel %.2e  cos %.7f  SQNR %.1f dB  %s\n", c.max_rel, c.cos, c.sqnr_db,
                pass ? "OK" : "FAIL");
  }

  std::vector<float> y(size_t(T) * d.hidden);
  for (int fast = 0; fast < 2; ++fast) {  // 2. exact, 3. fast
    GdnLayer layer(d, w, threads);
    layer.exact_gemv = !fast;
    GdnState st(d);
    layer.forward(x.data(), T, st, y.data());
    const Cmp c = compare(y.data(), y_ref.data(), y.size());
    const Cmp last = compare(y.data() + size_t(T - 1) * d.hidden, y_ref.data() + size_t(T - 1) * d.hidden, d.hidden);
    const bool pass = fast ? c.cos > 0.9995 : c.max_rel < 1e-4;
    ok &= pass;
    std::printf("gdn %s GEMV vs golden (%d tokens): max rel %.2e  cos %.7f  SQNR %.1f dB  (last token cos %.7f)  %s\n",
                fast ? "fast " : "exact", T, c.max_rel, c.cos, c.sqnr_db, last.cos, pass ? "OK" : "FAIL");
  }

  {  // 3b. chunked delta rule vs token by token, odd chunk lengths, state carried across calls
    const int N = 300;
    std::vector<float> xs(size_t(N) * d.hidden), y1(size_t(N) * d.hidden), y2(size_t(N) * d.hidden);
    for (int t = 0; t < N; ++t)
      for (int i = 0; i < d.hidden; ++i)  // vary the tokens a little so the sequence is not periodic
        xs[size_t(t) * d.hidden + i] = x[size_t(t % T) * d.hidden + i] * (1.f + 0.1f * std::sin(0.37f * t + i));
    for (int fast = 0; fast < 2; ++fast) {
      GdnLayer seq(d, w, threads), chk(d, w, threads);
      seq.exact_gemv = chk.exact_gemv = !fast;
      seq.chunked_recur = false;
      GdnState s1(d), s2(d);
      const int lens[] = {37, 64, 1, 130, 68};
      int t0 = 0;
      for (int len : lens) {
        seq.forward(xs.data() + size_t(t0) * d.hidden, len, s1, y1.data() + size_t(t0) * d.hidden);
        chk.forward(xs.data() + size_t(t0) * d.hidden, len, s2, y2.data() + size_t(t0) * d.hidden);
        t0 += len;
      }
      const Cmp c = compare(y2.data(), y1.data(), size_t(t0) * d.hidden);
      const Cmp cs = compare(s2.S.data(), s1.S.data(), s1.S.size());
      // fast: the int8 quantization of o before out_proj turns rounding-level changes into ~1e-3
      const bool pass = (fast ? c.cos > 0.999999 : c.max_rel < 1e-4) && cs.max_rel < 1e-5;
      ok &= pass;
      std::printf("gdn chunked vs sequential recurrence (%s, %d tokens): out max rel %.2e  state max rel %.2e  %s\n",
                  fast ? "fast " : "exact", t0, c.max_rel, cs.max_rel, pass ? "OK" : "FAIL");
    }
    // prefill speed, chunk of 64 tokens
    for (int cfg = 0; cfg < 4; ++cfg) {
      const int chunked = cfg > 0, blk = cfg == 1 ? 16 : cfg == 2 ? 32 : 64;
      GdnLayer layer(d, w, threads);
      layer.chunked_recur = chunked;
      layer.recur_block = blk;
      GdnState st(d);
      layer.forward(xs.data(), 64, st, y1.data());
      layer.timing = {};
      const int reps = 4;
      auto ts = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) layer.forward(xs.data() + size_t(r % 4) * 64 * d.hidden, 64, st, y1.data());
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts).count() / (reps * 64);
      const auto& tm = layer.timing;
      const int n = reps * 64;
      std::printf("prefill (%s recurrence, block %2d, chunk 64): %.1f us/token: proj_in %.1f  conv+norm %.1f  recurrence %.1f  proj_out %.1f\n",
                  chunked ? "chunked   " : "sequential", chunked ? blk : 1, us, tm.proj_in / n, tm.conv / n, tm.recur / n, tm.proj_out / n);
    }
  }

  if (bench > 0) {  // 4. decode speed
    GdnLayer layer(d, w, threads);
    GdnState st(d);
    std::vector<float> yy(d.hidden);
    for (int t = 0; t < 10; ++t) layer.decode(x.data() + size_t(t % T) * d.hidden, st, yy.data());
    layer.timing = {};
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < bench; ++t) layer.decode(x.data() + size_t(t % T) * d.hidden, st, yy.data());
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / bench;
    const auto& tm = layer.timing;
    const double wbytes = double(qkv.size() + z.size() + out.size() + a.size() * 2 + b.size() * 2);
    std::printf("decode: %.1f us/token (threads %d): proj_in %.1f  conv+norm %.1f  recurrence %.1f  proj_out %.1f;"
                "  weights %.1f MB -> %.1f GB/s\n",
                us, threads, tm.proj_in / bench, tm.conv / bench, tm.recur / bench, tm.proj_out / bench, wbytes / 1e6,
                wbytes / us * 1e-3);
    std::printf("  x 30 GDN layers: %.2f ms/token\n", us * 30 / 1000);
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}
