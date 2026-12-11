// test_gemm.cpp - multi-row q4nx GEMM vs row-by-row GEMV, and prefill throughput.
// Usage: test_gemm <gdn golden dir> [threads]   (uses its qkv.q4nx: 8192 x 2048, out.q4nx: 2048 x 4096)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "kernels_cpu/q4nx_gemv.h"

using namespace xe;

static std::vector<uint8_t> load(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) { std::fprintf(stderr, "cannot open %s\n", p.c_str()); std::exit(2); }
  std::vector<uint8_t> v(size_t(f.tellg()));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), v.size());
  return v;
}

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s <gdn golden dir> [threads]\n", argv[0]); return 2; }
  const std::string dir = argv[1];
  const int threads = argc > 2 ? std::atoi(argv[2]) : 8;
  struct M { const char* name; std::vector<uint8_t> w; int n, k; };
  std::vector<M> mats = {{"qkv 8192x2048", load(dir + "/qkv.q4nx"), 8192, 2048}, {"out 2048x4096", load(dir + "/out.q4nx"), 2048, 4096}};
  std::mt19937 rng(1);
  std::normal_distribution<float> nd;
  bool ok = true;
  for (auto& m : mats) {
    const int T = 77;  // not a multiple of the 32-row tile
    std::vector<float> X(size_t(T) * m.k), Y(size_t(T) * m.n), Yr(size_t(T) * m.n);
    for (auto& e : X) e = nd(rng);
    Q8Mat q(T, m.k);
    q.quantize(X.data(), T, m.k, threads);
    q4nx_gemm(m.w.data(), m.n, m.k, q, 0, T, Y.data(), m.n, threads);
    for (int t = 0; t < T; ++t) q4nx_gemv(m.w.data(), m.n, m.k, q.row(t), Yr.data() + size_t(t) * m.n, threads);
    double maxd = 0, maxr = 0;
    for (size_t i = 0; i < Y.size(); ++i) maxd = std::max(maxd, double(std::fabs(Y[i] - Yr[i]))), maxr = std::max(maxr, double(std::fabs(Yr[i])));
    const bool pass = maxd / maxr < 1e-6;
    ok &= pass;
    std::printf("%s: gemm (T=%d) vs gemv rows: max rel %.2e %s\n", m.name, T, maxd / maxr, pass ? "OK" : "FAIL");
    // throughput
    for (int TT : {1, 8, 32, 128, 512}) {
      std::vector<float> Xb(size_t(TT) * m.k), Yb(size_t(TT) * m.n);
      for (auto& e : Xb) e = nd(rng);
      Q8Mat qb(TT, m.k);
      qb.quantize(Xb.data(), TT, m.k, threads);
      q4nx_gemm(m.w.data(), m.n, m.k, qb, 0, TT, Yb.data(), m.n, threads);
      const int it = TT >= 128 ? 5 : 30;
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < it; ++i) q4nx_gemm(m.w.data(), m.n, m.k, qb, 0, TT, Yb.data(), m.n, threads);
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it;
      std::printf("  T=%4d: %8.1f us  (%6.1f us/token, %6.1f GOP/s)\n", TT, us, us / TT, 2.0 * m.n * m.k * TT / us * 1e-3);
    }
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}
