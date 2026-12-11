// test_moe.cpp - C++ MoE layer vs ref_model.py golden (tests/python/make_moe_golden.py).
//
// Usage: test_moe <golden dir> [threads] [bench_tokens]
//   1. routing (top-8 ids and weights) equal to the reference
//   2. exact GEMV: output matches to float rounding
//   3. fast GEMV (int8 activations): production path
//   4. decode timing with 256 experts (503 MB, far beyond L3), random routing
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "model/moe.h"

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

static void compare(const char* what, const float* a, const float* ref, size_t n, double& max_rel, double& cos) {
  double maxd = 0, maxr = 0, dot = 0, na = 0, nr = 0, err = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = double(a[i]) - ref[i];
    maxd = std::max(maxd, std::fabs(d));
    maxr = std::max(maxr, std::fabs(double(ref[i])));
    dot += double(a[i]) * ref[i], na += double(a[i]) * a[i], nr += double(ref[i]) * ref[i], err += d * d;
  }
  max_rel = maxd / maxr;
  cos = dot / std::sqrt(na * nr);
  std::printf("%s: max rel %.2e  cos %.7f  SQNR %.1f dB", what, max_rel, cos, 10 * std::log10(nr / std::max(err, 1e-300)));
}

static uint16_t f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <golden dir> [threads] [bench_tokens]\n", argv[0]);
    return 2;
  }
  const std::string dir = argv[1];
  const int threads = argc > 2 ? std::atoi(argv[2]) : 8;
  const int bench = argc > 3 ? std::atoi(argv[3]) : 200;

  auto experts = load<uint8_t>(dir, "experts.bin");
  auto router = load<uint16_t>(dir, "router.bf16");
  auto sh_gate = load<uint8_t>(dir, "sh_gate.q4nx");
  auto sh_up = load<uint8_t>(dir, "sh_up.q4nx");
  auto sh_down = load<uint8_t>(dir, "sh_down.q4nx");
  auto sh_gw = load<uint16_t>(dir, "sh_gate_w.bf16");
  auto x = load<float>(dir, "x.f32");
  auto y_ref = load<float>(dir, "y.f32");
  auto ids_ref = load<int32_t>(dir, "topk_ids.i32");
  auto tw_ref = load<float>(dir, "topk_w.f32");

  MoeDims d;
  d.experts = int(router.size() / d.hidden);
  if (experts.size() != size_t(d.experts) * d.expert_bytes()) {
    std::fprintf(stderr, "experts.bin size %zu != %d x %zu\n", experts.size(), d.experts, d.expert_bytes());
    return 2;
  }
  const int T = int(x.size() / d.hidden), H = d.hidden;
  MoeWeights w{router.data(), sh_gate.data(), sh_up.data(), sh_down.data(), sh_gw.data()};
  FlatExperts src(experts.data(), d.experts, d.expert_bytes());
  bool ok = true;

  std::vector<float> y(size_t(T) * H);
  for (int fast = 0; fast < 2; ++fast) {
    MoeLayer moe(d, w, &src, 0, threads);
    moe.exact_gemv = !fast;
    int id_mismatch = 0;
    double tw_err = 0;
    for (int t = 0; t < T; ++t) {
      moe.decode(x.data() + size_t(t) * H, y.data() + size_t(t) * H);
      for (int i = 0; i < d.topk; ++i) {
        id_mismatch += moe.topk_ids()[i] != ids_ref[size_t(t) * d.topk + i];
        tw_err = std::max(tw_err, double(std::fabs(moe.topk_weights()[i] - tw_ref[size_t(t) * d.topk + i])));
      }
    }
    double max_rel, cos;
    char what[96];
    std::snprintf(what, sizeof what, "moe %s GEMV (%d tokens, %d experts)", fast ? "fast " : "exact", T, d.experts);
    compare(what, y.data(), y_ref.data(), y.size(), max_rel, cos);
    const bool pass = id_mismatch == 0 && tw_err < 1e-5 && (fast ? cos > 0.9995 : max_rel < 1e-4);
    ok &= pass;
    std::printf("  routing: %d id mismatches, max weight err %.1e  %s\n", id_mismatch, tw_err, pass ? "OK" : "FAIL");
  }

  if (bench > 0) {  // 256 experts: copies of the golden experts (valid q4nx data), random router
    MoeDims db;
    std::vector<uint8_t> big(size_t(db.experts) * db.expert_bytes());
    for (int e = 0; e < db.experts; ++e)
      std::memcpy(big.data() + size_t(e) * db.expert_bytes(), experts.data() + size_t(e % d.experts) * d.expert_bytes(),
                  d.expert_bytes());
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    std::vector<uint16_t> rbig(size_t(db.experts) * H);
    for (auto& r : rbig) r = f2bf(nd(rng) * 2.f / std::sqrt(float(H)));
    MoeWeights wb{rbig.data(), sh_gate.data(), sh_up.data(), sh_down.data(), sh_gw.data()};
    FlatExperts sb(big.data(), db.experts, db.expert_bytes());
    std::vector<float> xs(size_t(64) * H), ys(H);
    for (auto& e : xs) e = nd(rng);
    for (int th : {threads, threads / 2}) {
      MoeLayer moe(db, wb, &sb, 0, th);
      for (int t = 0; t < 10; ++t) moe.decode(xs.data() + size_t(t % 64) * H, ys.data());
      moe.timing = {};
      auto t0 = std::chrono::steady_clock::now();
      for (int t = 0; t < bench; ++t) moe.decode(xs.data() + size_t(t % 64) * H, ys.data());
      const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / bench;
      const auto& tm = moe.timing;
      const double bytes = (db.topk + 1) * double(db.expert_bytes()) + double(db.experts) * H * 2;
      std::printf("decode (256 experts, threads %d): %.1f us/token  (router %.1f  gate/up %.1f  down %.1f  combine %.1f)"
                  "  %.1f MB -> %.1f GB/s;  x 40 layers: %.1f ms\n",
                  th, us, tm.router / bench, tm.gate_up / bench, tm.down / bench, tm.combine / bench, bytes / 1e6,
                  bytes / us * 1e-3, us * 40 / 1000);
    }
  }
  std::printf(ok ? "ALL OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}
