// requant_experts.cpp - C++ port of tools/requant_experts.py (same algorithm, same bytes): re-quantize
// experts.bin only, optionally activation-aware (imatrix), with b <= 4 bits and/or groups of 64+,
// still in the q4nx layout (a b-bit grid with group g is stored exactly in q4nx).
//
//   requant_experts <checkpoint> <base .myllm> <out .myllm> [--imatrix F] [--bits 4] [--group 32]
//                   [--down-bits B] [--down-group G] [--nstep 20] [--layers N]
//
// The arithmetic follows numpy float32 step by step (pairwise sums of 8 accumulators, no FMA,
// bf16 rounding as q4nx.py), so the output matches the Python tool byte for byte.
#include <windows.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "host/json.h"
#include "host/myllm.h"

namespace fs = std::filesystem;
using xe::MappedFile;

constexpr int kM = 32, kK = 256, kG = 32, kBlock = 5120;

static uint16_t bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t bf16_floor(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t t = u >> 16;
  const bool neg_inexact = (u >> 31) == 1 && (u & 0xFFFFu) != 0;
  return uint16_t(t + (neg_inexact ? 1u : 0u));
}
static float bf2f(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// numpy's pairwise sum for 8 <= n <= 128 (n % 8 == 0): 8 running sums, then a fixed tree
static float npsum(const float* a, int n) {
  float r[8];
  for (int j = 0; j < 8; ++j) r[j] = a[j];
  for (int i = 8; i < n; i += 8)
    for (int j = 0; j < 8; ++j) r[j] += a[i + j];
  return ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
}

struct Cfg {
  int bits = 4, group = 32, nstep = 20;
};

// One group of G values x with weights w: best codes l[G] and bf16 scale/min.
struct GroupQ {
  int G;
  float nmax;
  float tmp[128], tmp2[128], lc[128], lb[128];

  // recode x against (sb, mb): codes into l, weighted squared error returned
  float recode(const float* x, const float* w, uint16_t sb, uint16_t mb, float* l) {
    const float sf = bf2f(sb), mf = bf2f(mb);
    const float safe = sf > 0 ? sf : 1.0f;
    for (int j = 0; j < G; ++j) {
      float q = std::nearbyint((x[j] - mf) / safe);
      l[j] = std::min(std::max(q, 0.0f), nmax);
      const float r = (mf + sf * l[j]) - x[j];
      tmp[j] = (w[j] * r) * r;
    }
    return npsum(tmp, G);
  }
  // weighted least squares x ~ m + s*l; false if degenerate
  bool fit(const float* x, const float* w, const float* l, float& s, float& m) {
    for (int j = 0; j < G; ++j) tmp[j] = w[j];
    const float sw = npsum(tmp, G);
    for (int j = 0; j < G; ++j) tmp[j] = w[j] * l[j];
    const float sl = npsum(tmp, G);
    for (int j = 0; j < G; ++j) tmp[j] = (w[j] * l[j]) * l[j];
    const float sl2 = npsum(tmp, G);
    for (int j = 0; j < G; ++j) tmp[j] = w[j] * x[j];
    const float sx = npsum(tmp, G);
    for (int j = 0; j < G; ++j) tmp[j] = (w[j] * x[j]) * l[j];
    const float sxl = npsum(tmp, G);
    const float d = sw * sl2 - sl * sl;
    const bool ok = d > 0;
    const float dd = ok ? d : 1.0f;
    s = (sw * sxl - sx * sl) / dd;
    m = (sl2 * sx - sl * sxl) / dd;
    return ok && s > 0;
  }
  void run(const float* x, const float* w, const Cfg& c, uint8_t* codes, uint16_t& sb_out, uint16_t& mb_out) {
    float lo = x[0], hi = x[0];
    for (int j = 1; j < G; ++j) lo = std::min(lo, x[j]), hi = std::max(hi, x[j]);
    uint16_t mb = bf16_floor(lo);
    uint16_t sb = bf16_rne((hi - bf2f(mb)) / nmax);
    float best_e = recode(x, w, sb, mb, lb);
    uint16_t best_sb = sb, best_mb = mb;
    const float rng = hi - lo;
    const bool flat = rng <= 0;
    const float rng_safe = flat ? 1.0f : rng;
    auto consider = [&](const float* l) {
      float s, m;
      const bool ok = fit(x, w, l, s, m) && !flat;
      const uint16_t sb2 = bf16_rne(ok ? s : 1.0f), mb2 = bf16_rne(ok ? m : 0.0f);
      const float e = recode(x, w, sb2, mb2, tmp2);
      if (ok && e < best_e) {
        best_e = e, best_sb = sb2, best_mb = mb2;
        std::memcpy(lb, tmp2, sizeof(float) * G);
      }
    };
    for (int i = 0; i <= c.nstep; ++i) {
      const float iscale = float(double(nmax) - 1.0 + 0.1 * i) / rng_safe;
      for (int j = 0; j < G; ++j) lc[j] = std::min(std::max(std::nearbyint(iscale * (x[j] - lo)), 0.0f), nmax);
      consider(lc);
    }
    if (c.nstep >= 0) {
      std::memcpy(lc, lb, sizeof(float) * G);
      consider(lc);
    }
    for (int j = 0; j < G; ++j) codes[j] = uint8_t(lb[j]);
    sb_out = best_sb, mb_out = best_mb;
  }
};

// W[n][k] bf16 bits -> q4nx blocks (canonical order) at out
// pack_group 32: classic q4nx (5120 B blocks, scales repeated per 32); 64: native groups of 64
// (4608 B blocks: bf16 scales [4][32], mins [4][32], then the same codes)
static int g_pack = 32;
static size_t block_bytes() { return 4096 + 128 * size_t(kK / g_pack); }

static void quant_matrix(const uint16_t* wb, int n, int k, const float* imp, const Cfg& c, uint8_t* out) {
  GroupQ q;
  q.G = c.group, q.nmax = float((1 << c.bits) - 1);
  std::vector<float> ones(k, 1.0f);
  const float* wt = imp ? imp : ones.data();
  std::vector<uint8_t> codes(size_t(n) * k);
  std::vector<uint16_t> sc(size_t(n) * (k / kG)), mn(size_t(n) * (k / kG));
  std::vector<float> x(k);
  const int rep = c.group / kG;
  for (int r = 0; r < n; ++r) {
    for (int i = 0; i < k; ++i) x[i] = bf2f(wb[size_t(r) * k + i]);
    for (int g = 0; g < k / c.group; ++g) {
      uint16_t sb, mb;
      q.run(x.data() + g * c.group, wt + g * c.group, c, codes.data() + size_t(r) * k + g * c.group, sb, mb);
      for (int t = 0; t < rep; ++t) sc[size_t(r) * (k / kG) + g * rep + t] = sb, mn[size_t(r) * (k / kG) + g * rep + t] = mb;
    }
  }
  const int nbn = n / kM, kbn = k / kK;
  for (int nb = 0; nb < nbn; ++nb)
    for (int kb = 0; kb < kbn; ++kb) {
      const int gpb = kK / g_pack, step = g_pack / kG, cbase = 128 * gpb;
      uint8_t* b = out + (size_t(nb) * kbn + kb) * block_bytes();
      uint16_t* bs = reinterpret_cast<uint16_t*>(b);
      for (int gi = 0; gi < gpb; ++gi)
        for (int rr = 0; rr < kM; ++rr) {
          const size_t pi = size_t(nb * kM + rr) * (k / kG) + kb * (kK / kG) + gi * step;
          bs[gi * kM + rr] = sc[pi];
          bs[gpb * kM + gi * kM + rr] = mn[pi];
        }
      for (int kk = 0; kk < kK; ++kk)
        for (int rr = 0; rr < kM; rr += 2) {
          const uint8_t lo = codes[size_t(nb * kM + rr) * k + kb * kK + kk];
          const uint8_t hi = codes[size_t(nb * kM + rr + 1) * k + kb * kK + kk];
          b[cbase + (rr / 16) * 2048 + kk * 8 + (rr % 16) / 2] = uint8_t(lo | (hi << 4));
        }
    }
}

static std::string read_text(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct Tensor {
  const uint8_t* data;
  std::vector<int64_t> shape;
};

struct Checkpoint {
  std::string dir;
  xe::json::Value map;
  std::vector<std::unique_ptr<MappedFile>> files;
  std::vector<std::string> names;
  explicit Checkpoint(const std::string& d) : dir(d) {
    map = xe::json::parse(read_text(d + "/model.safetensors.index.json"))["weight_map"];
  }
  Tensor get(const std::string& name) {
    const std::string fn = map[name].as_str();
    MappedFile* mf = nullptr;
    for (size_t i = 0; i < names.size(); ++i)
      if (names[i] == fn) mf = files[i].get();
    if (!mf) {
      files.push_back(std::make_unique<MappedFile>(dir + "/" + fn));
      names.push_back(fn);
      mf = files.back().get();
    }
    uint64_t hl;
    std::memcpy(&hl, mf->data(), 8);
    const auto h = xe::json::parse(std::string(reinterpret_cast<const char*>(mf->data()) + 8, size_t(hl)));
    const auto& t = h[name];
    if (t["dtype"].as_str() != "BF16") throw std::runtime_error(name + ": not BF16");
    Tensor r{mf->data() + 8 + hl + t["data_offsets"][0].as_int(), {}};
    for (const auto& v : t["shape"].a) r.shape.push_back(v.as_int());
    return r;
  }
};

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: requant_experts <checkpoint> <base .myllm> <out .myllm> [options]\n");
    return 2;
  }
  const std::string ckd = argv[1], base = argv[2], outd = argv[3];
  std::string imx_path;
  Cfg cgu, cdn;
  int dbits = -1, dgroup = -1, nlayers = -1;
  bool mtp = false;  // --mtp: the MTP layer's experts (mtp.layers.0) -> <out>/mtp_experts.new.bin
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&] { return std::string(argv[++i]); };
    if (a == "--imatrix") imx_path = next();
    else if (a == "--bits") cgu.bits = std::stoi(next());
    else if (a == "--group") cgu.group = std::stoi(next());
    else if (a == "--pack") g_pack = std::stoi(next());
    else if (a == "--mtp") mtp = true;
    else if (a == "--down-bits") dbits = std::stoi(next());
    else if (a == "--down-group") dgroup = std::stoi(next());
    else if (a == "--nstep") cgu.nstep = std::stoi(next());
    else if (a == "--layers") nlayers = std::stoi(next());
    else throw std::runtime_error("unknown option " + a);
  }
  cdn = cgu;
  if (dbits > 0) cdn.bits = dbits;
  if (dgroup > 0) cdn.group = dgroup;
  for (const Cfg* c : {&cgu, &cdn})
    if (c->bits < 1 || c->bits > 4 || c->group % kG || c->group > 128) throw std::runtime_error("bits 1..4, group 32/64/96/128");

  auto cfgj = xe::json::parse(read_text(ckd + "/config.json"));
  const auto& tc = cfgj.has("text_config") ? cfgj["text_config"] : cfgj;
  const int L = int(tc["num_hidden_layers"].as_int()), E = int(tc["num_experts"].as_int());
  const int H = int(tc["hidden_size"].as_int()), I = int(tc["moe_intermediate_size"].as_int());
  const int nl = mtp ? 1 : nlayers > 0 ? nlayers : L;
  if (mtp && !imx_path.empty()) throw std::runtime_error("--mtp: no imatrix for the MTP layer");

  // out dir: hard links to the base's files, header copied, experts.bin written here
  fs::create_directories(outd);
  for (const auto& e : fs::directory_iterator(base)) {
    const std::string f = e.path().filename().string();
    const fs::path dst = fs::path(outd) / f;
    if (f == "experts.bin" || fs::exists(dst)) continue;
    if (f == "header.json") fs::copy_file(e.path(), dst);
    else if (!CreateHardLinkA(dst.string().c_str(), e.path().string().c_str(), nullptr))
      throw std::runtime_error("hard link failed: " + f);
  }

  // imatrix: per (layer, expert) mean x^2; blended toward the token-weighted layer mean
  std::vector<float> imx;  // [L][E][H + I], normalized to mean 1 per part, >= 1e-4
  if (!imx_path.empty()) {
    const std::string s = read_text(imx_path);
    int32_t hdr[4];
    std::memcpy(hdr, s.data(), 16);
    if (hdr[0] != L || hdr[1] != E || hdr[2] != H || hdr[3] != I) throw std::runtime_error("imatrix shape mismatch");
    const int64_t* cnt = reinterpret_cast<const int64_t*>(s.data() + 16);
    const float* m = reinterpret_cast<const float*>(s.data() + 16 + 8 * size_t(L) * E);
    const int D = H + I;
    imx.resize(size_t(L) * E * D);
    std::vector<double> lay(D), bl(D);
    for (int l = 0; l < L; ++l) {
      double ct = 0;
      std::fill(lay.begin(), lay.end(), 0.0);
      for (int e = 0; e < E; ++e) {
        ct += double(cnt[size_t(l) * E + e]);
        for (int i = 0; i < D; ++i) lay[i] += double(m[(size_t(l) * E + e) * D + i]) * double(cnt[size_t(l) * E + e]);
      }
      for (int i = 0; i < D; ++i) lay[i] /= std::max(ct, 1.0);
      for (int e = 0; e < E; ++e) {
        const double c = double(cnt[size_t(l) * E + e]);
        for (int i = 0; i < D; ++i) bl[i] = (double(m[(size_t(l) * E + e) * D + i]) * c + 32.0 * lay[i]) / (c + 32.0);
        for (int part = 0; part < 2; ++part) {
          const int i0 = part ? H : 0, n = part ? I : H;
          double mean = 0;
          for (int i = 0; i < n; ++i) mean += bl[i0 + i];
          mean = std::max(mean / n, 1e-30);
          for (int i = 0; i < n; ++i) imx[(size_t(l) * E + e) * D + i0 + i] = std::max(float(bl[i0 + i] / mean), 1e-4f);
        }
      }
    }
  }

  Checkpoint ck(ckd);
  if (g_pack != 32 && (g_pack != 64 || cgu.group % g_pack || cdn.group % g_pack))
    throw std::runtime_error("--pack 64 needs groups that are multiples of 64");
  const size_t mat_bytes = size_t(I) * H / (kM * kK) * block_bytes(), eb = 3 * mat_bytes;
  std::printf("blocks of %zu bytes (pack group %d), expert %zu bytes\n", block_bytes(), g_pack, eb);
  const std::string out_file = outd + (mtp ? "/mtp_experts.new.bin" : "/experts.bin");
  HANDLE fo = CreateFileA(out_file.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (fo == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create " + out_file);
  std::vector<uint8_t> buf(size_t(E) * eb);
  const auto t0 = std::chrono::steady_clock::now();
  for (int l = 0; l < nl; ++l) {
    const std::string p = (mtp ? std::string("mtp.layers.") : std::string("model.language_model.layers.")) +
                          std::to_string(l) + ".mlp.experts.";
    const Tensor gu = ck.get(p + "gate_up_proj"), dn = ck.get(p + "down_proj");
    if (gu.shape != std::vector<int64_t>{E, 2 * I, H} || dn.shape != std::vector<int64_t>{E, H, I})
      throw std::runtime_error("unexpected expert shapes");
    const uint16_t* gub = reinterpret_cast<const uint16_t*>(gu.data);
    const uint16_t* dnb = reinterpret_cast<const uint16_t*>(dn.data);
#pragma omp parallel for schedule(dynamic, 1)
    for (int it = 0; it < E * 3; ++it) {  // (expert, matrix): gate, up, down
      const int e = it / 3, mtx = it % 3;
      const float* ix = imx.empty() ? nullptr : imx.data() + (size_t(l) * E + e) * (H + I);
      uint8_t* o = buf.data() + size_t(e) * eb + mtx * mat_bytes;
      if (mtx < 2)
        quant_matrix(gub + (size_t(e) * 2 * I + size_t(mtx) * I) * H, I, H, ix, cgu, o);
      else
        quant_matrix(dnb + size_t(e) * H * I, H, I, ix ? ix + H : nullptr, cdn, o);
    }
    DWORD wr;
    for (size_t off = 0; off < buf.size(); off += (size_t(1) << 30)) {
      const DWORD n = DWORD(std::min(buf.size() - off, size_t(1) << 30));
      if (!WriteFile(fo, buf.data() + off, n, &wr, nullptr) || wr != n) throw std::runtime_error("write failed");
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[%7.1fs] layer %d/%d, eta %.1f min\n", el, l + 1, nl, el / (l + 1) * (nl - l - 1) / 60);
    std::fflush(stdout);
  }
  if (nl < L && std::getenv("XE_REQUANT_FILL") && g_pack == 32) {  // test: the rest from the base
    MappedFile b(base + "/experts.bin");
    DWORD wr;
    for (size_t off = size_t(nl) * E * eb; off < b.size(); off += (size_t(1) << 30)) {
      const DWORD n = DWORD(std::min(b.size() - off, size_t(1) << 30));
      if (!WriteFile(fo, b.data() + off, n, &wr, nullptr) || wr != n) throw std::runtime_error("write failed");
    }
  }
  CloseHandle(fo);
  return 0;
}
