#include "vision.h"

#include <windows.h>
#include <wincodec.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <propvarutil.h>

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>

#include "../host/json.h"
#include "../host/myllm.h"
#include "../kernels_cpu/vmath.h"

namespace xe {

namespace {

inline float bf2f(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint16_t f2bf(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffff) > 0x7f800000) return uint16_t((u >> 16) | 0x40);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
// vector helpers over n floats with a masked tail
inline __mmask16 tail_mask(int n) { return __mmask16((1u << n) - 1); }

// GELU tanh form as torch computes it in f32: 0.5 a (1 + tanh(u)), u = sqrt(2/pi) (a + 0.044715 a^3).
// tanh(u) = 1 - 2 / (e^2u + 1); the f32 sum 1 + tanh(u) loses the same bits for negative a as torch's
// (the exact a * sigmoid(2u) differs from the model's reference by more than bf16 noise).
inline __m512 gelu_tanh512(__m512 a) {
  const __m512 a3 = _mm512_mul_ps(_mm512_mul_ps(a, a), a);
  const __m512 u2 = _mm512_mul_ps(_mm512_fmadd_ps(a3, _mm512_set1_ps(0.044715f), a), _mm512_set1_ps(2.f * 0.7978845608028654f));
  const __m512 e = exp512(_mm512_min_ps(u2, _mm512_set1_ps(80.f)));
  const __m512 th = _mm512_sub_ps(_mm512_set1_ps(1.f), _mm512_div_ps(_mm512_set1_ps(2.f), _mm512_add_ps(e, _mm512_set1_ps(1.f))));
  return _mm512_mul_ps(_mm512_mul_ps(a, _mm512_set1_ps(0.5f)), _mm512_add_ps(_mm512_set1_ps(1.f), th));
}

// GELU erf form: 0.5 a (1 + erf(a / sqrt 2)); erf by Abramowitz-Stegun 7.1.26 (abs error 1.5e-7)
inline __m512 gelu_erf512(__m512 a) {
  const __m512 x = _mm512_mul_ps(a, _mm512_set1_ps(0.70710678118654752f));
  const __m512 ax = _mm512_abs_ps(x);
  const __m512 tt = _mm512_div_ps(_mm512_set1_ps(1.f), _mm512_fmadd_ps(ax, _mm512_set1_ps(0.3275911f), _mm512_set1_ps(1.f)));
  __m512 q = _mm512_set1_ps(1.061405429f);
  q = _mm512_fmadd_ps(q, tt, _mm512_set1_ps(-1.453152027f));
  q = _mm512_fmadd_ps(q, tt, _mm512_set1_ps(1.421413741f));
  q = _mm512_fmadd_ps(q, tt, _mm512_set1_ps(-0.284496736f));
  q = _mm512_fmadd_ps(q, tt, _mm512_set1_ps(0.254829592f));
  q = _mm512_mul_ps(q, tt);
  const __m512 e = exp512(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_mul_ps(ax, ax)));
  __m512 erf = _mm512_fnmadd_ps(q, e, _mm512_set1_ps(1.f));  // erf(|x|)
  erf = _mm512_mask_sub_ps(erf, _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ), _mm512_setzero_ps(), erf);
  return _mm512_mul_ps(_mm512_mul_ps(a, _mm512_set1_ps(0.5f)), _mm512_add_ps(_mm512_set1_ps(1.f), erf));
}

template <class F>
inline void map512(float* v, int n, F f) {
  int j = 0;
  for (; j + 16 <= n; j += 16) _mm512_storeu_ps(v + j, f(_mm512_loadu_ps(v + j)));
  if (j < n) {
    const __mmask16 m = tail_mask(n - j);
    _mm512_mask_storeu_ps(v + j, m, f(_mm512_maskz_loadu_ps(m, v + j)));
  }
}

void to_bf16(const float* x, uint16_t* y, size_t n) {
  size_t i = 0;
  for (; i + 16 <= n; i += 16)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm512_cvtneps_pbh(_mm512_loadu_ps(x + i)));
  for (; i < n; ++i) y[i] = f2bf(x[i]);
}

template <int R>
void kern(const uint16_t* X, int ldx, const Bf16Packed& B, int b, float* Y, int ldy) {
  const int K2 = B.k / 2;
  __m512 acc[R][2];
  for (int r = 0; r < R; ++r) acc[r][0] = _mm512_setzero_ps(), acc[r][1] = _mm512_setzero_ps();
  const uint32_t* xr[R];
  for (int r = 0; r < R; ++r) xr[r] = reinterpret_cast<const uint32_t*>(X + size_t(r) * ldx);
  const uint32_t* wp = B.w.data() + size_t(b) * K2 * 32;
  for (int kp = 0; kp < K2; ++kp) {
    const __m512i w0 = _mm512_loadu_si512(wp + size_t(kp) * 32), w1 = _mm512_loadu_si512(wp + size_t(kp) * 32 + 16);
    for (int r = 0; r < R; ++r) {
      const __m512i a = _mm512_set1_epi32(int(xr[r][kp]));
      acc[r][0] = _mm512_dpbf16_ps(acc[r][0], a, w0);
      acc[r][1] = _mm512_dpbf16_ps(acc[r][1], a, w1);
    }
  }
  const int c0 = b * 32, nv = std::min(32, B.n - c0);
  const __mmask16 m0 = nv >= 16 ? 0xFFFF : __mmask16((1u << nv) - 1);
  const __mmask16 m1 = nv >= 32 ? 0xFFFF : nv > 16 ? __mmask16((1u << (nv - 16)) - 1) : 0;
  __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
  if (!B.bias.empty()) b0 = _mm512_maskz_loadu_ps(m0, B.bias.data() + c0), b1 = _mm512_maskz_loadu_ps(m1, B.bias.data() + c0 + 16);
  for (int r = 0; r < R; ++r) {
    float* y = Y + size_t(r) * ldy + c0;
    _mm512_mask_storeu_ps(y, m0, _mm512_add_ps(acc[r][0], b0));
    if (m1) _mm512_mask_storeu_ps(y + 16, m1, _mm512_add_ps(acc[r][1], b1));
  }
}

void rows_block(const uint16_t* X, int ldx, int M, const Bf16Packed& B, int b, float* Y, int ldy) {
  int r = 0;
  for (; r + 8 <= M; r += 8) kern<8>(X + size_t(r) * ldx, ldx, B, b, Y + size_t(r) * ldy, ldy);
  const uint16_t* x = X + size_t(r) * ldx;
  float* y = Y + size_t(r) * ldy;
  switch (M - r) {
    case 7: kern<7>(x, ldx, B, b, y, ldy); break;
    case 6: kern<6>(x, ldx, B, b, y, ldy); break;
    case 5: kern<5>(x, ldx, B, b, y, ldy); break;
    case 4: kern<4>(x, ldx, B, b, y, ldy); break;
    case 3: kern<3>(x, ldx, B, b, y, ldy); break;
    case 2: kern<2>(x, ldx, B, b, y, ldy); break;
    case 1: kern<1>(x, ldx, B, b, y, ldy); break;
    default: break;
  }
}

// Y[r][0 .. 16 H) += X[r][0 .. 2 np) * W, W = np packed pairs of one 32-column block (masked to nv columns)
template <int R, int H>
void kern_acc(const uint16_t* X, int ldx, const uint32_t* w, int np, float* Y, int ldy, int nv) {
  const __mmask16 m0 = nv >= 16 ? 0xFFFF : __mmask16((1u << nv) - 1);
  const __mmask16 m1 = nv >= 32 ? 0xFFFF : nv > 16 ? __mmask16((1u << (nv - 16)) - 1) : 0;
  __m512 acc[R][H];
  for (int r = 0; r < R; ++r) {
    acc[r][0] = _mm512_maskz_loadu_ps(m0, Y + size_t(r) * ldy);
    if (H > 1) acc[r][H - 1] = _mm512_maskz_loadu_ps(m1, Y + size_t(r) * ldy + 16);
  }
  const uint32_t* xr[R];
  for (int r = 0; r < R; ++r) xr[r] = reinterpret_cast<const uint32_t*>(X + size_t(r) * ldx);
  for (int kp = 0; kp < np; ++kp) {
    const __m512i w0 = _mm512_loadu_si512(w + size_t(kp) * 32);
    const __m512i w1 = H > 1 ? _mm512_loadu_si512(w + size_t(kp) * 32 + 16) : w0;
    for (int r = 0; r < R; ++r) {
      const __m512i a = _mm512_set1_epi32(int(xr[r][kp]));
      acc[r][0] = _mm512_dpbf16_ps(acc[r][0], a, w0);
      if (H > 1) acc[r][H - 1] = _mm512_dpbf16_ps(acc[r][H - 1], a, w1);
    }
  }
  for (int r = 0; r < R; ++r) {
    _mm512_mask_storeu_ps(Y + size_t(r) * ldy, m0, acc[r][0]);
    if (H > 1) _mm512_mask_storeu_ps(Y + size_t(r) * ldy + 16, m1, acc[r][H - 1]);
  }
}

template <int H>
void rows_acc(const uint16_t* X, int ldx, int M, const uint32_t* w, int np, float* Y, int ldy, int nv) {
  int r = 0;
  for (; r + 8 <= M; r += 8) kern_acc<8, H>(X + size_t(r) * ldx, ldx, w, np, Y + size_t(r) * ldy, ldy, nv);
  for (; r + 4 <= M; r += 4) kern_acc<4, H>(X + size_t(r) * ldx, ldx, w, np, Y + size_t(r) * ldy, ldy, nv);
  for (; r < M; ++r) kern_acc<1, H>(X + size_t(r) * ldx, ldx, w, np, Y + size_t(r) * ldy, ldy, nv);
}

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

void bf16_pack(const uint16_t* src, int n, int k, long long sn, long long sk, Bf16Packed& o) {
  if (k % 2) throw std::runtime_error("bf16_pack: k must be even");
  o.n = n, o.k = k, o.nb = (n + 31) / 32;
  const int K2 = k / 2;
  o.w.assign(size_t(o.nb) * K2 * 32, 0u);
  for (int b = 0; b < o.nb; ++b)
    for (int c = 0; c < 32; ++c) {
      const int j = b * 32 + c;
      if (j >= n) break;
      uint32_t* d = o.w.data() + size_t(b) * K2 * 32 + c;
      const uint16_t* s = src + j * sn;
      for (int kp = 0; kp < K2; ++kp) d[size_t(kp) * 32] = uint32_t(s[2 * kp * sk]) | uint32_t(s[(2 * kp + 1) * sk]) << 16;
    }
}

void bf16_gemm(const uint16_t* X, int ldx, int M, const Bf16Packed& B, float* Y, int ldy, bool par) {
  constexpr int MT = 64;
  const int mt = (M + MT - 1) / MT;
  if (!par) {
    for (int b = 0; b < B.nb; ++b) rows_block(X, ldx, M, B, b, Y, ldy);
    return;
  }
  const int nb = B.nb, jobs = mt * nb;
#pragma omp parallel for schedule(dynamic)
  for (int j = 0; j < jobs; ++j) {
    {
      const int t = j / nb, b = j % nb, r0 = t * MT;
      rows_block(X + size_t(r0) * ldx, ldx, std::min(MT, M - r0), B, b, Y + size_t(r0) * ldy, ldy);
    }
  }
}

// ------------------------------------------------------------------ image

namespace {

std::wstring widen(const std::string& s) {
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
  std::wstring w(size_t(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
  return w;
}

template <class T>
struct Com {
  T* p = nullptr;
  ~Com() {
    if (p) p->Release();
  }
  T** operator&() { return &p; }
  T* operator->() { return p; }
};

void check(HRESULT hr, const char* what) {
  if (FAILED(hr)) {
    char b[96];
    std::snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(hr));
    throw std::runtime_error(b);
  }
}

// RGB bytes of the first frame
std::vector<uint8_t> decode(const std::string& path, int& w, int& h) {
  const HRESULT ci = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  struct Uninit {
    bool on;
    ~Uninit() {
      if (on) CoUninitialize();
    }
  } un{ci == S_OK || ci == S_FALSE};  // after the COM objects below are released
  Com<IWICImagingFactory> f;
  check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f)), "WIC factory");
  Com<IWICBitmapDecoder> dec;
  check(f->CreateDecoderFromFilename(widen(path).c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec),
        "open image");
  Com<IWICBitmapFrameDecode> fr;
  check(dec->GetFrame(0, &fr), "image frame");
  Com<IWICFormatConverter> cv;
  check(f->CreateFormatConverter(&cv), "WIC converter");
  check(cv->Initialize(fr.p, GUID_WICPixelFormat24bppRGB, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom),
        "convert to RGB");
  UINT uw = 0, uh = 0;
  check(cv->GetSize(&uw, &uh), "image size");
  w = int(uw), h = int(uh);
  std::vector<uint8_t> rgb(size_t(w) * h * 3);
  check(cv->CopyPixels(nullptr, UINT(w * 3), UINT(rgb.size()), rgb.data()), "decode image");
  return rgb;
}

// PIL's resample coefficients (ImagingResample, BICUBIC a = -0.5, antialiased when shrinking)
struct Taps {
  std::vector<int> lo, cnt;
  std::vector<float> w;
  int K = 0;
};
Taps taps(int in, int out) {
  auto cubic = [](double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
  };
  const double scale = double(in) / out, fs = std::max(scale, 1.0), sup = 2.0 * fs;
  Taps t;
  t.K = int(std::ceil(sup)) * 2 + 1;
  t.lo.resize(out), t.cnt.resize(out), t.w.assign(size_t(out) * t.K, 0.f);
  for (int x = 0; x < out; ++x) {
    const double c = (x + 0.5) * scale;
    int lo = int(c - sup + 0.5), hi = int(c + sup + 0.5);
    lo = std::max(lo, 0), hi = std::min(hi, in);
    double ws[64], sum = 0;
    const int n = std::min(hi - lo, t.K);
    for (int j = 0; j < n; ++j) ws[j] = cubic((j + lo - c + 0.5) / fs), sum += ws[j];
    for (int j = 0; j < n; ++j) t.w[size_t(x) * t.K + j] = float(sum != 0 ? ws[j] / sum : 0);
    t.lo[x] = lo, t.cnt[x] = n;
  }
  return t;
}
// torchvision resize(BICUBIC, antialias=True) of a uint8 image, as the transformers processors call
// it. Its uint8 path works like PIL: separable AA bicubic (the taps above, a = -0.5), horizontal then
// vertical, rounded to 8 bits after each pass (checked against torchvision 0.25: 0.2% of the pixels
// differ by 1 when shrinking 3840 -> 1344; rounding only at the end gave 5.8%).
// src: pixel (x, y) channel c at src[y * stride + x * bpp + ch[c]]. out: [hb][wb][3], (x / 255 - 0.5) / 0.5.
inline uint8_t clip8(float v) { return uint8_t(std::min(255.f, std::max(0.f, std::floor(v + 0.5f)))); }

void resize_rgb(const uint8_t* src, int w, int h, long long stride, int bpp, const int ch[3], int wb, int hb, float* out) {
  std::vector<uint8_t> mid(size_t(h) * wb * 3);
  const Taps tx = taps(w, wb), ty = taps(h, hb);
#pragma omp parallel for schedule(static)
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = src + y * stride;
    for (int x = 0; x < wb; ++x) {
      float s[3] = {0, 0, 0};
      const float* wt = tx.w.data() + size_t(x) * tx.K;
      for (int j = 0; j < tx.cnt[x]; ++j) {
        const uint8_t* p = row + size_t(tx.lo[x] + j) * bpp;
        for (int c = 0; c < 3; ++c) s[c] += wt[j] * p[ch[c]];
      }
      for (int c = 0; c < 3; ++c) mid[(size_t(y) * wb + x) * 3 + c] = clip8(s[c]);
    }
  }
#pragma omp parallel for schedule(static)
  for (int y = 0; y < hb; ++y) {
    const float* wt = ty.w.data() + size_t(y) * ty.K;
    for (int x = 0; x < wb; ++x) {
      float s[3] = {0, 0, 0};
      for (int j = 0; j < ty.cnt[y]; ++j) {
        const uint8_t* p = mid.data() + (size_t(ty.lo[y] + j) * wb + x) * 3;
        for (int c = 0; c < 3; ++c) s[c] += wt[j] * p[c];
      }
      for (int c = 0; c < 3; ++c) {
        out[(size_t(y) * wb + x) * 3 + c] = (clip8(s[c]) / 255.f - 0.5f) / 0.5f;
      }
    }
  }
}

// Qwen2VLImageProcessor smart_resize (factor 32)
void smart_resize_image(int h, int w, int max_pixels, int min_pixels, int& hb, int& wb) {
  const int F = 32;
  auto rnd = [](double v) { return int(std::nearbyint(v)); };  // Python round(): half to even
  hb = std::max(F, rnd(double(h) / F) * F), wb = std::max(F, rnd(double(w) / F) * F);
  if (double(hb) * wb > max_pixels) {
    const double beta = std::sqrt(double(h) * w / max_pixels);
    hb = std::max(F, int(std::floor(h / beta / F)) * F), wb = std::max(F, int(std::floor(w / beta / F)) * F);
  } else if (double(hb) * wb < min_pixels) {
    const double beta = std::sqrt(double(min_pixels) / (double(h) * w));
    hb = int(std::ceil(h * beta / F)) * F, wb = int(std::ceil(w * beta / F)) * F;
  }
}

// Qwen3VLVideoProcessor smart_resize (factor 32, temporal factor 2): the pixel budget covers all frames
void smart_resize_video(int frames, int h, int w, long long max_pixels, long long min_pixels, int& hb, int& wb) {
  const int F = 32, TF = 2;
  if (h < F || w < F) {
    const double s = std::max(double(F) / h, double(F) / w);
    h = int(h * s), w = int(w * s);
  }
  if (double(std::max(h, w)) / std::min(h, w) > 200) throw std::runtime_error("video: aspect ratio above 200");
  auto rnd = [](double v) { return int(std::nearbyint(v)); };
  hb = rnd(double(h) / F) * F, wb = rnd(double(w) / F) * F;
  const double tb = std::ceil(double(frames) / TF) * TF;
  if (tb * hb * wb > double(max_pixels)) {
    const double beta = std::sqrt(tb * h * w / double(max_pixels));
    hb = std::max(F, int(std::floor(h / beta / F)) * F), wb = std::max(F, int(std::floor(w / beta / F)) * F);
  } else if (tb * hb * wb < double(min_pixels)) {
    const double beta = std::sqrt(double(min_pixels) / (tb * h * w));
    hb = int(std::ceil(h * beta / F)) * F, wb = int(std::ceil(w * beta / F)) * F;
  }
}

}  // namespace

VisionImage load_image(const std::string& path, int max_pixels, int min_pixels) {
  int w, h;
  const auto rgb = decode(path, w, h);
  int hb, wb;
  smart_resize_image(h, w, max_pixels, min_pixels, hb, wb);
  VisionImage im;
  im.src_w = w, im.src_h = h, im.gh = hb / 16, im.gw = wb / 16, im.frames = 1;
  im.px.resize(size_t(hb) * wb * 3);
  const int ch[3] = {0, 1, 2};
  resize_rgb(rgb.data(), w, h, (long long)w * 3, 3, ch, wb, hb, im.px.data());
  return im;
}

VisionImage load_video(const std::string& path, long long max_pixels, long long min_pixels, double sample_fps,
                       int min_frames, int max_frames) {
  const HRESULT ci = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  struct Uninit {
    bool co;
    bool mf = false;
    ~Uninit() {
      if (mf) MFShutdown();
      if (co) CoUninitialize();
    }
  } un{ci == S_OK || ci == S_FALSE};
  check(MFStartup(MF_VERSION, MFSTARTUP_NOSOCKET), "MFStartup");
  un.mf = true;
  VisionImage im;
  {
    Com<IMFAttributes> at;
    check(MFCreateAttributes(&at, 1), "MF attributes");
    at->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    Com<IMFSourceReader> rd;
    check(MFCreateSourceReaderFromURL(widen(path).c_str(), at.p, &rd), "open video");
    const DWORD VS = DWORD(MF_SOURCE_READER_FIRST_VIDEO_STREAM);
    rd->SetStreamSelection(DWORD(MF_SOURCE_READER_ALL_STREAMS), FALSE);
    check(rd->SetStreamSelection(VS, TRUE), "video stream");
    {
      Com<IMFMediaType> mt;
      check(MFCreateMediaType(&mt), "media type");
      mt->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
      mt->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
      check(rd->SetCurrentMediaType(VS, nullptr, mt.p), "decode to RGB32");
    }
    UINT32 w = 0, h = 0, fn = 0, fd = 1;
    LONG stride = 0;
    int cx = 0, cy = 0, cw = 0, chh = 0;  // display aperture
    auto read_type = [&]() {
      Com<IMFMediaType> cur;
      check(rd->GetCurrentMediaType(VS, &cur), "video type");
      check(MFGetAttributeSize(cur.p, MF_MT_FRAME_SIZE, &w, &h), "frame size");
      if (FAILED(MFGetAttributeRatio(cur.p, MF_MT_FRAME_RATE, &fn, &fd)) || fd == 0) fn = 0, fd = 1;
      UINT32 s = 0;
      if (SUCCEEDED(cur->GetUINT32(MF_MT_DEFAULT_STRIDE, &s))) stride = LONG(s);
      else check(MFGetStrideForBitmapInfoHeader(MFVideoFormat_RGB32.Data1, w, &stride), "stride");
      MFVideoArea a{};
      cx = 0, cy = 0, cw = int(w), chh = int(h);
      if (SUCCEEDED(cur->GetBlob(MF_MT_MINIMUM_DISPLAY_APERTURE, reinterpret_cast<UINT8*>(&a), sizeof a, nullptr)) &&
          a.Area.cx > 0 && a.Area.cy > 0)
        cx = a.OffsetX.value, cy = a.OffsetY.value, cw = int(a.Area.cx), chh = int(a.Area.cy);
    };
    read_type();
    PROPVARIANT var;
    PropVariantInit(&var);
    double dur = 0;
    if (SUCCEEDED(rd->GetPresentationAttribute(DWORD(MF_SOURCE_READER_MEDIASOURCE), MF_PD_DURATION, &var)))
      dur = double(var.uhVal.QuadPart) / 1e7;
    PropVariantClear(&var);
    const double fps = fn ? double(fn) / fd : 24.0;  // the processor's default when the fps is unknown
    const int total = std::max(1, int(std::llround(dur * fps)));
    // Qwen3VLVideoProcessor.sample_frames: fps frames per second, clamped, uniformly spaced
    int num = int(double(total) / fps * sample_fps);
    num = std::min(std::min(std::max(num, min_frames), max_frames), total);
    std::vector<int> idx(static_cast<size_t>(num));
    const double step = num > 1 ? double(total - 1) / (num - 1) : 0.0;  // np.linspace: arange * step, last = stop
    for (int i = 0; i < num; ++i) idx[size_t(i)] = int(std::nearbyint(i == num - 1 ? double(total - 1) : i * step));
    int hb, wb;
    smart_resize_video(num, chh, cw, max_pixels, min_pixels, hb, wb);
    const size_t fsz = size_t(hb) * wb * 3;
    const int nf = num + num % 2;  // patchify repeats the last frame
    im.px.assign(fsz * nf, 0.f);
    im.src_w = cw, im.src_h = chh, im.gh = hb / 16, im.gw = wb / 16, im.frames = nf;
    im.fps = fps, im.total_frames = total, im.indices = idx;
    const int bgr[3] = {2, 1, 0};
    int k = 0, next = 0, last_done = -1;
    while (next < num) {
      DWORD flags = 0;
      LONGLONG ts = 0;
      Com<IMFSample> smp;
      check(rd->ReadSample(VS, 0, nullptr, &flags, &ts, &smp), "read video");
      if (flags & MF_SOURCE_READERF_ENDOFSTREAM) break;
      if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED) read_type();
      if (!smp.p) continue;
      if (idx[size_t(next)] == k) {
        Com<IMFMediaBuffer> buf;
        check(smp->ConvertToContiguousBuffer(&buf), "video buffer");
        BYTE* data = nullptr;
        DWORD len = 0;
        check(buf->Lock(&data, nullptr, &len), "lock buffer");
        const long long st = stride;
        const uint8_t* top = stride >= 0 ? data : data + size_t(h - 1) * size_t(-stride);  // bottom-up RGB32
        const uint8_t* org = top + cy * st + cx * 4;
        resize_rgb(org, cw, chh, st, 4, bgr, wb, hb, im.px.data() + fsz * size_t(next));
        buf->Unlock();
        last_done = next++;
        while (next < num && idx[size_t(next)] == k)  // repeated index
          std::copy_n(im.px.data() + fsz * size_t(next - 1), fsz, im.px.data() + fsz * size_t(next)), last_done = next++;
      }
      ++k;
    }
    if (last_done < 0) throw std::runtime_error("video: no frames decoded");
    // fewer frames than the duration promised: the missing ones repeat the last decoded frame
    for (int i = last_done + 1; i < nf; ++i) std::copy_n(im.px.data() + fsz * size_t(i - 1), fsz, im.px.data() + fsz * size_t(i));
    if (next < num) {
      for (int i = next; i < num; ++i) im.indices[size_t(i)] = std::max(0, k - 1);
    }
    // processing_qwen4._calculate_timestamps: midpoint of each frame pair
    std::vector<int> ii = im.indices;
    if (ii.size() % 2) ii.push_back(ii.back());
    for (size_t i = 0; i < ii.size(); i += 2) im.timestamps.push_back((ii[i] / fps + ii[i + 1] / fps) / 2);
  }
  return im;
}

// ------------------------------------------------------------------ encoder

struct VisionEncoder::Impl {
  int D = 1152, NH = 16, HD = 72, FF = 4304, depth = 27, P = 16, G = 48, ODIM = 2048, threads = 8;
  double theta = 10000.0;
  struct Block {
    std::vector<float> n1w, n1b, n2w, n2b;
    Bf16Packed qkv, proj, fc1, fc2;
  };
  std::vector<Block> blocks;
  Bf16Packed patch, m1, m2;
  std::vector<float> pos, mnw, mnb;  // pos_embed [G*G][D]
};

VisionEncoder::VisionEncoder(const std::string& dir, int threads) : p_(std::make_unique<Impl>()) {
  std::ifstream f(dir + "/vision.json", std::ios::binary);
  if (!f) throw std::runtime_error("no vision.json in " + dir + " (tools/export_vision.py)");
  std::stringstream ss;
  ss << f.rdbuf();
  const json::Value h = json::parse(ss.str());
  const auto& vc = h["vision_config"];
  Impl& m = *p_;
  m.D = vc.get_int("hidden_size", 1152), m.NH = vc.get_int("num_heads", 16), m.FF = vc.get_int("intermediate_size", 4304);
  m.depth = vc.get_int("depth", 27), m.P = vc.get_int("patch_size", 16), m.ODIM = vc.get_int("out_hidden_size", 2048);
  m.G = int(std::lround(std::sqrt(vc.get_num("num_position_embeddings", 2304))));
  m.theta = vc.get_num("rope_theta", 10000.0);
  m.HD = m.D / m.NH;
  m.threads = threads > 0 ? threads : omp_get_max_threads();
  image_id_ = h.get_int("image_token_id", -1), vstart_id_ = h.get_int("vision_start_token_id", -1);
  vend_id_ = h.get_int("vision_end_token_id", -1);
  video_id_ = h.get_int("video_token_id", 248057);
  if (vc.get_int("spatial_merge_size", 2) != 2 || vc.get_int("temporal_patch_size", 2) != 2 || vc.get_int("in_channels", 3) != 3)
    throw std::runtime_error("vision: unsupported config");

  MappedFile file(dir + "/vision.bin");
  const auto& tt = h["tensors"];
  auto raw = [&](const std::string& n, int64_t numel) {
    const auto& t = tt[n];
    if (t["dtype"].as_str() != "BF16") throw std::runtime_error("vision: " + n + " not bf16");
    int64_t c = 1;
    for (const auto& d : t["shape"].a) c *= d.as_int();
    if (c != numel) throw std::runtime_error("vision: shape of " + n);
    return reinterpret_cast<const uint16_t*>(file.data() + t["offset"].as_int());
  };
  auto vec = [&](const std::string& n, int64_t numel) {
    const uint16_t* r = raw(n, numel);
    std::vector<float> v(static_cast<size_t>(numel));
    for (int64_t i = 0; i < numel; ++i) v[size_t(i)] = bf2f(r[i]);
    return v;
  };
  auto lin = [&](const std::string& n, int out, int in, Bf16Packed& o) {
    bf16_pack(raw(n + ".weight", int64_t(out) * in), out, in, in, 1, o);
    o.bias = vec(n + ".bias", out);
  };
  m.blocks.resize(size_t(m.depth));
#pragma omp parallel for schedule(dynamic)
  for (int L = 0; L < m.depth; ++L) {
    auto& b = m.blocks[size_t(L)];
    const std::string p = "blocks." + std::to_string(L) + ".";
    b.n1w = vec(p + "norm1.weight", m.D), b.n1b = vec(p + "norm1.bias", m.D);
    b.n2w = vec(p + "norm2.weight", m.D), b.n2b = vec(p + "norm2.bias", m.D);
    lin(p + "attn.qkv", 3 * m.D, m.D, b.qkv);
    lin(p + "attn.proj", m.D, m.D, b.proj);
    lin(p + "mlp.linear_fc1", m.FF, m.D, b.fc1);
    lin(p + "mlp.linear_fc2", m.D, m.FF, b.fc2);
  }
  {  // Conv3d 2 x 16 x 16 as a matrix [D][3 * 2 * 16 * 16] (channel, frame, row, col)
    const int K = 3 * 2 * m.P * m.P;
    bf16_pack(raw("patch_embed.proj.weight", int64_t(m.D) * K), m.D, K, K, 1, m.patch);
    m.patch.bias = vec("patch_embed.proj.bias", m.D);
  }
  m.pos = vec("pos_embed.weight", int64_t(m.G) * m.G * m.D);
  m.mnw = vec("merger.norm.weight", m.D), m.mnb = vec("merger.norm.bias", m.D);
  lin("merger.linear_fc1", 4 * m.D, 4 * m.D, m.m1);
  lin("merger.linear_fc2", m.ODIM, 4 * m.D, m.m2);
}

VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::out_dim() const { return p_->ODIM; }

std::vector<float> VisionEncoder::encode(const VisionImage& im, const std::function<void(int, int)>& progress) {
  return std::move(encode_batch({&im}, progress)[0]);
}

std::vector<std::vector<float>> VisionEncoder::encode_batch(const std::vector<const VisionImage*>& ims,
                                                            const std::function<void(int, int)>& progress) {
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<float>> res(ims.size());
  std::vector<Seg> all;
  long long patches = 0;
  for (size_t i = 0; i < ims.size(); ++i) {  // an image is its frame twice; a video, pairs of frames
    const VisionImage& im = *ims[i];
    if (im.frames > 1 && im.frames % 2) throw std::runtime_error("vision: odd frame count");
    if (im.gh % 2 || im.gw % 2 || im.gh <= 0 || im.gw <= 0) throw std::runtime_error("vision: grid must be even");
    const int groups = im.frames <= 1 ? 1 : im.frames / 2, T = im.gh * im.gw / 4;
    const size_t fsz = size_t(im.gh) * 16 * im.gw * 16 * 3;
    res[i].resize(size_t(groups) * T * p_->ODIM);
    for (int g = 0; g < groups; ++g) {
      const float* f0 = im.px.data() + (im.frames <= 1 ? 0 : fsz * 2 * g);
      all.push_back({f0, im.frames <= 1 ? f0 : f0 + fsz, im.gh, im.gw, res[i].data() + size_t(g) * T * p_->ODIM});
      patches += im.gh * im.gw;
    }
  }
  int passes = 0;
  for (size_t i = 0, done = 0; i < all.size();) {  // in order, as many pairs as fit in max_patches
    std::vector<Seg> s;
    long long n = 0;
    while (i < all.size() && (s.empty() || n + all[i].gh * all[i].gw <= max_patches)) n += all[i].gh * all[i].gw, s.push_back(all[i++]);
    pass(s);
    ++passes, done += s.size();
    if (progress) progress(int(done), int(all.size()));
  }
  last_ms = ms_since(t0);
  static const bool prof = std::getenv("XE_VISION_PROF") != nullptr;
  if (prof) {
    static const char* names[] = {"patch+pos", "layernorm", "qkv", "rope", "pack", "attention", "proj", "fc1", "gelu", "fc2", "residual", "merger"};
    std::fprintf(stderr, "vision %d pair(s), %lld patches, %d pass(es), %.0f ms:", int(all.size()), patches, passes, last_ms);
    for (int i = 0; i < 12; ++i) std::fprintf(stderr, " %s %.0f", names[i], prof_[i]);
    std::fprintf(stderr, "\n");
    std::fill(std::begin(prof_), std::end(prof_), 0.0);
  }
  return res;
}

void VisionEncoder::pass(const std::vector<Seg>& segs) {
  Impl& m = *p_;
  const int D = m.D, HD = m.HD, NH = m.NH, P = m.P, NS = int(segs.size());
  std::vector<int> s0(size_t(NS) + 1, 0);  // first row of each segment
  for (int s = 0; s < NS; ++s) s0[size_t(s) + 1] = s0[size_t(s)] + segs[size_t(s)].gh * segs[size_t(s)].gw;
  const int N = s0[size_t(NS)], K0 = 3 * 2 * P * P;
  auto mm = [&](const uint16_t* X, int ldx, int M, const Bf16Packed& B, float* Y, int ldy) { bf16_gemm(X, ldx, M, B, Y, ldy, true); };
  auto tp0 = std::chrono::steady_clock::now();
  auto tick = [&](int part) {  // time since the last tick into prof_[part]
    const auto now = std::chrono::steady_clock::now();
    prof_[part] += std::chrono::duration<double, std::milli>(now - tp0).count();
    tp0 = now;
  };
  // patches in merge order, segment after segment
  std::vector<int> pr(N), pc(N), sg(N);
  for (int s = 0, i = 0; s < NS; ++s) {
    const int gh = segs[size_t(s)].gh, gw = segs[size_t(s)].gw;
    for (int br = 0; br < gh / 2; ++br)
      for (int bc = 0; bc < gw / 2; ++bc)
        for (int ir = 0; ir < 2; ++ir)
          for (int ic = 0; ic < 2; ++ic) pr[i] = br * 2 + ir, pc[i] = bc * 2 + ic, sg[i] = s, ++i;
  }
  std::vector<uint16_t> xb(size_t(N) * std::max(K0, std::max(m.FF, 4 * D)));
  std::vector<float> x(size_t(N) * D), y(size_t(N) * std::max(3 * D, m.FF)), hbuf(size_t(N) * D);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < N; ++i) {
    const Seg& sgm = segs[size_t(sg[i])];
    const int W = sgm.gw * P;
    for (int c = 0; c < 3; ++c)
      for (int py = 0; py < P; ++py)
        for (int px = 0; px < P; ++px)
          for (int tp = 0; tp < 2; ++tp)
            xb[size_t(i) * K0 + ((c * 2 + tp) * P + py) * P + px] =
                f2bf((tp ? sgm.f1 : sgm.f0)[(size_t(pr[i] * P + py) * W + pc[i] * P + px) * 3 + c]);
  }
  bf16_gemm(xb.data(), K0, N, m.patch, x.data(), D, true);
  // bilinear position embedding (align_corners), per segment
  for (int s = 0; s < NS; ++s) {
    const int gh = segs[size_t(s)].gh, gw = segs[size_t(s)].gw;
    auto grid = [&](int n, std::vector<int>& lo, std::vector<int>& hi, std::vector<float>& f) {
      lo.resize(n), hi.resize(n), f.resize(n);
      for (int i = 0; i < n; ++i) {
        const float v = n > 1 ? float(double(i) * (m.G - 1) / (n - 1)) : 0.f;  // torch.linspace
        lo[i] = int(v), hi[i] = std::min(lo[i] + 1, m.G - 1), f[i] = v - float(lo[i]);
      }
    };
    std::vector<int> hl, hh, wl, wh;
    std::vector<float> dh, dw;
    grid(gh, hl, hh, dh), grid(gw, wl, wh, dw);
#pragma omp parallel for schedule(static)
    for (int i = s0[size_t(s)]; i < s0[size_t(s) + 1]; ++i) {
      const int r = pr[i], c = pc[i];
      const float w00 = (1 - dh[r]) * (1 - dw[c]), w01 = (1 - dh[r]) * dw[c], w10 = dh[r] * (1 - dw[c]), w11 = dh[r] * dw[c];
      const float *e00 = &m.pos[size_t(hl[r] * m.G + wl[c]) * D], *e01 = &m.pos[size_t(hl[r] * m.G + wh[c]) * D];
      const float *e10 = &m.pos[size_t(hh[r] * m.G + wl[c]) * D], *e11 = &m.pos[size_t(hh[r] * m.G + wh[c]) * D];
      float* xi = &x[size_t(i) * D];
      for (int d = 0; d < D; ++d) xi[d] += e00[d] * w00 + e01[d] * w01 + e10[d] * w10 + e11[d] * w11;
    }
  }
  tick(0);
  // 2-D RoPE tables: dims [0, HD/4) rows, [HD/4, HD/2) cols, repeated for the second half
  const int half = HD / 2, quarter = HD / 4;
  std::vector<float> cs(size_t(N) * half), sn(size_t(N) * half);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < half; ++j) {
      const int f = j % quarter;
      const float inv = float(1.0 / std::pow(m.theta, double(2 * f) / half));
      const float a = float(j < quarter ? pr[i] : pc[i]) * inv;
      cs[size_t(i) * half + j] = std::cos(a), sn[size_t(i) * half + j] = std::sin(a);
    }
  auto layer_norm = [&](const float* in, const std::vector<float>& w, const std::vector<float>& b, uint16_t* out) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
      const float* v = in + size_t(i) * D;
      double mu = 0, var = 0;
      for (int d = 0; d < D; ++d) mu += v[d];
      mu /= D;
      for (int d = 0; d < D; ++d) var += (v[d] - mu) * (v[d] - mu);
      const float r = float(1.0 / std::sqrt(var / D + 1e-6)), mf = float(mu);
      float tmp[4608];
      for (int d = 0; d < D; ++d) tmp[d] = (v[d] - mf) * r * w[d] + b[d];
      to_bf16(tmp, out + size_t(i) * D, size_t(D));
    }
  };
  // attention scratch: per head q/k/v bf16, packed K and V^T, per-thread score blocks
  constexpr int QB = 64, KB = 512;  // query rows per task, keys per block
  std::vector<uint16_t> qh(size_t(NH) * N * HD), kh(size_t(NH) * N * HD), vh(size_t(NH) * N * HD);
  std::vector<Bf16Packed> kp(size_t(NS) * NH), vp(size_t(NS) * NH);  // [segment][head]
  struct Job {
    int s, q0;
  };
  std::vector<Job> jobs;  // query blocks of every segment
  for (int s = 0; s < NS; ++s)
    for (int q0 = 0; q0 < s0[size_t(s) + 1] - s0[size_t(s)]; q0 += 64) jobs.push_back({s, q0});
  const int nj = int(jobs.size());
  const int nt = m.threads;
  std::vector<std::vector<float>> sbuf(nt);
  std::vector<std::vector<uint16_t>> pbuf(nt);
  std::vector<float> ob(size_t(N) * D);
  std::vector<uint16_t> obb(size_t(N) * D);
  const float scale = 1.f / std::sqrt(float(HD));
  for (int L = 0; L < m.depth; ++L) {
    auto& b = m.blocks[size_t(L)];
    tick(10);
    layer_norm(x.data(), b.n1w, b.n1b, xb.data());
    tick(1);
    mm(xb.data(), D, N, b.qkv, y.data(), 3 * D);
    tick(2);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
      const float* row = &y[size_t(i) * 3 * D];
      const float *c = &cs[size_t(i) * half], *s = &sn[size_t(i) * half];
      for (int hh = 0; hh < NH; ++hh)
        for (int part = 0; part < 3; ++part) {
          const float* v = row + part * D + hh * HD;
          uint16_t* o = (part == 0 ? qh : part == 1 ? kh : vh).data() + (size_t(hh) * N + i) * HD;
          if (part == 2) {
            to_bf16(v, o, size_t(HD));
            continue;
          }
          float t[128];
          for (int j = 0; j < half; ++j) {
            t[j] = v[j] * c[j] - v[j + half] * s[j];
            t[j + half] = v[j + half] * c[j] + v[j] * s[j];
          }
          to_bf16(t, o, size_t(HD));
        }
    }
    tick(3);
#pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < NS * NH; ++j) {
      const int s = j / NH, hh = j % NH, ns = s0[size_t(s) + 1] - s0[size_t(s)];
      const uint16_t *k = kh.data() + (size_t(hh) * N + s0[size_t(s)]) * HD, *v = vh.data() + (size_t(hh) * N + s0[size_t(s)]) * HD;
      bf16_pack(k, ns, HD, HD, 1, kp[size_t(j)]);  // S = Q K^T: K rows as outputs
      bf16_pack(v, HD, ns, 1, HD, vp[size_t(j)]);  // O = P V: V^T rows as outputs
    }
    tick(4);
#pragma omp parallel for schedule(dynamic) num_threads(nt)
    for (int j = 0; j < NH * nj; ++j) {
      {
        const int hh = j / nj, sgi = jobs[size_t(j % nj)].s, sb = s0[size_t(sgi)], Ns = s0[size_t(sgi) + 1] - sb;
        const int tid = omp_get_thread_num(), q0 = sb + jobs[size_t(j % nj)].q0, nq = std::min(QB, sb + Ns - q0);
        auto& S = sbuf[tid];
        auto& Pb = pbuf[tid];
        if (S.size() < size_t(QB) * KB) S.resize(size_t(QB) * KB), Pb.resize(size_t(QB) * KB);
        // O accumulates P V over key blocks of KB with an online softmax (running max m, sum l)
        float* o = ob.data() + size_t(q0) * D + hh * HD;
        float mrow[QB], lrow[QB];
        for (int r = 0; r < nq; ++r) {
          mrow[r] = -1e30f, lrow[r] = 0.f;
          std::memset(o + size_t(r) * D, 0, sizeof(float) * HD);
        }
        const uint16_t* q = qh.data() + (size_t(hh) * N + q0) * HD;
        const Bf16Packed &K = kp[size_t(sgi) * NH + hh], &V = vp[size_t(sgi) * NH + hh];
        const int K2 = V.k / 2;
        for (int k0 = 0; k0 < Ns; k0 += KB) {
          const int nk = std::min(KB, Ns - k0);
          for (int b = k0 / 32; b < (k0 + nk + 31) / 32; ++b) rows_block(q, HD, nq, K, b, S.data() - k0, KB);
          for (int r = 0; r < nq; ++r) {
            float* sr = S.data() + size_t(r) * KB;
            __m512 vm = _mm512_set1_ps(-1e30f);
            int j = 0;
            for (; j + 16 <= nk; j += 16) vm = _mm512_max_ps(vm, _mm512_loadu_ps(sr + j));
            if (j < nk) vm = _mm512_max_ps(vm, _mm512_mask_loadu_ps(_mm512_set1_ps(-1e30f), tail_mask(nk - j), sr + j));
            const float mn = std::max(mrow[r], _mm512_reduce_max_ps(vm));
            const float alpha = std::exp((mrow[r] - mn) * scale);
            const __m512 vs = _mm512_set1_ps(scale), vb = _mm512_set1_ps(-mn * scale);
            __m512 sum = _mm512_setzero_ps();
            map512(sr, nk, [&](__m512 x) {
              const __m512 e = exp512(_mm512_fmadd_ps(x, vs, vb));
              sum = _mm512_add_ps(sum, e);
              return e;
            });
            if (nk % 16) {  // map512 zero-fills the tail lanes, whose exp must not count
              const __mmask16 dead = __mmask16(~tail_mask(nk % 16));
              const __m512 e0 = exp512(vb);
              sum = _mm512_mask_sub_ps(sum, dead, sum, e0);
            }
            lrow[r] = lrow[r] * alpha + _mm512_reduce_add_ps(sum);
            mrow[r] = mn;
            to_bf16(sr, Pb.data() + size_t(r) * KB, size_t(nk));
            if (alpha != 1.f) map512(o + size_t(r) * D, HD, [&](__m512 v) { return _mm512_mul_ps(v, _mm512_set1_ps(alpha)); });
          }
          for (int b = 0; b < V.nb; ++b) {
            const int nv = std::min(32, V.n - b * 32);
            const uint32_t* w = V.w.data() + size_t(b) * K2 * 32 + size_t(k0 / 2) * 32;
            if (nv > 16)
              rows_acc<2>(Pb.data(), KB, nq, w, nk / 2, o + b * 32, D, nv);
            else
              rows_acc<1>(Pb.data(), KB, nq, w, nk / 2, o + b * 32, D, nv);
          }
        }
        for (int r = 0; r < nq; ++r) {
          const float inv = 1.f / lrow[r];
          map512(o + size_t(r) * D, HD, [&](__m512 v) { return _mm512_mul_ps(v, _mm512_set1_ps(inv)); });
        }
      }
    }
    tick(5);
    to_bf16(ob.data(), obb.data(), ob.size());
    mm(obb.data(), D, N, b.proj, hbuf.data(), D);
    tick(6);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N * D; ++i) x[size_t(i)] += hbuf[size_t(i)];
    tick(10);
    layer_norm(x.data(), b.n2w, b.n2b, xb.data());
    tick(1);
    mm(xb.data(), D, N, b.fc1, y.data(), m.FF);
    tick(7);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
      float* v = &y[size_t(i) * m.FF];
      map512(v, m.FF, gelu_tanh512);
      to_bf16(v, xb.data() + size_t(i) * m.FF, size_t(m.FF));
    }
    tick(8);
    mm(xb.data(), m.FF, N, b.fc2, hbuf.data(), D);
    tick(9);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N * D; ++i) x[size_t(i)] += hbuf[size_t(i)];
  }
  tick(10);
  // merger: LN per patch, 4 patches of a block side by side, fc1, GELU (erf), fc2
  const int T = N / 4;
  layer_norm(x.data(), m.mnw, m.mnb, xb.data());  // [N][D] == [T][4D]
  std::vector<float> h1(size_t(T) * 4 * D);
  mm(xb.data(), 4 * D, T, m.m1, h1.data(), 4 * D);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < T; ++i) {
    float* v = &h1[size_t(i) * 4 * D];
    map512(v, 4 * D, gelu_erf512);
    to_bf16(v, xb.data() + size_t(i) * 4 * D, size_t(4) * D);
  }
  std::vector<float> eo;
  float* out = NS == 1 ? segs[0].out : (eo.resize(size_t(T) * m.ODIM), eo.data());
  mm(xb.data(), 4 * D, T, m.m2, out, m.ODIM);
  if (NS > 1)
    for (int s = 0; s < NS; ++s)
      std::memcpy(segs[size_t(s)].out, eo.data() + size_t(s0[size_t(s)] / 4) * m.ODIM,
                  sizeof(float) * size_t(s0[size_t(s) + 1] - s0[size_t(s)]) / 4 * m.ODIM);
  tick(11);
}

}  // namespace xe
