// vision_test <myllm dir> <image> <out dir> [max_pixels]
//   writes pixels.bin (float32 [H][W][3]), embeds.bin (float32 [tokens][2048]), grid.txt;
//   compare with: python tools/vision_ref.py <myllm> --pixels <out>/pixels.bin --grid gh,gw --out <ref>
// XE_VISION_PIXELS=<file>,gh,gw[,frames]: encode these pixels instead of the image (same input as the reference).
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include "model/vision.h"

int main(int argc, char** argv) {
  // as triskelor: LLVM OpenMP workers sleep after 1 ms (spinning ones take the SoC's power from the NPU)
  if (!std::getenv("KMP_BLOCKTIME")) _putenv_s("KMP_BLOCKTIME", "1");
  if (argc < 4) {
    std::fprintf(stderr, "usage: vision_test <myllm dir> <image> <out dir> [max_pixels]\n");
    return 2;
  }
  try {
    const int maxp = argc > 4 ? std::atoi(argv[4]) : 1024 * 1024;
    auto t0 = std::chrono::steady_clock::now();
    xe::VisionImage im;
    if (const char* pf = std::getenv("XE_VISION_PIXELS")) {
      char path[1024];
      int gh = 0, gw = 0, nf = 1;
      const char* c1 = std::strchr(pf, ',');
      std::snprintf(path, sizeof path, "%.*s", int(c1 - pf), pf);
      std::sscanf(c1 + 1, "%d,%d,%d", &gh, &gw, &nf);
      im.gh = gh, im.gw = gw, im.frames = nf, im.px.resize(size_t(nf) * gh * gw * 256 * 3);
      std::FILE* f = std::fopen(path, "rb");
      if (!f || std::fread(im.px.data(), 4, im.px.size(), f) != im.px.size()) throw std::runtime_error("pixels file");
      std::fclose(f);
    } else {
      std::string ext = argv[2];
      ext = ext.substr(ext.find_last_of('.') + 1);
      for (auto& ch : ext) ch = char(std::tolower(static_cast<unsigned char>(ch)));
      if (ext == "mp4" || ext == "mov" || ext == "avi" || ext == "mkv" || ext == "wmv" || ext == "webm" || ext == "m4v")
        im = xe::load_video(argv[2], argc > 4 ? std::atoll(argv[4]) : 25165824LL);
      else
        im = xe::load_image(argv[2], maxp);
    }
    const double t_img = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    t0 = std::chrono::steady_clock::now();
    xe::VisionEncoder enc(argv[1]);
    const double t_load = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto e = enc.encode(im);
    const double ms_e = enc.last_ms;
    // XE_VISION_BATCH=<file>[,<file>...]: encode them together with the input in one batch and check
    // that every result is bit for bit the one it gets alone (no mixing between packed inputs)
    if (const char* bl = std::getenv("XE_VISION_BATCH")) {
      std::vector<xe::VisionImage> more;
      for (std::string s = bl; !s.empty();) {
        const size_t c = s.find(',');
        const std::string f = s.substr(0, c);
        const std::string fx = f.substr(f.find_last_of('.') + 1);
        more.push_back(fx == "mp4" || fx == "mov" || fx == "wmv" || fx == "avi" ? xe::load_video(f) : xe::load_image(f, maxp));
        s = c == std::string::npos ? "" : s.substr(c + 1);
      }
      std::vector<const xe::VisionImage*> all{&im};
      for (auto& v : more) all.push_back(&v);
      const auto tb = std::chrono::steady_clock::now();
      const auto r = enc.encode_batch(all);
      const double ms_b = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
      double ms_a = ms_e;
      bool same = r[0] == e;
      for (size_t i = 0; i < more.size(); ++i) {
        const auto ei = enc.encode(more[i]);
        ms_a += enc.last_ms;
        same = same && r[i + 1] == ei;
      }
      std::printf("batch of %zu: %.0f ms (one by one %.0f ms); results %s\n", all.size(), ms_b, ms_a,
                  same ? "identical bit for bit" : "DIFFER");
    }
    const int pairs = im.frames <= 1 ? 1 : im.frames / 2;
    std::printf("%dx%d, %d frame(s) -> grid %d x %d, %d tokens; decode+resize %.0f ms, load %.0f ms, encode %.0f ms\n", im.src_w,
                im.src_h, im.frames, im.gh, im.gw, pairs * im.gh * im.gw / 4, t_img, t_load, ms_e);
    const std::string out = argv[3];
    auto dump = [&](const char* n, const float* d, size_t cnt) {
      std::FILE* f = std::fopen((out + "/" + n).c_str(), "wb");
      if (!f) throw std::runtime_error("cannot write " + out);
      std::fwrite(d, 4, cnt, f);
      std::fclose(f);
    };
    dump("pixels.bin", im.px.data(), im.px.size());
    dump("embeds.bin", e.data(), e.size());
    std::FILE* g = std::fopen((out + "/grid.txt").c_str(), "w");
    std::fprintf(g, "%d %d\n", im.gh, im.gw);
    std::fclose(g);
    if (im.frames > 1) {
      std::FILE* fr = std::fopen((out + "/frames.txt").c_str(), "w");
      std::fprintf(fr, "total %d fps %g\nindices", im.total_frames, im.fps);
      for (int i : im.indices) std::fprintf(fr, " %d", i);
      std::fprintf(fr, "\ntimestamps");
      for (double s : im.timestamps) std::fprintf(fr, " %.1f", s);
      std::fprintf(fr, "\n");
      std::fclose(fr);
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
  return 0;
}
