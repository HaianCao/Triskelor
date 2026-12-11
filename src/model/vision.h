// vision.h - Qwen4 vision encoder (ViT, 27 blocks) and image preprocessing, CPU (AVX-512 BF16).
//
// Mirrors tools/vision_ref.py (refs/qwen4/modeling_qwen4_moe.py Qwen4MoeVisionModel):
//   image -> RGB (WIC) -> smart_resize to multiples of 32 px (min/max pixels) -> bicubic (PIL)
//   -> (x / 255 - 0.5) / 0.5 -> 16 x 16 patches in 2 x 2 merge order
//   x = patch_embed + bilinear(pos_embed 48 x 48); 27 x pre-LN blocks (2-D RoPE attention, GELU-tanh MLP)
//   y = merger(LN(x) of each 2 x 2 block) -> [gh/2 * gw/2][2048] embeddings for <|image_pad|> tokens
// Weights: <myllm>/vision.bin + vision.json (tools/export_vision.py), repacked to bf16 pairs at load.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xe {

struct VisionImage {
  int gh = 0, gw = 0;        // patch grid (16 px patches); tokens per frame pair = gh/2 * gw/2
  int src_w = 0, src_h = 0;  // original size
  int frames = 1;            // 1: an image; else an even number of video frames (pairs = temporal patches)
  std::vector<float> px;     // [frames][gh*16][gw*16][3], normalized to [-1, 1]
  // video: fps, frame count, the sampled frame indices and the timestamp of each pair (seconds)
  double fps = 0;
  int total_frames = 0;
  std::vector<int> indices;
  std::vector<double> timestamps;
};

// Decode an image file (WIC: jpg, png, bmp, gif, tiff, webp/heic if the codec is installed),
// resize like Qwen2VLImageProcessor (smart_resize, bicubic) and normalize.
VisionImage load_image(const std::string& path, int max_pixels = 1024 * 1024, int min_pixels = 65536);

// Decode a video (Media Foundation: mp4, mov, wmv, avi... whatever codecs Windows has) and sample it
// like Qwen3VLVideoProcessor (do_sample_frames): sample_fps frames per second, at least min_frames and
// at most max_frames, uniformly spaced (np.linspace(0, total - 1, n).round()); smart_resize with the
// pixel budget over all frames (video_preprocessor_config size: shortest 4096, longest 25165824);
// an odd frame count repeats the last frame.
VisionImage load_video(const std::string& path, long long max_pixels = 25165824, long long min_pixels = 4096,
                       double sample_fps = 2.0, int min_frames = 4, int max_frames = 768);

class VisionEncoder {
 public:
  explicit VisionEncoder(const std::string& myllm_dir, int threads = 0);
  ~VisionEncoder();
  // embeddings [pairs][gh/2 * gw/2][out_dim()] (an image: one pair); progress(done, pairs) after each pass
  std::vector<float> encode(const VisionImage& im, const std::function<void(int, int)>& progress = {});
  // several images / videos at once (e.g. of different requests): their frame pairs are packed into
  // passes of up to max_patches patches; every pair attends only to itself, and the per-token layers
  // do not mix rows, so each result equals encode() of that input alone (bit for bit).
  std::vector<std::vector<float>> encode_batch(const std::vector<const VisionImage*>& ims,
                                               const std::function<void(int, int)>& progress = {});
  int max_patches = 4096;  // per pass (memory: ~50 KB per patch of scratch; a larger pair is its own pass)
  int out_dim() const;
  int image_token() const { return image_id_; }
  int video_token() const { return video_id_; }
  int vision_start() const { return vstart_id_; }
  int vision_end() const { return vend_id_; }
  double last_ms = 0;

 private:
  struct Impl;
  // temporal patches (two frames each), packed: attention within each (cu_seqlens in transformers)
  struct Seg {
    const float *f0, *f1;
    int gh, gw;
    float* out;  // [gh/2 * gw/2][out_dim()]
  };
  void pass(const std::vector<Seg>& segs);
  std::unique_ptr<Impl> p_;
  double prof_[12] = {};  // XE_VISION_PROF: ms per part
  int image_id_ = -1, video_id_ = -1, vstart_id_ = -1, vend_id_ = -1;
};

// Y[M][n] = X[M][k] (bf16) W[n][k]^T (+ bias); helpers exposed for tests.
struct Bf16Packed {
  int n = 0, k = 0, nb = 0;     // nb = ceil(n / 32) column blocks
  std::vector<uint32_t> w;      // [nb][k/2][32] bf16 pairs (low half: even k)
  std::vector<float> bias;      // [n] or empty
};
// src element (row j of W, col i) at src[j * sn + i * sk]; k must be even
void bf16_pack(const uint16_t* src, int n, int k, long long sn, long long sk, Bf16Packed& out);
// parallel over rows and column blocks (OpenMP) when par, else single thread
void bf16_gemm(const uint16_t* X, int ldx, int M, const Bf16Packed& B, float* Y, int ldy, bool par);

}  // namespace xe
