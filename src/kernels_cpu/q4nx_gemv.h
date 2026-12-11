// q4nx_gemv.h - CPU GEMV on q4nx weights (same bytes as the NPU kernels read).
//
// q4nx block = 32 out-features x 256 in-features, 5120 bytes:
//   bf16 scales [8 groups][32 n], bf16 mins [8][32], then 4-bit codes
//   [n/16][k (256)][n%16], two per byte, lower index in the low nibble.
//   w[n][k] = min[k/32][n] + scale[k/32][n] * code[k][n]
// A matrix W[N][K] is a grid of blocks in canonical order: block (nb, kb) at
// index nb * (K/256) + kb (see tools/q4nx.py).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace xe {

constexpr int kQ4M = 32, kQ4K = 256, kQ4Group = 32;
constexpr size_t kQ4BlockBytes = 5120;

// group 64 (experts at 4.5 bits): 4608-byte blocks, scales / mins [4][32], codes at byte 512.
// The activation stays quantized per 32 (Q8Vec); a 32-subgroup g uses scale g / (group / 32).
inline size_t q4nx_block_bytes(int group) { return group == 64 ? 4608 : kQ4BlockBytes; }

// The group of a weight matrix, by address: ranges registered when weights are loaded or copied
// (Myllm::q4nx for tensors with "group" in the header, NpuGemm::place). Unregistered: 32.
// Register before the kernels run (no locking). A kernel's group argument 0 means: look it up.
void q4nx_register(const void* base, size_t bytes, int group);
int q4nx_group(const void* w);

// Dense imatrix (XE_IMATRIX_DENSE=file with triskelor --ppl, CPU): q4nx_gemm adds sum x^2 per
// input column and the row count, per weight address; the caller maps addresses to tensor names.
struct DenseImatrix {
  const uint8_t* w;
  int k;
  long long rows;
  const double* sumsq;
};
bool q4nx_imatrix_on();
std::vector<DenseImatrix> q4nx_imatrix_entries();
inline size_t q4nx_bytes(int n, int k, int group = 32) {
  return size_t(n) * k / (kQ4M * kQ4K) * q4nx_block_bytes(group);
}

// The activation quantized for the VNNI path: int8 per group of 32 (scale amax/127)
// plus the sum of each quantized group, d * sum(q) (used by the min term).
struct Q8Vec {
  int k = 0;
  int8_t* q = nullptr;   // [k]
  float* d = nullptr;    // [k/32] dequant scale
  float* sum = nullptr;  // [k/32] d * sum(q): the quantized x, consistent with the scale term
};

// Q8Vec with its own storage.
class Q8Buf {
 public:
  explicit Q8Buf(int k);
  ~Q8Buf();
  Q8Buf(const Q8Buf&) = delete;
  Q8Buf& operator=(const Q8Buf&) = delete;
  Q8Vec& vec() { return v_; }

 private:
  Q8Vec v_;
};

void quantize_q8(const float* x, Q8Vec& out);

// y[N] = W[N][K] x. Fast path: AVX-512 VNNI + VBMI with x quantized to int8 (~0.3% error).
// threads <= 0: all OpenMP threads.
void q4nx_gemv(const uint8_t* w, int n, int k, const Q8Vec& x, float* y, int threads = 0, int group = 0);

// Output blocks [nb0, nb1) only (32 outputs each), single thread: building block for callers
// that run several matrices in one parallel region (MoE). y points at output 0 of the matrix.
void q4nx_gemv_blocks(const uint8_t* w, int k, const Q8Vec& x, float* y, int nb0, int nb1, int group = 0);

// Exact float reference (dequantize every weight; slow): for tests.
void q4nx_gemv_ref(const uint8_t* w, int n, int k, const float* x, float* y, int group = 0);

// Several activation rows quantized like Q8Vec (row r: q + r*k, d/sum + r*k/32).
class Q8Mat {
 public:
  Q8Mat(int max_rows, int k);
  ~Q8Mat();
  Q8Mat(const Q8Mat&) = delete;
  Q8Mat& operator=(const Q8Mat&) = delete;
  int k() const { return k_; }
  int max_rows() const { return max_rows_; }
  Q8Vec row(int r) const { return {k_, q_ + size_t(r) * k_, d_ + size_t(r) * (k_ / kQ4Group), s_ + size_t(r) * (k_ / kQ4Group)}; }
  // quantize rows X[r * ldx .. + k] for r < rows (parallel)
  void quantize(const float* X, int rows, int ldx, int threads = 0);
  // copy row `src_row` of another Q8Mat (same k) into row `dst_row`
  void copy_row(int dst_row, const Q8Mat& src, int src_row);

 private:
  int max_rows_, k_;
  int8_t* q_;
  float *d_, *s_;
};

// Y[r][n] = W[N][K] X[r] for rows r0 .. r0+rows-1 of X; Y row r at Y + (r - r0) * ldy.
// The weights are unpacked once per (block, 4 k) and applied to a tile of up to 32 rows,
// so a chunk of tokens reads each weight once (prefill). threads <= 0: all.
void q4nx_gemm(const uint8_t* w, int n, int k, const Q8Mat& X, int r0, int rows, float* Y, int ldy, int threads = 0,
               int group = 0);
// Output blocks [nb0, nb1) only, single thread.
void q4nx_gemm_blocks(const uint8_t* w, int k, const Q8Mat& X, int r0, int rows, float* Y, int ldy, int nb0, int nb1,
                      int group = 0);
// Exact float reference, row by row.
void q4nx_gemm_ref(const uint8_t* w, int n, int k, const float* X, int ldx, int rows, float* Y, int ldy, int group = 0);

// y[N] = W[N][K] x with W in bf16 (row-major), float accumulation. For the small gates.
void bf16_gemv(const uint16_t* w, int n, int k, const float* x, float* y);
// T vectors: Y[t][r] (row stride ldy) = bf16_gemv of X[t] (stride ldx), bit-identical to it, with each
// weight row converted once for 4 tokens and 8 independent sums (one thread)
void bf16_gemm(const uint16_t* w, int n, int k, const float* X, int ldx, int T, float* Y, int ldy);

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace xe
