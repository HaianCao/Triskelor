// myllm.h - read an exported .myllm directory (tools/export_weights.py): header.json + memory-mapped
// core.bin / experts.bin / embed.bin / ngram.bin. The mapped experts are replaced by the
// experts and n-gram mappings with direct NVMe reads into the caches.
#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "json.h"

namespace xe {

// Ask the OS to read these pages of mapped files now, as concurrent I/O (PrefetchVirtualMemory).
// addrs: any address inside each page; duplicates are fine.
void prefetch_pages(std::vector<const void*> addrs);

class MappedFile {
 public:
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  void* file_ = nullptr;
  void* map_ = nullptr;
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
};

struct TensorView {
  std::string format;  // q4nx | bf16 | f32 | ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t nbytes = 0;
  int64_t numel() const;
};

class Myllm {
 public:
  explicit Myllm(const std::string& dir);
  const json::Value& header() const { return h_; }
  const json::Value& config() const { return h_["config"]; }

  // name relative to the text model ("layers.0.mlp.gate.weight"), "lm_head.weight" or "mtp.*"
  bool has(const std::string& name) const;
  TensorView tensor(const std::string& name) const;
  // q4nx bytes, checking the shape
  const uint8_t* q4nx(const std::string& name, int64_t n, int64_t k) const;
  const uint16_t* bf16(const std::string& name, int64_t numel) const;
  // any float format converted to float32 (small tensors: norms, conv weights, A_log ...)
  std::vector<float> f32(const std::string& name, int64_t numel) const;

  const uint8_t* file(const std::string& section) const;  // "core", "experts", "embed", "ngram", "mtp_experts"

 private:
  std::string full(const std::string& name) const;
  std::string dir_;
  json::Value h_;
  std::map<std::string, std::unique_ptr<MappedFile>> files_;  // by file name
};

}  // namespace xe
