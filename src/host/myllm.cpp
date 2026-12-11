// myllm.cpp - see myllm.h.
#include <algorithm>
#include "myllm.h"

#include <windows.h>

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "../kernels_cpu/q4nx_gemv.h"

namespace xe {

void prefetch_pages(std::vector<const void*> addrs) {
  for (auto& a : addrs) a = reinterpret_cast<const void*>(uintptr_t(a) & ~uintptr_t(4095));
  std::sort(addrs.begin(), addrs.end());
  addrs.erase(std::unique(addrs.begin(), addrs.end()), addrs.end());
  std::vector<WIN32_MEMORY_RANGE_ENTRY> r;
  r.reserve(addrs.size());
  for (const void* a : addrs) r.push_back({const_cast<void*>(a), 4096});
  if (!r.empty()) PrefetchVirtualMemory(GetCurrentProcess(), r.size(), r.data(), 0);
}

MappedFile::MappedFile(const std::string& path) {
  file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
  LARGE_INTEGER sz;
  GetFileSizeEx(file_, &sz);
  size_ = size_t(sz.QuadPart);
  if (size_ == 0) return;
  map_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map_) throw std::runtime_error("cannot map " + path);
  data_ = static_cast<const uint8_t*>(MapViewOfFile(map_, FILE_MAP_READ, 0, 0, 0));
  if (!data_) throw std::runtime_error("cannot map view of " + path);
}

MappedFile::~MappedFile() {
  if (data_) UnmapViewOfFile(data_);
  if (map_) CloseHandle(map_);
  if (file_ && file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
}

int64_t TensorView::numel() const {
  int64_t n = 1;
  for (auto s : shape) n *= s;
  return n;
}

Myllm::Myllm(const std::string& dir) : dir_(dir) {
  std::ifstream f(dir + "/header.json", std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + dir + "/header.json");
  std::stringstream ss;
  ss << f.rdbuf();
  h_ = json::parse(ss.str());
  if (h_["format"].as_str() != "myllm-v2") throw std::runtime_error("unsupported format " + h_["format"].as_str());
  for (const auto& [sec, info] : h_["files"].o) {
    const std::string& fn = info["file"].as_str();
    files_[fn] = std::make_unique<MappedFile>(dir + "/" + fn);
    if (files_[fn]->size() != size_t(info["bytes"].as_int())) throw std::runtime_error(fn + ": size differs from header");
  }
}

std::string Myllm::full(const std::string& name) const {
  if (name == "lm_head.weight" || name.rfind("mtp.", 0) == 0) return name;
  return "model.language_model." + name;
}

bool Myllm::has(const std::string& name) const { return h_["tensors"].has(full(name)); }

TensorView Myllm::tensor(const std::string& name) const {
  const auto& e = h_["tensors"][full(name)];
  TensorView t;
  t.format = e["format"].as_str();
  for (const auto& s : e["shape"].a) t.shape.push_back(s.as_int());
  const auto& mf = files_.at(e["file"].as_str());
  t.data = mf->data() + e["offset"].as_int();
  t.nbytes = size_t(e["nbytes"].as_int());
  return t;
}

const uint8_t* Myllm::q4nx(const std::string& name, int64_t n, int64_t k) const {
  TensorView t = tensor(name);
  if (t.format != "q4nx" || t.shape.size() != 2 || t.shape[0] != n || t.shape[1] != k)
    throw std::runtime_error(name + ": expected q4nx [" + std::to_string(n) + ", " + std::to_string(k) + "], got " + t.format);
  const int g = h_["tensors"][full(name)].get_int("group", 32);
  if (t.nbytes != q4nx_bytes(int(n), int(k), g)) throw std::runtime_error(name + ": q4nx size does not match its group");
  if (g != 32) q4nx_register(t.data, t.nbytes, g);
  return t.data;
}

const uint16_t* Myllm::bf16(const std::string& name, int64_t numel) const {
  TensorView t = tensor(name);
  if (t.format != "bf16" || t.numel() != numel) throw std::runtime_error(name + ": expected bf16 x " + std::to_string(numel));
  return reinterpret_cast<const uint16_t*>(t.data);
}

std::vector<float> Myllm::f32(const std::string& name, int64_t numel) const {
  TensorView t = tensor(name);
  if (t.numel() != numel) throw std::runtime_error(name + ": expected " + std::to_string(numel) + " elements");
  std::vector<float> v(static_cast<size_t>(numel));
  if (t.format == "bf16") {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
    for (int64_t i = 0; i < numel; ++i) v[i] = bf16_to_f32(p[i]);
  } else if (t.format == "f32") {
    std::memcpy(v.data(), t.data, size_t(numel) * 4);
  } else {
    throw std::runtime_error(name + ": cannot convert " + t.format + " to f32");
  }
  return v;
}

const uint8_t* Myllm::file(const std::string& section) const {
  return files_.at(h_["files"][section]["file"].as_str())->data();
}

}  // namespace xe
