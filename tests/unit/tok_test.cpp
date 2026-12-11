// tok_test.cpp - encode texts with the C++ tokenizer, for tests/python/tok_compare.py.
//   tok_test <tokenizer.json> <texts file: UTF-8 texts separated by '\0'> <out: one line of ids per text>
//   tok_test <tokenizer.json> --bench <file>   (encode speed)
#include "host/tokenizer.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "usage: tok_test tokenizer.json texts out\n"), 2;
  auto t0 = std::chrono::steady_clock::now();
  xe::Tokenizer tok(argv[1]);
  std::printf("loaded in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::ifstream f(argv[2] == std::string("--bench") ? argv[3] : argv[2], std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string all = ss.str();
  if (argv[2] == std::string("--bench")) {
    t0 = std::chrono::steady_clock::now();
    const auto ids = tok.encode(all);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%zu bytes -> %zu tokens in %.3f s (%.1f MB/s)\n", all.size(), ids.size(), s, all.size() / s / 1e6);
    const bool same = tok.decode(ids) == all;
    std::printf("round trip: %s\n", same ? "identical" : "DIFFERENT");
    return same ? 0 : 1;
  }
  FILE* o = std::fopen(argv[3], "w");
  size_t a = 0, n = 0;
  while (a <= all.size()) {
    size_t b = all.find('\0', a);
    if (b == std::string::npos) b = all.size();
    const auto ids = tok.encode(all.substr(a, b - a));
    for (size_t i = 0; i < ids.size(); ++i) std::fprintf(o, i ? ",%d" : "%d", ids[i]);
    std::fprintf(o, "\n");
    ++n;
    a = b + 1;
  }
  std::fclose(o);
  std::printf("%zu texts\n", n);
  return 0;
}
