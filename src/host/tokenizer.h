// tokenizer.h - the Qwen4 tokenizer (tokenizer.json: byte-level BPE, ignore_merges) in C++.
//
// encode(): the Split pre-tokenizer (the regex below, hand-coded with Unicode L / M / N /
// White_Space tables), GPT-2 byte -> char mapping, then per piece: the whole piece if it is in
// the vocabulary (ignore_merges), else BPE merges by rank. Text never becomes a special token:
// special tokens are added by id (special()), like the chat encoder with allow_special=false.
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   |\s*[\r\n]+|\s+(?!\S)|\s+
// decode_bytes(): the token's bytes (special tokens: their text).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace xe {

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& tokenizer_json);
  ~Tokenizer();

  std::vector<int> encode(const std::string& utf8) const;
  std::string decode_bytes(int id) const;
  std::string decode(const std::vector<int>& ids) const;
  int special(const std::string& text) const;  // id of an added token, -1 if none
  bool is_special(int id) const;
  int vocab_size() const { return int(id_to_tok_.size()); }

  // the pre-tokenizer's pieces (byte ranges of utf8), for tests
  std::vector<std::pair<size_t, size_t>> split(const std::string& utf8) const;

 private:
  void bpe(const std::string& piece, std::vector<int>& out) const;  // piece: mapped chars (UTF-8)

  std::unordered_map<std::string, int> tok_to_id_;
  std::vector<std::string> id_to_tok_;  // mapped chars; added tokens: their text
  std::vector<char> special_;
  std::unordered_map<std::string, int> added_;
  std::unordered_map<std::string, int> merge_rank_;  // "a b" -> rank
  std::string byte_char_[256];                        // byte -> mapped char (UTF-8)
  std::unordered_map<uint32_t, uint8_t> char_byte_;   // mapped code point -> byte
  mutable std::unordered_map<std::string, std::vector<int>> cache_;
};

}  // namespace xe
