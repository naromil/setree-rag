#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tree_rag::embed {

// A hand-rolled minimal WordPiece tokenizer matching the all-MiniLM-L6-v2
// tokenizer config (BertTokenizer, uncased). See the header comment in
// wordpiece_tokenizer.cpp for the exact config facts this implements.
//
// Pure function of the vocab file + input text: given the same vocab and string
// it always returns the same ids (Atomic Predictability). Runs in O(text + vocab)
// for construction and O(text) per encode. Immutable after construction: encode()
// is const and thread-safe — concurrent reads only touch the read-only vocab_.
class WordPieceTokenizer {
   public:
    // Special token IDs (constant for any BERT-uncased vocab, verified at load).
    static constexpr std::int32_t kPadId = 0;
    static constexpr std::int32_t kUnkId = 100;
    static constexpr std::int32_t kClsId = 101;
    static constexpr std::int32_t kSepId = 102;
    static constexpr std::int32_t kMaskId = 103;

    // Maximum length of each pre-tokenized word before it collapses to [UNK]
    // (matches the WordPiece `max_input_chars_per_word` = 100 in the config).
    static constexpr std::size_t kMaxInputCharsPerWord = 100;

    // Throws std::runtime_error if the vocab file is missing or unreadable.
    explicit WordPieceTokenizer(const std::filesystem::path& vocab_path);

    // A tokenized sequence including [CLS] / [SEP] specials, truncated to fit
    // max_length (default 256, matching sentence-transformers' default
    // seq length for this model — see documentation in the .cpp). Trailing
    // overflow is discarded (BertTokenizer's right/longest_first truncation
    // degrades to right truncation for a single sentence).
    std::vector<std::int32_t> encode(std::string_view text,
                                     std::size_t max_length = 256) const;

    // True if the token id is a WordPiece continuation (starts with "##").
    static bool is_continuation(std::string_view token) {
        return token.size() >= 2 && token[0] == '#' && token[1] == '#';
    }

   private:
    // BasicTokenizer pass: clean text, add spaces around CJK, lowercase, split
    // on whitespace and punctuation. Returns whitespace-delimited word tokens.
    std::vector<std::string> basic_tokenize(std::string_view text) const;

    // WordPiece pass over a single word token; emits ids (continuing pieces are
    // keyed as "##piece"). Falls back to [UNK] when no full split is found.
    void wordpiece_encode(const std::string& word, std::vector<std::int32_t>& out) const;

    std::unordered_map<std::string, std::int32_t> vocab_;
};

}  // namespace tree_rag::embed
