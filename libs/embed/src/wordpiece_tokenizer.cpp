// Hand-rolled minimal WordPiece tokenizer matching all-MiniLM-L6-v2.
//
// EXACT CONFIG MATCHED (from the model repo's tokenizer.json + tokenizer_config.json):
//   - normalizer: BertNormalizer(clean_text=True, handle_chinese_chars=True,
//                 strip_accents=<True for uncased>, lowercase=True)
//   - pre_tokenizer: BertPreTokenizer() (split on whitespace AND punctuation)
//   - model: WordPiece(unk_token="[UNK]", continuing_subword_prefix="##",
//                      max_input_chars_per_word=100)
//   - post_processor: TemplateProcessing(single=[CLS] A [SEP])  => ids 101 .. 102
//   - special tokens: [CLS]=101, [SEP]=102, [PAD]=0, [UNK]=100, [MASK]=103
//
// Truncation length: sentence-transformers' default max_seq_length for this model
// is 256 word pieces (README: "By default, input text longer than 256 word
// pieces is truncated"); the reserved [CLS]/[SEP] slots make the effective text
// window 254. (The serialized tokenizer.json states 128 and the transformer's
// model_max_length is 512, but 256 is the sentence-transformers runtime default
// this project consumes. Encode() takes max_length so the caller can override.)

#include "setr/embed/wordpiece_tokenizer.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace setr::embed {

namespace {

// Unicodedata-style character classification used by BERT's tokenizer.

// True for whitespace characters BERT treats as token separators
// (matches transformers' _is_whitespace).
bool is_whitespace(char32_t cp) {
    if (cp == 0x20 || cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D) {
        return true;
    }
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680) return true;
    if (cp >= 0x2000 && cp <= 0x200A) return true;
    return cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

// True for control characters BERT removes (matches _is_control; \t\n\r are kept).
bool is_control(char32_t cp) {
    if (cp == 0x09 || cp == 0x0A || cp == 0x0D) return false;
    return (cp <= 0x1F) || (cp >= 0x7F && cp <= 0x9F);
}

// ASCII punctuation ranges (matches _is_punctuation's explicit ranges).
bool is_basic_punctuation(char32_t cp) {
    return (cp >= 0x21 && cp <= 0x2F) || (cp >= 0x3A && cp <= 0x40) || (cp >= 0x5B && cp <= 0x60) ||
           (cp >= 0x7B && cp <= 0x7E);
}

// Representative Unicode punctuation that users type (general punctuation block
// plus common quotes/dashes). Non-exhaustive but covers typical English text.
bool is_extra_punctuation(char32_t cp) {
    if (cp >= 0x2000 && cp <= 0x206F) return true;  // General punctuation block
    return cp == 0x00A1 || cp == 0x00BF || cp == 0x00AB || cp == 0x00BB;
}

bool is_punctuation(char32_t cp) {
    return is_basic_punctuation(cp) || is_extra_punctuation(cp);
}

// True for CJK characters BERT wraps with spaces (matches _is_chinese_char).
bool is_chinese_char(char32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) || (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) || (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x2F800 && cp <= 0x2FA1F);
}

// Decode a UTF-8 sequence starting at `it`; advances `it` and returns the code
// point, or 0xFFFD (replacement char) on malformed input. Never reads past `end`.
char32_t decode_utf8(const char *&it, const char *end) {
    const auto *b = reinterpret_cast<const unsigned char *>(it);
    const std::size_t remaining = static_cast<std::size_t>(end - it);
    if (remaining == 0) return 0xFFFD;
    const unsigned char c0 = b[0];
    char32_t cp;
    std::size_t cont;
    if (c0 < 0x80) {
        cp = c0;
        cont = 0;
    } else if ((c0 & 0xE0) == 0xC0) {
        cp = c0 & 0x1F;
        cont = 1;
    } else if ((c0 & 0xF0) == 0xE0) {
        cp = c0 & 0x0F;
        cont = 2;
    } else if ((c0 & 0xF8) == 0xF0) {
        cp = c0 & 0x07;
        cont = 3;
    } else {
        it += 1;
        return 0xFFFD;
    }
    if (cont + 1 > remaining) {
        it = end;
        return 0xFFFD;
    }
    for (std::size_t i = 1; i <= cont; ++i) {
        if ((b[i] & 0xC0) != 0x80) {
            it += 1;
            return 0xFFFD;
        }
        cp = (cp << 6) | (b[i] & 0x3F);
    }
    it += static_cast<std::ptrdiff_t>(1 + cont);
    return cp;
}

// Encode a code point as UTF-8 appended to `out`.
void encode_utf8(char32_t cp, std::string &out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// Lowercase mapping (uncased model). Covers ASCII/Latin-1 uppercase (shifted by
// +0x20) and the Greek block (also shifted by +0x20, e.g. Π->π) — the scripts
// that carry uppercase letters in this English-centric vocab. Full Unicode
// case-folding for every script is out of scope for v0; other code points pass
// through unchanged.
char32_t lowercase_cp(char32_t cp) {
    if (cp >= 0x41 && cp <= 0x5A) return cp + 0x20;      // A-Z -> a-z
    if (cp >= 0xC0 && cp <= 0xD6) return cp + 0x20;      // À-Ö -> à-ö
    if (cp >= 0xD8 && cp <= 0xDE) return cp + 0x20;      // Ø-Þ -> ø-þ
    if (cp >= 0x0391 && cp <= 0x03A9) return cp + 0x20;  // Greek -> lowercase Greek
    return cp;
}

// Strip accents from a precomposed Latin letter by mapping it to its (already
// lowercased) base letter. Identity for code points without a diacritic.
char32_t strip_accent(char32_t cp) {
    switch (cp) {
        case 0x00E0:
        case 0x00E1:
        case 0x00E2:
        case 0x00E3:
        case 0x00E4:
        case 0x00E5:
        case 0x00C0:
        case 0x00C1:
        case 0x00C2:
        case 0x00C3:
        case 0x00C4:
        case 0x00C5: return 0x61;  // -> a
        case 0x00E7:
        case 0x00C7: return 0x63;  // -> c
        case 0x00E8:
        case 0x00E9:
        case 0x00EA:
        case 0x00EB:
        case 0x00C8:
        case 0x00C9:
        case 0x00CA:
        case 0x00CB: return 0x65;  // -> e
        case 0x00EC:
        case 0x00ED:
        case 0x00EE:
        case 0x00EF:
        case 0x00CC:
        case 0x00CD:
        case 0x00CE:
        case 0x00CF: return 0x69;  // -> i
        case 0x00F1:
        case 0x00D1: return 0x6E;  // -> n
        case 0x00F2:
        case 0x00F3:
        case 0x00F4:
        case 0x00F5:
        case 0x00F6:
        case 0x00F8:
        case 0x00D2:
        case 0x00D3:
        case 0x00D4:
        case 0x00D5:
        case 0x00D6:
        case 0x00D8: return 0x6F;  // -> o
        case 0x00F9:
        case 0x00FA:
        case 0x00FB:
        case 0x00FC:
        case 0x00D9:
        case 0x00DA:
        case 0x00DB:
        case 0x00DC: return 0x75;  // -> u
        case 0x00FD:
        case 0x00FF:
        case 0x00DD: return 0x79;  // -> y
        default: return cp;
    }
}

}  // namespace

WordPieceTokenizer::WordPieceTokenizer(const std::filesystem::path &vocab_path) {
    std::ifstream in(vocab_path);
    if (!in) {
        throw std::runtime_error("WordPieceTokenizer: cannot open vocab file: " +
                                 vocab_path.string());
    }
    std::string line;
    std::int32_t id = 0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        vocab_.emplace(std::move(line), id++);
    }
    if (vocab_.empty()) {
        throw std::runtime_error("WordPieceTokenizer: vocab file was empty: " +
                                 vocab_path.string());
    }
}

std::vector<std::int32_t> WordPieceTokenizer::encode(std::string_view text,
                                                     std::size_t max_length) const {
    std::vector<std::int32_t> ids;
    ids.reserve(max_length);
    ids.push_back(kClsId);

    const std::size_t budget = (max_length > 2) ? max_length - 2 : 0;

    for (const std::string &word : basic_tokenize(text)) {
        if (ids.size() >= max_length) break;
        const std::size_t before = ids.size();
        wordpiece_encode(word, ids);
        // Right-truncate overflow beyond the [CLS]..[SEP] budget.
        if (ids.size() > 1 + budget) {
            ids.resize(1 + budget);
            break;
        }
        if (ids.size() == before) break;  // no progress (shouldn't happen)
    }

    ids.push_back(kSepId);
    return ids;
}

void WordPieceTokenizer::wordpiece_encode(const std::string &word,
                                          std::vector<std::int32_t> &out) const {
    if (word.size() > kMaxInputCharsPerWord) {
        out.push_back(kUnkId);
        return;
    }

    // Move `end` (a character boundary) back to the boundary preceding the last
    // complete UTF-8 code point in [start, end). `start..end` always spans whole
    // code points, so every prefix substring we try is a valid sequence.
    auto prev_char_boundary = [](const std::string &s, std::size_t start,
                                 std::size_t end) -> std::size_t {
        if (end <= start) return start;
        std::size_t e = end - 1;
        while (e > start && (static_cast<unsigned char>(s[e - 1]) & 0xC0) == 0x80) {
            --e;
        }
        return e;
    };

    const std::size_t n = word.size();
    std::size_t start = 0;
    bool complete = false;

    while (start < n) {
        // Longest-match-first: try the whole remaining suffix, then shorten by
        // one complete character at a time.
        std::size_t end = n;
        std::int32_t found = -1;
        std::size_t found_end = 0;
        while (start < end) {
            std::string piece = word.substr(start, end - start);
            if (start > 0) piece = "##" + piece;
            const auto it = vocab_.find(piece);
            if (it != vocab_.end()) {
                found = it->second;
                found_end = end;
                break;
            }
            end = prev_char_boundary(word, start, end);
        }

        if (found < 0) {
            // No full split found: the whole word maps to [UNK].
            out.push_back(kUnkId);
            complete = true;
            break;
        }
        out.push_back(static_cast<std::int32_t>(found));
        start = found_end;
        if (start == n) {
            complete = true;
        }
    }

    if (!complete) {
        out.push_back(kUnkId);
    }
}

std::vector<std::string> WordPieceTokenizer::basic_tokenize(std::string_view text) const {
    // Pass 1: clean text (drop control chars, normalize whitespace to space) and
    // wrap CJK chars with spaces.
    std::string cleaned;
    cleaned.reserve(text.size());
    {
        const char *it = text.data();
        const char *end = it + text.size();
        while (it < end) {
            const char32_t cp = decode_utf8(it, end);
            if (is_control(cp)) continue;
            if (is_whitespace(cp)) {
                cleaned.push_back(' ');
            } else if (is_chinese_char(cp)) {
                cleaned.push_back(' ');
                encode_utf8(cp, cleaned);
                cleaned.push_back(' ');
            } else {
                encode_utf8(cp, cleaned);
            }
        }
    }

    // Pass 2: lowercase + strip accents, splitting on whitespace and punctuation.
    std::vector<std::string> words;
    std::string current;

    const char *it = cleaned.data();
    const char *end = it + cleaned.size();
    while (it < end) {
        const char32_t cp = decode_utf8(it, end);
        if (is_whitespace(cp)) {
            if (!current.empty()) {
                words.push_back(std::move(current));
                current.clear();
            }
            continue;
        }
        if (is_punctuation(cp)) {
            if (!current.empty()) {
                words.push_back(std::move(current));
                current.clear();
            }
            encode_utf8(cp, current);
            words.push_back(std::move(current));
            current.clear();
            continue;
        }
        encode_utf8(strip_accent(lowercase_cp(cp)), current);
    }
    if (!current.empty()) {
        words.push_back(std::move(current));
    }

    return words;
}

}  // namespace setr::embed
