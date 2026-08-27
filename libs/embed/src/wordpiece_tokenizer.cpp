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

// Format characters (Unicode category Cf) that lie inside the General
// Punctuation block but must NOT be treated as punctuation. HF's
// _is_punctuation checks `category.startswith("P")`, so Cf is excluded.
bool is_format_char(char32_t cp) {
    if (cp >= 0x200B && cp <= 0x200F) return true;  // ZWSP, ZWNJ, ZWJ, LRM, RLM
    if (cp >= 0x202A && cp <= 0x202E) return true;  // bidi embeddings/overrides
    if (cp >= 0x2060 && cp <= 0x206F) return true;  // WJ, function apply, invisibles
    return cp == 0x00AD || cp == 0xFEFF || cp == 0x061C || cp == 0x180E;
}

// Unicode punctuation beyond ASCII. Covers general punctuation (excluding Cf),
// CJK symbols/punctuation, and full-width variants. HF's _is_punctuation
// treats any code point with General_Category starting with 'P' as punctuation;
// this table is an approximation focusing on the blocks that affect this
// English-centric vocab on non-Latin input.
bool is_extra_punctuation(char32_t cp) {
    if (is_format_char(cp)) return false;
    if (cp >= 0x2000 && cp <= 0x206F) return true;  // General punctuation block
    if (cp >= 0x3000 && cp <= 0x303F) return true;  // CJK symbols and punctuation
    if (cp >= 0xFE30 && cp <= 0xFE4F) return true;  // CJK compatibility forms
    if (cp >= 0xFF00 && cp <= 0xFFEF) {
        // Full-width punctuation subset: FF01-FF0F, FF1A-FF20, FF3B-FF40, FF5B-FF65.
        if ((cp >= 0xFF01 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20) ||
            (cp >= 0xFF3B && cp <= 0xFF40) || (cp >= 0xFF5B && cp <= 0xFF65)) {
            return true;
        }
        return false;
    }
    if (cp == 0x00A1 || cp == 0x00BF || cp == 0x00AB || cp == 0x00BB) return true;
    if (cp == 0x037E || cp == 0x0387) return true;  // Greek question/semicolon
    return false;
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
    char32_t cp = 0;
    std::size_t cont = 0;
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
// Note: ø/Ø (U+00F8/U+00D8) never decompose under NFD, so they are preserved
// as-is (the reference tokenizer keeps them); they are not accent-stripped.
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
        case 0x00D2:
        case 0x00D3:
        case 0x00D4:
        case 0x00D5:
        case 0x00D6: return 0x6F;  // -> o (excludes ø/Ø)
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

std::size_t utf8_char_count(const std::string &s) {
    std::size_t count = 0;
    for (char ch : s) {
        if ((static_cast<unsigned char>(ch) & 0xC0) != 0x80) ++count;
    }
    return count;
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
    auto check = [&](const char *tok, std::int32_t expected) {
        auto it = vocab_.find(tok);
        if (it == vocab_.end() || it->second != expected) {
            throw std::runtime_error(std::string("WordPieceTokenizer: special token ") + tok +
                                     " has unexpected id");
        }
    };
    check("[PAD]", kPadId);
    check("[UNK]", kUnkId);
    check("[CLS]", kClsId);
    check("[SEP]", kSepId);
    check("[MASK]", kMaskId);
}

std::vector<std::int32_t> WordPieceTokenizer::encode(std::string_view text,
                                                     std::size_t max_length) const {
    if (max_length == 0) return {};
    std::vector<std::int32_t> ids;
    ids.reserve(max_length);
    ids.push_back(kClsId);
    if (max_length == 1) return ids;

    const std::size_t budget = (max_length > 2) ? max_length - 2 : 0;

    for (const std::string &word : basic_tokenize(text)) {
        if (ids.size() >= 1 + budget) break;
        wordpiece_encode(word, ids);
        if (ids.size() > 1 + budget) {
            ids.resize(1 + budget);
            break;
        }
    }

    if (ids.size() < max_length) ids.push_back(kSepId);
    return ids;
}

void WordPieceTokenizer::wordpiece_encode(const std::string &word,
                                          std::vector<std::int32_t> &out) const {
    if (utf8_char_count(word) > kMaxInputCharsPerWord) {
        out.push_back(kUnkId);
        return;
    }

    // Move `end` back to the start of the last code point in [start, end).
    // `start..end` always spans whole code points, so every prefix substring
    // we try is valid UTF-8.
    auto prev_char_boundary = [](const std::string &s, std::size_t start,
                                 std::size_t end) -> std::size_t {
        if (end <= start) return start;
        std::size_t e = end - 1;
        while (e > start && (static_cast<unsigned char>(s[e]) & 0xC0) == 0x80) {
            --e;
        }
        return e;
    };

    const std::size_t n = word.size();
    std::size_t start = 0;
    std::vector<std::int32_t> tmp;
    tmp.reserve(8);
    std::string scratch;
    scratch.reserve(n + 2);

    while (start < n) {
        std::size_t end = n;
        std::int32_t found = -1;
        std::size_t found_end = 0;
        while (start < end) {
            scratch.clear();
            if (start > 0) scratch.append("##");
            scratch.append(word.data() + start, end - start);
            const auto it = vocab_.find(scratch);
            if (it != vocab_.end()) {
                found = it->second;
                found_end = end;
                break;
            }
            end = prev_char_boundary(word, start, end);
        }

        if (found < 0) {
            // No valid split covers the whole word: discard any partial pieces
            // and emit a single [UNK] for the entire word (HF WordPiece rule).
            tmp.clear();
            tmp.push_back(kUnkId);
            break;
        }
        tmp.push_back(found);
        start = found_end;
    }

    out.insert(out.end(), tmp.begin(), tmp.end());
}

std::vector<std::string> WordPieceTokenizer::basic_tokenize(std::string_view text) {
    // Single pass: clean, CJK-wrap, lowercase + strip accents, and split on
    // whitespace/punctuation. Avoids the previous two-pass allocation and
    // repeated UTF-8 decode.
    std::vector<std::string> words;
    std::string current;
    current.reserve(32);

    const char *it = text.data();
    const char *end = it + text.size();
    while (it < end) {
        const char32_t cp = decode_utf8(it, end);
        if (is_control(cp)) continue;
        if (is_whitespace(cp)) {
            if (!current.empty()) {
                words.push_back(std::move(current));
                current.clear();
                current.reserve(32);
            }
            continue;
        }
        if (is_chinese_char(cp)) {
            if (!current.empty()) {
                words.push_back(std::move(current));
                current.clear();
                current.reserve(32);
            }
            std::string ch;
            encode_utf8(cp, ch);
            words.push_back(std::move(ch));
            continue;
        }
        if (is_punctuation(cp)) {
            if (!current.empty()) {
                words.push_back(std::move(current));
                current.clear();
                current.reserve(32);
            }
            std::string ch;
            encode_utf8(cp, ch);
            words.push_back(std::move(ch));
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
