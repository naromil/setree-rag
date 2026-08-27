// Golden tests for the hand-rolled WordPiece tokenizer (slice 3).
//
// No model required — pure vocabulary + algorithm. The expected id sequences
// were produced with the reference `tokenizers` library using the model's own
// vocab.txt + tokenizer.json (Rust BertWordPieceTokenizer), so they pin down the
// exact all-MiniLM-L6-v2 tokenization: lowercasing, punctuation splitting, "##"
// WordPiece continuations, CJK wrapping, and [CLS]/[SEP] specials.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "setr/embed/onnx_embedder.hpp"
#include "setr/embed/wordpiece_tokenizer.hpp"

namespace embed = setr::embed;

namespace {

int g_failures = 0;
#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "  FAIL: %s\n", (msg));                                           \
        }                                                                                          \
    } while (0)

bool eq(const std::vector<std::int32_t> &a, const std::vector<std::int32_t> &b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

struct GoldenCase {
    const char *text = nullptr;
    std::vector<std::int32_t> expected;  // includes [CLS] .. [SEP]
};

// Golden expectations, shared by the serial golden test and the concurrent
// thread-safety test below (each thread must reproduce these byte-identically).
// NOLINTNEXTLINE(bugprone-throwing-static-initialization) -- test fixture; bad_alloc-only
const std::vector<GoldenCase> kGoldenCases = {
    // Lowercasing + punctuation splitting + specials.
    {"Hello world! This is a test.", {101, 7592, 2088, 999, 2023, 2003, 1037, 3231, 1012, 102}},
    // WordPiece "##" continuation splitting.
    {"unaffable", {101, 14477, 20961, 3468, 102}},
    // Acronym "CRUD" splits via basic tokenizer into "cr" + "##ud".
    {"Playing CRUD operations on the database",
     {101, 2652, 13675, 6784, 3136, 2006, 1996, 7809, 102}},
    // CJK: tokenize_chinese_chars wraps each char; unknown -> [UNK] (100).
    // 你->UNK, 好->UNK, 世->known (1745), 界->UNK.
    {"\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C",  // 你好世界
     {101, 100, 100, 1745, 100, 102}},
    {"the quick brown fox jumps over the lazy dog",
     {101, 1996, 4248, 2829, 4419, 14523, 2058, 1996, 13971, 3899, 102}},
    {"I love Python programming language", {101, 1045, 2293, 18750, 4730, 2653, 102}},
    {"what time is it?", {101, 2054, 2051, 2003, 2009, 1029, 102}},
};

void run_golden(const embed::WordPieceTokenizer &tok) {
    for (const GoldenCase &c : kGoldenCases) {
        const std::vector<std::int32_t> got = tok.encode(c.text);
        std::fprintf(stderr, "  [%s] ids=%zu\n", c.text, got.size());
        CHECK(eq(got, c.expected), c.text);
    }
}

void run_special_ids(const embed::WordPieceTokenizer &tok) {
    // Special-token id constants must match the reference vocab.
    CHECK(embed::WordPieceTokenizer::kPadId == 0, "kPadId==0");
    CHECK(embed::WordPieceTokenizer::kUnkId == 100, "kUnkId==100");
    CHECK(embed::WordPieceTokenizer::kClsId == 101, "kClsId==101");
    CHECK(embed::WordPieceTokenizer::kSepId == 102, "kSepId==102");
    CHECK(embed::WordPieceTokenizer::kMaskId == 103, "kMaskId==103");
    (void)tok;
}

void run_truncation(const embed::WordPieceTokenizer &tok) {
    // Explicit small max_length must reserve [CLS]/[SEP] slots and truncate right.
    // max_length=5 -> budget = 5 - 2 = 3 text tokens: the, quick, brown (fox cut).
    const std::vector<std::int32_t> got = tok.encode("the quick brown fox", 5);
    const std::vector<std::int32_t> expected = {101, 1996, 4248, 2829, 102};
    CHECK(eq(got, expected), "truncate to 5 tokens");
}

void run_empty(const embed::WordPieceTokenizer &tok) {
    const std::vector<std::int32_t> got = tok.encode("");
    const std::vector<std::int32_t> expected = {101, 102};
    CHECK(eq(got, expected), "empty text -> [CLS] [SEP]");
}

void run_multibyte_fallback(const embed::WordPieceTokenizer &tok) {
    // BUG 3: prev_char_boundary scanned s[e-1] and produced malformed UTF-8
    // for any word needing fallback splitting with multi-byte chars.
    // "αX" lowercases to "αx": combined "αx" not in vocab but "α" and "##x"
    // are, so HF splits into [α, ##x]. Buggy code collapsed to [UNK].
    {
        const std::vector<std::int32_t> got = tok.encode("\xCE\xB1X");  // αX
        // 1155 = α, 2595 = ##x per vocab.txt
        const std::vector<std::int32_t> expected = {101, 1155, 2595, 102};
        CHECK(eq(got, expected), "multibyte fallback αX -> [α, ##x] not UNK");
    }
    // Additional: øX also exercises multibyte fallback after ø preservation fix.
    {
        const std::vector<std::int32_t> got = tok.encode("\xC3\xB8X");  // øX
        const std::vector<std::int32_t> expected = {101, 1100, 2595, 102};
        CHECK(eq(got, expected), "multibyte fallback øX -> [ø, ##x]");
    }
}

void run_preserve_o_stroke(const embed::WordPieceTokenizer &tok) {
    // ø/Ø must not be mapped to 'o' (NFD never decomposes them).
    {
        const std::vector<std::int32_t> got = tok.encode("\xC3\xB8");  // ø
        // 1100 = ø, 1051 = o. Ensure we keep the stroke.
        CHECK(got.size() == 3, "ø encodes to 3 ids");
        if (got.size() == 3) {
            CHECK(got[1] == 1100, "ø keeps stroke (id 1100) not o (1051)");
            CHECK(got[1] != 1051, "ø not mapped to o");
        }
    }
    {
        const std::vector<std::int32_t> got = tok.encode("\xC3\x98");  // Ø
        CHECK(got.size() == 3, "Ø encodes to 3 ids");
        if (got.size() == 3) CHECK(got[1] == 1100, "Ø lowercases to ø (1100)");
    }
}

void run_max_length_one(const embed::WordPieceTokenizer &tok) {
    // encode(max_length=1) must respect truncation contract (at most 1 token).
    {
        const std::vector<std::int32_t> got = tok.encode("hello world", 1);
        CHECK(got.size() <= 1, "max_length=1 respects contract (size<=1)");
        if (!got.empty()) CHECK(got[0] == 101, "max_length=1 returns [CLS] if anything");
    }
    {
        const std::vector<std::int32_t> got = tok.encode("hello world", 0);
        CHECK(got.empty(), "max_length=0 returns empty");
    }
    {
        const std::vector<std::int32_t> got = tok.encode("hello world", 2);
        CHECK(got.size() <= 2, "max_length=2 respects contract");
        CHECK(eq(got, std::vector<std::int32_t>{101, 102}), "max_length=2 -> [CLS, SEP]");
    }
}

void run_max_input_chars(const embed::WordPieceTokenizer &tok) {
    // kMaxInputCharsPerWord must compare character count, not byte length.
    // 75 × "α" = 75 chars (150 bytes) <=100 chars => must NOT collapse to UNK.
    // 101 × "α" = 101 chars => must collapse to UNK.
    auto repeat_alpha = [](std::size_t n) {
        std::string s;
        s.reserve(n * 2);
        for (std::size_t i = 0; i < n; ++i)
            s.append("\xCE\xB1");  // α
        return s;
    };
    {
        const std::string w = repeat_alpha(75);
        const std::vector<std::int32_t> got = tok.encode(w);
        // Not simply [CLS, UNK, SEP]; should be many ##α pieces.
        CHECK(got.size() > 3, "75 α chars not collapsed to UNK (char count 75)");
        const bool is_single_unk = (got.size() == 3 && got[1] == 100);
        CHECK(!is_single_unk, "75 α chars must not be single UNK (byte bug)");
    }
    {
        const std::string w = repeat_alpha(101);
        const std::vector<std::int32_t> got = tok.encode(w);
        CHECK(eq(got, std::vector<std::int32_t>{101, 100, 102}),
              "101 α chars -> single UNK (exceeds 100 chars)");
    }
}

void run_punctuation_fullwidth(const embed::WordPieceTokenizer &tok) {
    // Full-width/CJK punctuation must split like ASCII punctuation.
    // "hello，world" contains U+FF0C FULLWIDTH COMMA (vocab id 1989).
    {
        const std::vector<std::int32_t> got = tok.encode("hello\xEF\xBC\x8Cworld");
        // Expect: hello (7592), fullwidth comma (1989), world (2088)
        const std::vector<std::int32_t> expected = {101, 7592, 1989, 2088, 102};
        CHECK(eq(got, expected), "fullwidth comma splits like ascii");
    }
    // Cf chars (e.g. ZWJ U+200D) must NOT be treated as punctuation.
    {
        const std::vector<std::int32_t> with_cfw = tok.encode("a\xE2\x80\x8D"
                                                              "b");  // a + ZWJ + b
        const std::vector<std::int32_t> plain_ab = tok.encode("ab");
        // If Cf were punctuation, with_cfw would split into ["a", ZWJ, "b"] (3 words).
        // Correctly, it stays as one word containing Cf, so tokenization differs from
        // plain "a b" (which is two words). At minimum, it must not equal the
        // whitespace-split version.
        const std::vector<std::int32_t> spaced = tok.encode("a b");
        CHECK(!eq(with_cfw, spaced), "Cf ZWJ not treated as punctuation/space");
        (void)plain_ab;
    }
}

void run_partial_discard() {
    // BUG 6: mid-word split failure must discard earlier partial pieces and
    // emit a single [UNK] for the whole word. Build a minimal vocab where
    // "ab" and "##c" exist but "##d" does not, so "abcd" starts succeeding
    // then fails and must become [UNK] alone.
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "setr_wordpiece_partial_vocab.txt";
    {
        std::ofstream out(tmp);
        // Need specials at exact ids for ctor verification.
        out << "[PAD]\n";  // 0
        for (int i = 1; i < 100; ++i)
            out << "[unused" << (i - 1) << "]\n";
        out << "[UNK]\n";   // 100
        out << "[CLS]\n";   // 101
        out << "[SEP]\n";   // 102
        out << "[MASK]\n";  // 103
        // Custom entries beyond 103.
        out << "ab\n";   // 104
        out << "##c\n";  // 105
        // Note: deliberately no "##d" and no "##cd" and no "abcd".
    }
    try {
        const embed::WordPieceTokenizer tok(tmp);
        const std::vector<std::int32_t> got = tok.encode("abcd");
        // Whole word must be single UNK, not [ab, ##c, UNK].
        const std::vector<std::int32_t> expected_whole_unk = {101, 100, 102};
        CHECK(eq(got, expected_whole_unk),
              "partial discard: abcd with ab+##c prefix but missing ##d -> [UNK] alone");
        // Also ensure that a word that can be fully split keeps its pieces.
        const std::vector<std::int32_t> got2 = tok.encode("ab");
        CHECK(eq(got2, std::vector<std::int32_t>{101, 104, 102}), "ab fully found");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "  EXCEPTION in partial discard test: %s\n", e.what());
        CHECK(false, "partial discard vocab setup failed");
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
}

// Concurrent thread-safety check: kThreads threads each encode every golden text
// kIterations times and every result must be byte-identical to the serial golden
// ids computed once up front. encode() is const over the immutable vocab_, so a
// mismatch means hidden mutable state or a data race.
void run_concurrent(const embed::WordPieceTokenizer &tok) {
    constexpr std::size_t kThreads = 8;
    constexpr std::size_t kIterations = 50;

    // Serial golden ids, computed once on the main thread.
    std::vector<std::vector<std::int32_t>> golden;
    golden.reserve(kGoldenCases.size());
    for (const GoldenCase &c : kGoldenCases) {
        golden.push_back(tok.encode(c.text));
    }

    // One failure counter per thread (distinct memory slots, no atomics needed).
    std::vector<int> thread_failures(kThreads, 0);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (std::size_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&tok, &golden, &thread_failures, t] {
            int local_failures = 0;
            for (std::size_t it = 0; it < kIterations; ++it) {
                for (std::size_t i = 0; i < kGoldenCases.size(); ++i) {
                    const std::vector<std::int32_t> got = tok.encode(kGoldenCases[i].text);
                    if (!eq(got, golden[i])) {
                        ++local_failures;
                        std::fprintf(stderr,
                                     "  FAIL: thread %zu iter %zu text [%s] differs from "
                                     "serial golden\n",
                                     t, it, kGoldenCases[i].text);
                    }
                }
            }
            thread_failures[t] = local_failures;  // own slot, no data race
        });
    }
    for (std::thread &th : threads) {
        th.join();
    }

    int failures = 0;
    for (const int f : thread_failures) {
        failures += f;
    }
    CHECK(failures == 0, "all concurrent encodes match the serial golden ids");
    std::fprintf(stderr, "  %zu threads x %zu iterations: %d mismatches\n", kThreads, kIterations,
                 failures);
}

}  // namespace

int main() {
    try {
        const std::filesystem::path vocab = embed::default_all_minilm_vocab_path();
        std::fprintf(stderr, "vocab: %s\n", vocab.c_str());
        const embed::WordPieceTokenizer tok(vocab);

        std::fprintf(stderr, "-- golden tokenization --\n");
        run_golden(tok);
        std::fprintf(stderr, "-- special ids --\n");
        run_special_ids(tok);
        std::fprintf(stderr, "-- truncation --\n");
        run_truncation(tok);
        std::fprintf(stderr, "-- empty --\n");
        run_empty(tok);
        std::fprintf(stderr, "-- multibyte fallback (BUG 3) --\n");
        run_multibyte_fallback(tok);
        std::fprintf(stderr, "-- preserve o-stroke (accent) --\n");
        run_preserve_o_stroke(tok);
        std::fprintf(stderr, "-- max_length truncation --\n");
        run_max_length_one(tok);
        std::fprintf(stderr, "-- max input chars per word (char count) --\n");
        run_max_input_chars(tok);
        std::fprintf(stderr, "-- punctuation fullwidth/Cf --\n");
        run_punctuation_fullwidth(tok);
        std::fprintf(stderr, "-- partial discard (BUG 6, custom vocab) --\n");
        run_partial_discard();
        std::fprintf(stderr, "-- concurrent encode (thread safety) --\n");
        run_concurrent(tok);
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::fprintf(stderr, "wordpiece golden tests: all passed\n");
    return 0;
}
