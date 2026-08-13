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
