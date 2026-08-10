#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace tree_rag::bench {

// What the corpus reader did with the raw file lines it scanned — the --smoke
// reader sanity pass reports these counts so a human/CI can eyeball that
// blank-line skipping, CRLF tolerance, all-digit "ID<TAB>" prefix stripping,
// and embedded-tab preservation all behave (corpus.cpp documents the shapes
// the adversarial generator produces at fixed line numbers).
struct CorpusReadStats {
    std::size_t lines_read{0};        // raw lines scanned (blanks and prefixes included)
    std::size_t blanks_skipped{0};    // blank/whitespace-only lines dropped
    std::size_t crlf_trimmed{0};      // lines whose trailing '\r' was trimmed
    std::size_t prefixes_stripped{0}; // all-digit "ID<TAB>" prefixes removed
    std::size_t embedded_tabs_kept{0}; // lines still containing a tab after parsing
};

// Reads every *.txt file under `dir` into one assertion list: one line per
// assertion. Order is deterministic — files sorted by filename, then line
// order. Blank lines are skipped; a trailing '\r' is trimmed (CRLF tolerance);
// a leading "ID<TAB>" prefix is stripped ONLY when the prefix is all digits
// (see corpus.cpp for the one-line caveat). `stats` receives the raw-line,
// skip, and strip counts for the smoke reader sanity pass.
//
// Throws std::runtime_error when `dir` is missing/unreadable or a file cannot
// be opened (fail fast — a half-read corpus would silently skew every rung).
std::vector<std::string> read_corpus(const std::filesystem::path& dir,
                                     CorpusReadStats& stats);

// Writes `count` deterministic synthetic sentences (one per line) to
// <dir>/sentences.txt — the --generate smoke/CI corpus. A seeded LCG over a
// fixed word list: the same count always yields the same corpus (reproducible,
// not realistic). The sentences are distinct, so the build's clustering sees
// real structure instead of collapsing into one community.
//
// With `adversarial = true` (--smoke's reader sanity pass only), hostile
// shapes are mixed in at fixed 1-based line numbers — every 50th line blank,
// every 97th line "\r\n"-terminated, lines 11/203/277 with an all-digit
// "ID<TAB>" prefix, lines 43/162 with a tab embedded mid-sentence — so the
// reader stats are deterministic and eyeballable. The non-adversarial output
// is byte-identical to the plain generator: the real ladder path is unchanged.
void generate_synthetic_corpus(std::size_t count, const std::filesystem::path& dir,
                               bool adversarial);

}  // namespace tree_rag::bench
