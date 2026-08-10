#include "corpus.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tree_rag::bench {

namespace {

// True when `line` is empty or all whitespace — the same "blank" predicate
// build_tree enforces on leaf texts (an all-whitespace line would otherwise
// abort the build with std::invalid_argument).
bool is_blank(std::string_view line) {
    for (const char c : line) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

// True when `prefix` is non-empty and made up solely of ASCII digits.
bool is_all_digits(std::string_view prefix) {
    if (prefix.empty()) {
        return false;
    }
    for (const char c : prefix) {
        if (c < '0' || c > '9') {
            return false;
        }
    }
    return true;
}

// The adversarial shape a generated line takes, keyed by its 1-based line
// number. The positions are fixed so the --smoke reader stats are deterministic
// and eyeballable against this table:
//   * every 50th line  -> blank line              (reader: blanks_skipped)
//   * every 97th line  -> "\r\n" line ending      (reader: crlf_trimmed)
//   * lines 11/203/277 -> all-digit "ID<TAB>" prefix (reader: prefixes_stripped)
//   * lines 43/162     -> tab embedded mid-sentence (reader: embedded_tabs_kept)
enum class AdversarialShape : std::uint8_t { kNormal, kBlank, kCrlf, kIdPrefix, kEmbeddedTab };

AdversarialShape adversarial_shape(std::size_t line_no) {
    if (line_no % 50 == 0) {
        return AdversarialShape::kBlank;
    }
    if (line_no % 97 == 0) {
        return AdversarialShape::kCrlf;
    }
    if (line_no == 11 || line_no == 203 || line_no == 277) {
        return AdversarialShape::kIdPrefix;
    }
    if (line_no == 43 || line_no == 162) {
        return AdversarialShape::kEmbeddedTab;
    }
    return AdversarialShape::kNormal;
}

}  // namespace

std::vector<std::string> read_corpus(const std::filesystem::path& dir,
                                     CorpusReadStats& stats) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) {
        throw std::runtime_error("read_corpus: not a directory: " + dir.string());
    }

    std::vector<std::filesystem::path> files;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(dir, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".txt") {
            files.push_back(entry.path());
        }
    }
    if (ec) {
        throw std::runtime_error("read_corpus: cannot list " + dir.string() + ": " +
                                 ec.message());
    }
    std::sort(files.begin(), files.end(),
              [](const std::filesystem::path& a, const std::filesystem::path& b) {
                  return a.filename().string() < b.filename().string();
              });

    std::vector<std::string> lines;
    for (const std::filesystem::path& file : files) {
        std::ifstream in(file);
        if (!in) {
            throw std::runtime_error("read_corpus: cannot open " + file.string());
        }
        std::string line;
        while (std::getline(in, line)) {
            ++stats.lines_read;
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();  // CRLF tolerance
                ++stats.crlf_trimmed;
            }
            // A leading "ID<TAB>" prefix is stripped ONLY when the prefix is all
            // digits (the Leipzig layout). One-line caveat: a user line like
            // "2025<TAB>Sales report" would lose its prefix — digits cannot tell
            // an id from a sentence-leading year.
            const std::string_view line_view(line);
            const std::size_t tab = line.find('\t');
            if (tab != std::string::npos && is_all_digits(line_view.substr(0, tab))) {
                line.erase(0, tab + 1);
                ++stats.prefixes_stripped;
            }
            if (is_blank(line)) {
                ++stats.blanks_skipped;
                continue;
            }
            if (line.find('\t') != std::string::npos) {
                ++stats.embedded_tabs_kept;
            }
            lines.push_back(std::move(line));
        }
    }
    return lines;
}

void generate_synthetic_corpus(std::size_t count, const std::filesystem::path& dir,
                               bool adversarial) {
    constexpr std::array<std::string_view, 48> kWords = {
        "market",   "policy",  "river",   "signal",  "winter", "budget",  "citizen",
        "engine",   "record",  "garden",  "network", "office", "summer",  "pattern",
        "factory",  "vote",    "bridge",  "studio",  "climate", "ticket", "tunnel",
        "gallery",  "census",  "pilot",   "battery", "library", "reserve", "temple",
        "horizon",  "invoice", "meadow",  "panel",   "quartz",  "banner",  "circuit",
        "dossier",  "mosaic",  "vertex",  "courier", "anchor",  "orbital", "printer",
        "quantum",  "reflect", "shelter", "tractor", "vantage", "walnut",
    };

    // Deterministic LCG (splitmix64 constants): the same count always produces
    // the same corpus — --generate exists for smoke/CI, so reproducibility beats
    // realism.
    std::uint64_t state = 0xE15E15E15E15E15ULL;
    const auto next_u64 = [&state]() -> std::uint64_t {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state;
    };

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        throw std::runtime_error("generate_synthetic_corpus: cannot create " +
                                 dir.string() + ": " + ec.message());
    }
    std::ofstream out(dir / "sentences.txt");
    if (!out) {
        throw std::runtime_error("generate_synthetic_corpus: cannot write " +
                                 (dir / "sentences.txt").string());
    }
    for (std::size_t i = 0; i < count; ++i) {
        const AdversarialShape shape =
            adversarial ? adversarial_shape(i + 1) : AdversarialShape::kNormal;
        if (shape == AdversarialShape::kBlank) {
            out << '\n';
            continue;
        }
        // 8..16 words per sentence, drawn from the seeded stream.
        const std::size_t word_count = 8 + static_cast<std::size_t>(next_u64() % 9);
        std::string sentence;
        sentence.reserve(word_count * 8);
        for (std::size_t w = 0; w < word_count; ++w) {
            if (w > 0) {
                sentence += ' ';
            }
            sentence += kWords[static_cast<std::size_t>((next_u64() >> 33) % kWords.size())];
        }
        if (shape == AdversarialShape::kEmbeddedTab) {
            // Replace the second word separator with a tab: an embedded tab the
            // reader must leave intact (the prefix before it is not all digits).
            const std::size_t first_space = sentence.find(' ');
            sentence[sentence.find(' ', first_space + 1)] = '\t';
        }
        if (shape == AdversarialShape::kIdPrefix) {
            out << "12345\t";
        }
        out << sentence;
        if (shape == AdversarialShape::kCrlf) {
            out << ".\r\n";
        } else {
            out << ".\n";
        }
    }
}

}  // namespace tree_rag::bench
