#include "text_utils.hpp"

#include <string>

namespace setr::inspect {

std::string sanitize_utf8(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c <= 0x7Fu) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u) {
                out.push_back(s[i]);
                out.push_back(s[i + 1]);
                i += 2;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xE0u) {
            if (i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0xA0u &&
                static_cast<unsigned char>(s[i + 1]) <= 0xBFu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xE1u && c <= 0xECu) {
            if (i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xEDu) {
            if (i + 2 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80u &&
                static_cast<unsigned char>(s[i + 1]) <= 0x9Fu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xEEu && c <= 0xEFu) {
            if (i + 2 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 3));
                i += 3;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xF0u) {
            if (i + 3 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x90u &&
                static_cast<unsigned char>(s[i + 1]) <= 0xBFu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c >= 0xF1u && c <= 0xF3u) {
            if (i + 3 < s.size() && (static_cast<unsigned char>(s[i + 1]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (c == 0xF4u) {
            if (i + 3 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80u &&
                static_cast<unsigned char>(s[i + 1]) <= 0x8Fu &&
                (static_cast<unsigned char>(s[i + 2]) & 0xC0u) == 0x80u &&
                (static_cast<unsigned char>(s[i + 3]) & 0xC0u) == 0x80u) {
                out.append(s.substr(i, 4));
                i += 4;
                continue;
            }
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        out.append("\xEF\xBF\xBD");
        ++i;
    }
    return out;
}

std::string truncate_text(const std::string &s, std::size_t n) {
    const std::string clean = sanitize_utf8(s);
    if (n == 0 || clean.size() <= n) {
        return clean;
    }
    std::size_t cut = n;
    while (cut > 0 && cut < clean.size() &&
           (static_cast<unsigned char>(clean[cut]) & 0xC0u) == 0x80u) {
        --cut;
    }
    return clean.substr(0, cut) + "...";
}

}  // namespace setr::inspect
