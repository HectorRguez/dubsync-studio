#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace dubsync {

struct SyllableBudget {
    int source_syllables = 1;
    int target_syllables = 1;
    int min_syllables = 1;
    int max_syllables = 2;
    double duration_s = 1.0;
};

struct IsochronyViolation {
    int index = 0;
    int actual_syllables = 0;
    int min_syllables = 1;
    int max_syllables = 2;
    double ratio = 1.0;  // actual / target
    std::string direction;  // "too_long" or "too_short"
};

namespace detail {

inline std::vector<uint32_t> utf8_to_codepoints(const std::string& s) {
    std::vector<uint32_t> cps;
    cps.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) |
                 ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            i += 4;
        } else {
            i += 1;
            continue;
        }
        cps.push_back(cp);
    }
    return cps;
}

inline uint32_t to_lower_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    if (cp >= 0x00C0 && cp <= 0x00D6) return cp + 32;  // À-Ö -> à-ö
    if (cp >= 0x00D8 && cp <= 0x00DE) return cp + 32;  // Ø-Þ -> ø-þ
    return cp;
}

inline bool is_latin_letter(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return true;
    if (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) return true;
    return false;
}

inline bool is_cjk_syllable(uint32_t cp) {
    // Hanzi (CJK Unified Ideographs)
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
    // Hangul Syllables
    if (cp >= 0xAC00 && cp <= 0xD7AF) return true;
    // Hiragana & Katakana (excluding small combining kana)
    if ((cp >= 0x3041 && cp <= 0x3096) || (cp >= 0x30A1 && cp <= 0x30FA)) {
        switch (cp) {
            case 0x3041: case 0x3043: case 0x3045: case 0x3047: case 0x3049:
            case 0x3063: case 0x3083: case 0x3085: case 0x3087: case 0x308E:
            case 0x30A1: case 0x30A3: case 0x30A5: case 0x30A7: case 0x30A9:
            case 0x30C3: case 0x30E3: case 0x30E5: case 0x30E7: case 0x30EE:
                return false;
            default:
                return true;
        }
    }
    return false;
}

inline bool is_latin_vowel(uint32_t cp, bool y_is_vowel) {
    switch (cp) {
        case 'a': case 'e': case 'i': case 'o': case 'u':
        case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4: case 0x00E5:  // àáâãäå
        case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB:  // èéêë
        case 0x00EC: case 0x00ED: case 0x00EE: case 0x00EF:  // ìíîï
        case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6:  // òóôõö
        case 0x00F9: case 0x00FA: case 0x00FB: case 0x00FC:  // ùúûü
            return true;
        case 'y': case 0x00FD: case 0x00FF:
            return y_is_vowel;
        default:
            return false;
    }
}

inline bool is_strong_romance_vowel(uint32_t cp) {
    switch (cp) {
        case 'a': case 'e': case 'o':
        case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4:
        case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB:
        case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6:
        case 0x00ED: case 0x00FA:  // accented í / ú break diphthongs in Spanish/Portuguese!
            return true;
        default:
            return false;
    }
}

inline int count_word_syllables_en(const std::vector<uint32_t>& w) {
    if (w.empty()) return 0;
    if (w.size() <= 3) return 1;

    int count = 0;
    bool prev_vowel = false;
    for (size_t i = 0; i < w.size(); ++i) {
        bool v = is_latin_vowel(w[i], true);
        if (v && !prev_vowel) count++;
        prev_vowel = v;
    }

    // Silent trailing 'e' (unless "-le" after consonant like "table")
    if (w.back() == 'e' && count > 1) {
        bool is_cle = (w.size() >= 3 && w[w.size() - 2] == 'l' &&
                       !is_latin_vowel(w[w.size() - 3], false));
        if (!is_cle) count--;
    }
    // Silent "-ed" unless after t/d
    if (w.size() >= 4 && w[w.size() - 2] == 'e' && w.back() == 'd' && count > 1) {
        uint32_t prev = w[w.size() - 3];
        if (prev != 't' && prev != 'd') count--;
    }
    // Hiatus pairs like "ia", "io", "eo", "ua" often add a syllable in English
    for (size_t i = 0; i + 1 < w.size(); ++i) {
        if ((w[i] == 'i' && (w[i + 1] == 'a' || w[i + 1] == 'o')) ||
            (w[i] == 'e' && w[i + 1] == 'o')) {
            // Skip "-tion" / "-sion"
            if (!(i >= 1 && (w[i - 1] == 't' || w[i - 1] == 's') && w[i + 1] == 'o')) {
                count++;
            }
        }
    }
    return std::max(1, count);
}

inline int count_word_syllables_romance(const std::vector<uint32_t>& w, const std::string& lang) {
    if (w.empty()) return 0;
    int count = 0;
    size_t i = 0;
    while (i < w.size()) {
        // Silent 'u' in qu / gu before e/i in Spanish/French/Portuguese
        if ((w[i] == 'q' || w[i] == 'g') && i + 2 < w.size() && w[i + 1] == 'u' &&
            (w[i + 2] == 'e' || w[i + 2] == 'i' || w[i + 2] == 0x00E9 || w[i + 2] == 0x00ED)) {
            i += 2;
            continue;
        }
        bool v = is_latin_vowel(w[i], false);
        if (!v) {
            i++;
            continue;
        }
        count++;
        // Check vowel cluster for hiatus vs diphthong
        size_t j = i + 1;
        while (j < w.size() && is_latin_vowel(w[j], false)) {
            // Two strong vowels (a/e/o/í/ú) form a hiatus -> separate syllable
            if (is_strong_romance_vowel(w[j - 1]) && is_strong_romance_vowel(w[j])) {
                count++;
            }
            j++;
        }
        i = j;
    }

    // French silent trailing 'e' / 'es'
    if (lang == "fr" && count > 1) {
        if (w.back() == 'e') {
            count--;
        } else if (w.size() >= 3 && w[w.size() - 2] == 'e' && w.back() == 's') {
            count--;
        }
    }
    return std::max(1, count);
}

}  // namespace detail

inline double lang_syllables_per_second(const std::string& lang) {
    if (lang == "es") return 5.8;
    if (lang == "fr") return 5.6;
    if (lang == "it") return 5.7;
    if (lang == "pt") return 5.5;
    if (lang == "de") return 4.9;
    if (lang == "ja") return 6.2;
    if (lang == "zh") return 4.3;
    if (lang == "ko") return 5.0;
    return 4.8;  // English / default
}

inline int count_syllables(const std::string& text, const std::string& lang = "en") {
    auto cps = detail::utf8_to_codepoints(text);
    int total = 0;
    std::vector<uint32_t> cur_word;

    auto flush_word = [&]() {
        if (cur_word.empty()) return;
        if (lang == "en") {
            total += detail::count_word_syllables_en(cur_word);
        } else {
            total += detail::count_word_syllables_romance(cur_word, lang);
        }
        cur_word.clear();
    };

    for (uint32_t raw : cps) {
        uint32_t cp = detail::to_lower_cp(raw);
        if (detail::is_cjk_syllable(cp)) {
            flush_word();
            total += 1;
        } else if (detail::is_latin_letter(cp)) {
            cur_word.push_back(cp);
        } else {
            flush_word();
        }
    }
    flush_word();
    return std::max(1, total);
}

inline SyllableBudget compute_syllable_budget(
    const std::string& source_text,
    double duration_s,
    const std::string& source_lang,
    const std::string& target_lang) {
    SyllableBudget b;
    b.duration_s = std::max(0.25, duration_s);
    b.source_syllables = count_syllables(source_text, source_lang);

    double src_rate = lang_syllables_per_second(source_lang);
    double tgt_rate = lang_syllables_per_second(target_lang);
    double rate_ratio = std::clamp(tgt_rate / src_rate, 0.85, 1.25);

    // Blend source-syllable projection with actual spoken time slot capacity
    double by_source = static_cast<double>(b.source_syllables) * rate_ratio;
    double by_duration = b.duration_s * tgt_rate;
    double ideal = 0.65 * by_source + 0.35 * by_duration;
    // Never allow ideal to exceed duration capacity by >10%
    ideal = std::min(ideal, by_duration * 1.08);

    b.target_syllables = std::max(1, static_cast<int>(std::llround(ideal)));
    int tol = std::max(1, static_cast<int>(std::llround(b.target_syllables * 0.15)));
    b.min_syllables = std::max(1, b.target_syllables - tol);
    b.max_syllables = std::max(b.min_syllables + 1, b.target_syllables + tol);
    return b;
}

inline std::vector<IsochronyViolation> audit_isochrony(
    const std::vector<std::string>& translated_texts,
    const std::vector<SyllableBudget>& budgets,
    const std::string& target_lang,
    double max_overflow_ratio = 1.18) {
    std::vector<IsochronyViolation> violations;
    size_t n = std::min(translated_texts.size(), budgets.size());
    for (size_t i = 0; i < n; ++i) {
        int actual = count_syllables(translated_texts[i], target_lang);
        const auto& b = budgets[i];
        double ratio = static_cast<double>(actual) / std::max(1, b.target_syllables);
        if (actual > b.max_syllables && ratio > max_overflow_ratio) {
            violations.push_back({
                static_cast<int>(i), actual, b.min_syllables, b.max_syllables, ratio, "too_long"
            });
        } else if (b.target_syllables >= 6 && actual < b.min_syllables && ratio < 0.65) {
            violations.push_back({
                static_cast<int>(i), actual, b.min_syllables, b.max_syllables, ratio, "too_short"
            });
        }
    }
    return violations;
}

}  // namespace dubsync
