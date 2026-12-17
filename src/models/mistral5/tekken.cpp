// src/models/mistral5/tekken.cpp - the Tekken v15 split of a text into the pieces its merges run in.
#include "unicode_flags.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace basalt::models::mistral5 {
namespace {
// Case classes for the two overlapping letter runs in Tekken v15.
#include "case_ranges.inc"
int letter_class(uint32_t c) {
    auto it = std::lower_bound(std::begin(ranges), std::end(ranges), c,
                               [](const CaseRange& r, uint32_t n) { return r.last < n; });
    return it != std::end(ranges) && it->first <= c ? it->bits : 0;
}
} // namespace
void tekken(const char* text, size_t size, std::vector<size_t>& ends) {
    using namespace program::tokenizer;
    ends.clear(); // Basalt reuses this buffer across pieces and requests.
    auto ptr = reinterpret_cast<const uint8_t*>(text);
    auto table = cpt_flag_table();
    auto at = [&](size_t p) { return peek_cp(ptr, size, table, p); };
    auto nl = [](uint32_t c) { return c == '\n' || c == '\r'; };
    size_t i = 0;
    while (i < size) {
        auto a = at(i);
        size_t start = (!(a.fl & (kLetter | kNumber)) && !nl(a.cp)) ? a.next : i;
        auto word = [&](size_t j) {
            size_t last = 0;
            while (j < size && (letter_class(at(j).cp) & 1)) {
                auto u = at(j);
                j = u.next;
                if (letter_class(u.cp) & 2)
                    last = j;
            }
            if (j < size && (letter_class(at(j).cp) & 2)) {
                do {
                    j = at(j).next;
                } while (j < size && (letter_class(at(j).cp) & 2));
                return j;
            }
            return last ? last : j;
        };
        auto end = word(start);
        if (end > start) {
            i = end;
            ends.push_back(i);
            continue;
        }
        if (a.fl & kNumber) {
            size_t j = i, n = 0;
            while (j < size && (at(j).fl & kNumber)) {
                j = at(j).next;
                n++;
            }
            int step = int((n - 1) % 3) + 1;
            for (; i < j; step = 3) {
                for (int k = 0; k < step; k++)
                    i = at(i).next;
                ends.push_back(i);
            }
            continue;
        }
        size_t j = a.cp == ' ' ? a.next : i;
        auto punct = [](uint16_t fl) { return !(fl & (kWhitespace | kLetter | kNumber)); };
        if (j < size && punct(at(j).fl)) {
            do {
                j = at(j).next;
            } while (j < size && punct(at(j).fl));
            while (j < size && (nl(at(j).cp) || at(j).cp == '/'))
                j = at(j).next;
            i = j;
            ends.push_back(i);
            continue;
        }
        size_t last = 0, before = i;
        j = i;
        while (j < size && (at(j).fl & kWhitespace)) {
            auto u = at(j);
            before = j;
            j = u.next;
            if (nl(u.cp))
                last = j;
        }
        i = last ? last : (j < size && before > i ? before : std::max(j, a.next));
        ends.push_back(i);
    }
}
} // namespace basalt::models::mistral5
