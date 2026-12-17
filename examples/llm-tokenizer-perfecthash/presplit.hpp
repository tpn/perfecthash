// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <pybind11/numpy.h>
#include <cstdint>

namespace bpe {

// See native.py for the character classes. Use Python's fixed-width
// code points for lookahead and emit offsets into the actual UTF-8 bytes.
template<class Char>
class Scanner {
    const Char *s;
    const char *type;
    const uint32_t n;
    const bool o200k;

    char kind(uint32_t i) const { return type[s[i]]; }
    bool newline(uint32_t i) const { return s[i] == '\r' || s[i] == '\n'; }
    static bool letter(char c) { return c == 'U' || c == 'L' || c == 'B'; }
    bool word(char c) const { return letter(c) || (o200k && c == 'M'); }
    static bool punct(char c) { return c == '.' || c == 'M'; }

    uint32_t contraction(uint32_t i) const
    {
        if (i + 1 >= n || s[i] != '\'') {
            return i;
        }
        // U+017F also folds to s in the Rust pattern.
        const auto first = s[i + 1] | 32u;
        if (first == 's' || first == 'd' || first == 'm' || first == 't' ||
            s[i + 1] == 0x17f) {
            return i + 2;
        }
        if (i + 2 < n) {
            const auto second = s[i + 2] | 32u;
            if ((first == 'l' && second == 'l') ||
                ((first == 'v' || first == 'r') && second == 'e')) {
                return i + 3;
            }
        }
        return i;
    }

    uint32_t letters(uint32_t i) const
    {
        if (!o200k) {
            while (i < n && letter(kind(i))) {
                ++i;
            }
            return i;
        }

        // The first o200k branch is upper* lower+, the second upper+
        // lower*. Uncased letters and marks belong to both sets. If no
        // lowercase letter follows, backtrack to the last such overlap
        // before trying the second branch. Only a pure upper suffix can
        // be visited twice. A leading mark can itself start the word.
        uint32_t overlap = 0;
        while (i < n && word(kind(i)) && kind(i) != 'L') {
            if (kind(i) != 'U') {
                overlap = i + 1;
            }
            ++i;
        }
        if (i < n && kind(i) == 'L') {
            do {
                ++i;
            } while (i < n && word(kind(i)) && kind(i) != 'U');
        } else if (overlap) {
            i = overlap;
        }
        return contraction(i);
    }

    uint32_t next(uint32_t i) const
    {
        if (!o200k) {
            const auto end = contraction(i);
            if (end != i) {
                return end;
            }
        }
        const char c = kind(i);
        if (word(c)) {
            return letters(i);
        }
        if (c == 'N') {
            uint32_t end = i + 1;
            while (end < n && end - i < 3 && kind(end) == 'N') {
                ++end;
            }
            return end;
        }
        if (!newline(i) && i + 1 < n && word(kind(i + 1))) {
            return letters(i + 1);
        }
        uint32_t j = i + (s[i] == ' ');
        if (j < n && punct(kind(j))) {
            do {
                ++j;
            } while (j < n && punct(kind(j)));
            while (j < n && (newline(j) || (o200k && s[j] == '/'))) {
                ++j;
            }
            return j;
        }
        // cl100k checks trailing whitespace before its newline branch.
        // Otherwise leave one space for a potential prefix on the next
        // piece, except when the run contains a line break.
        uint32_t line = 0;
        j = i + 1;
        if (newline(i)) {
            line = j;
        }
        while (j < n && kind(j) == 'S') {
            if (newline(j)) {
                line = j + 1;
            }
            ++j;
        }
        if (line && (o200k || j != n)) {
            return line;
        }
        return j == n || j == i + 1 ? j : j - 1;
    }

public:
    Scanner(const Char *text, const char *classes, uint32_t length, bool large)
        : s(text), type(classes), n(length), o200k(large) {}

    pybind11::array_t<uint32_t> scan(uint32_t size) const
    {
        // Write directly into the output. A normal record needs at most
        // 256 KiB plus the initial zero. Count larger inputs first so
        // even a single long word needs only two offsets.
        pybind11::ssize_t capacity = n + 1;
        if (n > (1u << 16)) {
            capacity = 1;
            for (uint32_t i = 0; i < n; i = next(i)) {
                ++capacity;
            }
        }
        pybind11::array_t<uint32_t> out(capacity);
        auto *ends = out.mutable_data();
        pybind11::ssize_t count = 1;
        uint32_t i = 0, bytes = 0;
        ends[0] = 0;
        // For a single piece the input byte count is its final offset.
        if (capacity == 2) {
            ends[1] = size;
            return out;
        }
        while (i < n) {
            const auto j = next(i);
            if (n == size) {
                bytes = j;
            } else {
                for (auto k = i; k < j; ++k) {
                    const uint32_t c = s[k];
                    bytes += 1 + (c >= 0x80) + (c >= 0x800) + (c >= 0x10000);
                }
            }
            ends[count++] = bytes;
            i = j;
        }
        if (count < capacity) {
            out.resize({count});
        }
        return out;
    }
};

inline pybind11::tuple presplit(pybind11::str text, pybind11::bytes classes,
                                bool o200k)
{
    namespace py = pybind11;
    if (PyBytes_GET_SIZE(classes.ptr()) != 0x110000) {
        throw py::value_error("expected a Unicode class table");
    }
    auto *obj = text.ptr();
    auto data = py::reinterpret_steal<py::bytes>(PyUnicode_AsUTF8String(obj));
    if (!data) {
        throw py::error_already_set();
    }
    const auto size = PyBytes_GET_SIZE(data.ptr());
    if (size > INT32_MAX) {
        throw py::value_error("batch exceeds 2 GiB");
    }
    const auto n = static_cast<uint32_t>(PyUnicode_GET_LENGTH(obj));
    const char *table = PyBytes_AS_STRING(classes.ptr());
    auto scan = [&](auto *p) {
        auto ends = Scanner(p, table, n, o200k).scan(
            static_cast<uint32_t>(size));
        return py::make_tuple(data, ends);
    };
    if (PyUnicode_KIND(obj) == PyUnicode_1BYTE_KIND) {
        return scan(PyUnicode_1BYTE_DATA(obj));
    }
    if (PyUnicode_KIND(obj) == PyUnicode_2BYTE_KIND) {
        return scan(PyUnicode_2BYTE_DATA(obj));
    }
    return scan(PyUnicode_4BYTE_DATA(obj));
}

} // namespace bpe
