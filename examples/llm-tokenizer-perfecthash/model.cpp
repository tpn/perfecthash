// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "piece.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <queue>
#include <string_view>
#include <unordered_set>

namespace py = pybind11;
namespace bpe {

using Rule = std::array<Id, 3>;
using Offsets = py::array_t<Id, py::array::c_style>;
using Output = std::vector<Id>;

class Model {
    Context context;
    Index words, pairs;
    std::array<Id, 256> bytes{};
    std::vector<Piece> pieces;
    std::vector<char> pool;
    std::vector<Key> rules;

    Id rank(Id a, Id b) const
    {
        const Key key = pair_key(a, b);
        const Id slot = pairs(key);
        return slot < rules.size() ? verify(rules[slot], key) : miss;
    }

    // Only the neighbors of a successful merge can change. Keep stale
    // candidates in the heap and discard them when their endpoints change.
    void merge(const char *text, Id n, Output &out) const
    {
        struct Node {
            Id id, prev, next;
        };
        std::vector<Node> list(n);
        for (Id i = 0; i < n; ++i) {
            list[i] = {bytes[static_cast<unsigned char>(text[i])], i - 1, i + 1};
        }
        using Edge = std::array<Id, 4>;
        std::priority_queue<Edge, std::vector<Edge>, std::greater<Edge>> heap;
        auto update = [&](Id i) {
            if (i >= n || list[i].next == n) {
                return;
            }
            const Id a = list[i].id, b = list[list[i].next].id;
            const Id value = rank(a, b);
            if (value != miss) {
                heap.push({value, i, a, b});
            }
        };
        for (Id i = 0; i < n; ++i) {
            update(i);
        }
        while (!heap.empty()) {
            const auto [value, i, a, b] = heap.top();
            heap.pop();
            Node &left = list[i];
            if (left.id != a || left.next == n || list[left.next].id != b) {
                continue;
            }
            Node &right = list[left.next];
            left.id = value;
            left.next = right.next;
            right.id = miss;
            if (left.next < n) {
                list[left.next].prev = i;
            }
            update(left.prev);
            update(i);
        }
        for (Id i = 0; i < n; i = list[i].next) {
            out.push_back(list[i].id);
        }
    }

public:
    Model(py::dict vocab, const std::vector<Rule> &merges, py::dict cache,
          bool jit)
    {
        std::vector<Key> keys;
        std::vector<Piece> records;
        std::unordered_set<Key> seen;
        bytes.fill(miss);
        auto add = [&](const std::string &s, const Output &ids) {
            if (ids.empty() || ids.size() > 3 || ids.size() > s.size() ||
                s.size() > UINT32_MAX - pool.size()) {
                throw std::invalid_argument("invalid piece length");
            }
            Key payload = Key(ids.size()) << 60;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] >= limit) {
                    throw std::invalid_argument("ID exceeds 18 bits");
                }
                payload |= Key(ids[i]) << (20 * i);
            }
            const Key key = digest(s.data(), Id(s.size()));
            if (!seen.insert(key).second) {
                // An omitted digest collision will miss byte verification
                // and run ordinary BPE. Require reconstructible vocabularies.
                return;
            }
            keys.push_back(key);
            records.push_back({payload, Id(pool.size()), Id(s.size())});
            pool.insert(pool.end(), s.begin(), s.end());
        };
        for (auto item : vocab) {
            const auto s = item.first.cast<std::string>();
            const Id id = item.second.cast<Id>();
            if (s.size() == 1) {
                if (id >= limit) {
                    throw std::invalid_argument("invalid byte rank");
                }
                bytes[static_cast<unsigned char>(s[0])] = id;
            } else {
                add(s, {id});
            }
        }
        if (std::find(bytes.begin(), bytes.end(), miss) != bytes.end()) {
            throw std::invalid_argument("all byte ranks are required");
        }
        for (auto item : cache) {
            const auto ids = item.second.cast<Output>();
            if (ids.size() < 2 || vocab.contains(item.first)) {
                throw std::invalid_argument("invalid multi-token entry");
            }
            add(item.first.cast<std::string>(), ids);
        }
        words.build(context, keys, jit);
        pieces.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            pieces.at(words(keys[i])) = records[i];
        }
        keys.clear();
        seen.clear();
        for (const auto &[left, right, id] : merges) {
            const Key key = pair_key(left, right);
            if (left >= id || right >= id || id >= limit ||
                !seen.insert(key).second) {
                throw std::invalid_argument("invalid merge rule");
            }
            keys.push_back(key);
        }
        pairs.build(context, keys, jit);
        rules.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            rules.at(pairs(keys[i])) = keys[i] | (Key(merges[i][2]) << 36);
        }
    }

    size_t storage() const
    {
        return words.descriptor.TableDataSizeInBytes +
               pairs.descriptor.TableDataSizeInBytes + sizeof(bytes) +
               pool.size() + pieces.size() * sizeof(Piece) +
               rules.size() * sizeof(Key);
    }

    py::tuple encode(py::bytes input, const Offsets &ends) const
    {
        using namespace pybind11::literals;
        const std::string_view text = input;
        if (reinterpret_cast<uintptr_t>(ends.data()) % alignof(Id)) {
            throw std::invalid_argument("unaligned offsets");
        }
        const auto offsets = ends.unchecked<1>();
        if (text.size() > INT32_MAX || ends.size() == 0 || offsets(0) != 0 ||
            offsets(ends.size() - 1) != text.size()) {
            throw std::invalid_argument("offsets must cover the entire input");
        }
        Output out;
        out.reserve(ends.size());
        Id singles = 0, small = 0, medium = 0, large = 0, cache = 0, tail = 0;
        for (py::ssize_t i = 1; i < ends.size(); ++i) {
            const Id start = offsets(i - 1), end = offsets(i);
            if (start >= end || end > text.size()) {
                throw std::invalid_argument("invalid piece boundary");
            }
            const char *p = text.data() + start;
            const Id n = end - start;
            if (n == 1) {
                out.push_back(bytes[static_cast<unsigned char>(*p)]);
                ++singles;
                continue;
            }
            const Id slot = words(digest(p, n));
            Id ids[3];
            const Id count = slot < pieces.size() ?
                pieces[slot].unpack(pool.data(), p, n, ids) : 0;
            if (!count) {
                merge(p, n, out);
                ++tail;
            } else {
                out.insert(out.end(), ids, ids + count);
                ++(count > 1 ? cache : n <= 8 ? small : n <= 16 ? medium : large);
            }
        }
        py::array_t<Id> ids(out.size());
        if (!out.empty()) {
            std::memcpy(ids.mutable_data(), out.data(), out.size() * sizeof(Id));
        }
        return py::make_tuple(ids, py::dict("byte"_a=singles, "small"_a=small,
            "medium"_a=medium, "large"_a=large, "cache"_a=cache, "tail"_a=tail));
    }
};

} // namespace bpe

PYBIND11_MODULE(ph_bpe, module)
{
    using namespace bpe;
    py::class_<Model>(module, "Model")
        .def(py::init<py::dict, const std::vector<Rule> &, py::dict, bool>())
        .def("encode", &Model::encode, py::arg("data"), py::arg("offsets").noconvert())
        .def_property_readonly("storage", &Model::storage);
}
