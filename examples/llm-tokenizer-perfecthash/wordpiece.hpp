// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "piece.hpp"
#include <algorithm>
#include <array>
#include <unordered_map>
#include <unordered_set>

namespace bpe {

struct Dictionary {
    Index index;
    std::vector<Piece> pieces;
    std::vector<char> pool;
    Id longest = 0;
    Id unknown = miss;
};

#ifdef BPE_CUDA
struct PrefixDevice {
    virtual std::vector<Id> encode(const std::string &, const std::vector<Id> &) = 0;
    virtual ~PrefixDevice() = default;
};
std::unique_ptr<PrefixDevice> upload_prefix(const Dictionary &dict);
#endif

// Inputs are nonempty words after normalization and basic tokenization.
// The trie and warp paths use the same vocabulary including literal ##.
class WordPiece {
    struct Node {
        std::unordered_map<char, Id> edges;
        Id token = miss;
    };
    std::vector<Node> nodes{1};
    Context context;
    Dictionary dict;
#ifdef BPE_CUDA
    std::unique_ptr<PrefixDevice> device;
#endif

    void greedy(const std::string &word, std::vector<Id> &output) const
    {
        const auto before = output.size();
        for (size_t i = 0; i < word.size();) {
            Id node = 0, token = miss;
            size_t end = i;
            auto step = [&](char c) {
                const auto &edges = nodes[node].edges;
                auto it = edges.find(c);
                if (it == edges.end()) {
                    return false;
                }
                node = it->second;
                return true;
            };
            if (i == 0 || (step('#') && step('#'))) {
                for (size_t j = i; j < word.size() && step(word[j]); ++j) {
                    if (nodes[node].token != miss) {
                        token = nodes[node].token;
                        end = j + 1;
                    }
                }
            }
            if (token == miss) {
                output.resize(before);
                output.push_back(dict.unknown);
                return;
            }
            output.push_back(token);
            i = end;
        }
    }

public:
    explicit WordPiece(const std::vector<std::string> &vocab)
    {
        std::vector<Key> keys;
        std::unordered_set<Key> seen;
        for (const auto &s : vocab) {
            if (s.empty() || s.size() > UINT32_MAX - dict.pool.size()) {
                throw std::invalid_argument("invalid WordPiece vocabulary");
            }
            const Key key = digest(s.data(), Id(s.size()));
            if (!seen.insert(key).second) {
                throw std::invalid_argument("duplicate WordPiece digest");
            }
            Id node = 0;
            for (char c : s) {
                auto [it, added] = nodes[node].edges.emplace(c, Id(nodes.size()));
                node = it->second;
                if (added) {
                    nodes.emplace_back();
                }
            }
            nodes[node].token = Id(keys.size());
            if (s == "[UNK]") {
                dict.unknown = Id(keys.size());
            }
            keys.push_back(key);
            dict.longest = std::max(dict.longest, Id(s.size()));
            dict.pool.insert(dict.pool.end(), s.begin(), s.end());
        }
        if (dict.unknown == miss) {
            throw std::invalid_argument("missing [UNK]");
        }
        dict.index.build(context, keys, false);
        dict.pieces.resize(keys.size());
        Id offset = 0;
        for (Id i = 0; i < keys.size(); ++i) {
            const Id size = Id(vocab[i].size());
            dict.pieces.at(dict.index(keys[i])) = {i, offset, size};
            offset += size;
        }
    }

#ifdef BPE_CUDA
    void prepare() { device = upload_prefix(dict); }
#endif

    std::vector<Id> encode(const std::vector<std::string> &words, bool gpu) const
    {
        std::vector<Id> output;
        std::vector<Id> ends{0};
        std::string text;
        for (const auto &word : words) {
            if (word.empty() || word.size() > INT32_MAX - text.size()) {
                throw std::invalid_argument("invalid WordPiece input length");
            }
            if (gpu) {
                text += word;
                ends.push_back(Id(text.size()));
            } else if (std::count_if(word.begin(), word.end(), [](unsigned char c) {
                           return (c & 0xc0) != 0x80;
                       }) > 100) {
                output.push_back(dict.unknown);
            } else {
                greedy(word, output);
            }
        }
#ifdef BPE_CUDA
        if (gpu && device) {
            return words.empty() ? output : device->encode(text, ends);
        }
#endif
        if (gpu) {
            throw std::invalid_argument("prepare a CUDA prefix model first");
        }
        return output;
    }
};

} // namespace bpe
