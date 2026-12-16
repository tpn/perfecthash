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
    Id unknown = miss;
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
                output.push_back(unknown);
                return;
            }
            output.push_back(token);
            i = end;
        }
    }

public:
    explicit WordPiece(const std::vector<std::string> &vocab, bool gpu)
    {
        size_t total = 0;
        for (size_t i = 0; i < vocab.size(); ++i) {
            const auto &s = vocab[i];
            if (s.empty() || s.size() > UINT32_MAX - total) {
                throw std::invalid_argument("invalid WordPiece vocabulary");
            }
            total += s.size();
            if (s == "[UNK]") {
                unknown = Id(i);
            }
            if (gpu) {
                continue;
            }
            Id node = 0;
            for (char c : s) {
                auto [it, added] = nodes[node].edges.emplace(c, Id(nodes.size()));
                node = it->second;
                if (added) {
                    nodes.emplace_back();
                }
            }
            if (nodes[node].token != miss) {
                throw std::invalid_argument("duplicate WordPiece token");
            }
            nodes[node].token = Id(i);
        }
        if (unknown == miss) {
            throw std::invalid_argument("missing [UNK]");
        }
        if (!gpu) {
            return;
        }
#ifdef BPE_CUDA
        Context context;
        Dictionary dict;
        dict.unknown = unknown;
        std::vector<Key> keys;
        std::unordered_set<Key> seen;
        for (const auto &s : vocab) {
            const Key key = digest(s.data(), Id(s.size()));
            if (!seen.insert(key).second) {
                throw std::invalid_argument("duplicate WordPiece digest");
            }
            keys.push_back(key);
            dict.longest = std::max(dict.longest, Id(s.size()));
            dict.pool.insert(dict.pool.end(), s.begin(), s.end());
        }
        dict.index.build(context, keys, false);
        dict.pieces.resize(keys.size());
        Id offset = 0;
        for (Id i = 0; i < keys.size(); ++i) {
            const Id size = Id(vocab[i].size());
            dict.pieces.at(dict.index(keys[i])) = {i, offset, size};
            offset += size;
        }
        device = upload_prefix(dict);
#else
        throw std::invalid_argument("built without CUDA");
#endif
    }

    std::vector<Id> encode(const std::vector<std::string> &words) const
    {
#ifdef BPE_CUDA
        const bool gpu = bool(device);
#else
        constexpr bool gpu = false;
#endif
        std::vector<Id> output;
        std::vector<Id> ends{0};
        std::string text;
        if (words.size() > INT32_MAX) {
            throw std::invalid_argument("too many WordPiece inputs");
        }
        for (const auto &word : words) {
            if (word.empty()) {
                throw std::invalid_argument("empty WordPiece input");
            }
            // At most 400 UTF-8 bytes can fit in 100 code points.
            const bool reject = word.size() > 400 ||
                (word.size() > 100 && std::count_if(
                    word.begin(), word.end(), [](unsigned char c) {
                        return (c & 0xc0) != 0x80;
                    }) > 100);
            if (gpu) {
                // An empty span preserves the position of an unknown
                // word without uploading its bytes or reserving output.
                if (!reject) {
                    if (word.size() > INT32_MAX - text.size()) {
                        throw std::invalid_argument("WordPiece batch too large");
                    }
                    text += word;
                }
                ends.push_back(Id(text.size()));
            } else if (reject) {
                output.push_back(unknown);
            } else {
                greedy(word, output);
            }
        }
#ifdef BPE_CUDA
        if (gpu) {
            return words.empty() ? output : device->encode(text, ends);
        }
#endif
        return output;
    }
};

} // namespace bpe
