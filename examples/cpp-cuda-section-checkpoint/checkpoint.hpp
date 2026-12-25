// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "table.hpp"

namespace checkpoint {

struct Extent {
    std::string name;
    std::size_t logical;
    std::size_t offset;
    std::size_t stored;
    bool compressed;
};

// Keep the immutable table and current CUDA device alive for this session.
// Only restore our own most recent successful save to a fresh O_DIRECT file.
class Checkpoint {
public:
    Checkpoint(const Table &table, bool compress);
    Checkpoint(Table &&, bool) = delete;
    ~Checkpoint();

    void save(int fd);
    // Borrowed device ranges remain valid until the next restore or destruction.
    const std::vector<Section> &restore(int fd);
    const std::vector<Extent> &extents() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace checkpoint
