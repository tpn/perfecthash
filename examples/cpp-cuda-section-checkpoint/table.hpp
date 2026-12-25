// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace checkpoint {

struct Section {
    std::string name;
    unsigned char *data;
    std::size_t bytes;
    std::size_t width;
};

// Each device range is borrowed from Table. Its logical byte count excludes
// the zero padding through the end of the last 4096-byte page.
class Table {
public:
    Table(std::size_t count, bool random);
    ~Table();
    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;

    const std::vector<Section> &sections() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace checkpoint
