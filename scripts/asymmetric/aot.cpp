// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Compile once per unmodified C++20 header. Keep writes and tail handling
// identical to the online batch interface.
// Both libraries use the same generated namespace. Keep their inline
// arrays local so the loader cannot coalesce the two definitions.
#pragma GCC visibility push(hidden)
#include TABLE_HEADER
#pragma GCC visibility pop

extern "C" std::size_t AotSize()
{
    return sizeof(perfecthash::generated::TABLE_NAME::table_data);
}

namespace Table = perfecthash::generated::TABLE_NAME;

extern "C" const void *AotData()
{
    return Table::table_data.data();
}

extern "C" void AotScalar(const std::uint32_t *Keys, std::size_t Count,
                          std::uint32_t *Indexes)
{
    for (std::size_t Index = 0; Index < Count; ++Index) {
        Indexes[Index] = Table::index(Keys[Index]);
    }
}

extern "C" void AotBatch(const std::uint32_t *Keys, std::size_t Count,
                         std::uint32_t *Indexes)
{
    Table::index_batch(Keys, Count, Indexes);
}
