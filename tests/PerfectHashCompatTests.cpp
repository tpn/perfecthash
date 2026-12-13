// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdio>
#include <memory>
#include <thread>
#include <vector>
#include <unistd.h>

#include <PerfectHash/PerfectHash.h>

namespace {

class PosixMappingTests : public ::testing::Test {
protected:
  void SetUp() override {
    std::unique_ptr<FILE, int (*)(FILE *)> file(tmpfile(), fclose);
    ASSERT_NE(file, nullptr);
    const int fd = fileno(file.get());
    const char marker = 'x';
    ASSERT_EQ(pwrite(fd, &marker, 1, page), 1);
    mapping = CreateFileMappingW(reinterpret_cast<HANDLE>(intptr_t(fd)),
                                 nullptr, PAGE_READONLY, 0, 0, nullptr);
    ASSERT_NE(mapping, nullptr);
  }

  void TearDown() override {
    if (mapping) {
      EXPECT_TRUE(CloseHandle(mapping));
    }
  }

  const DWORD page = static_cast<DWORD>(sysconf(_SC_PAGESIZE));
  HANDLE mapping = nullptr;
};

TEST_F(PosixMappingTests, ConcurrentAllocationsAndViews) {
  std::vector<std::thread> workers;
  for (int worker = 0; worker < 32; ++worker) {
    workers.emplace_back([this] {
      for (int i = 0; i < 1024; ++i) {
        auto buffer = static_cast<BYTE *>(
            VirtualAlloc(nullptr, page, MEM_COMMIT, PAGE_READWRITE));
        ASSERT_NE(buffer, nullptr);
        ASSERT_EQ(reinterpret_cast<uintptr_t>(buffer) % page, 0u);
        buffer[page - 1] = 42;
        auto guard = VirtualAllocEx(nullptr, nullptr, page, MEM_COMMIT,
                                    PAGE_NOACCESS);
        ASSERT_NE(guard, nullptr);

        // The second page contains exactly one byte. A busy address is
        // only a hint and must never replace the guard or the buffer.
        auto view = static_cast<const char *>(
            i % 2 ? MapViewOfFile(mapping, FILE_MAP_READ, 0, page, 0)
                  : MapViewOfFileEx(mapping, FILE_MAP_READ, 0, page, 1, guard));
        ASSERT_NE(view, nullptr);
        EXPECT_NE(view, guard);
        EXPECT_EQ(view[0], 'x');
        EXPECT_EQ(buffer[page - 1], 42);
        EXPECT_TRUE(VirtualFreeEx(nullptr, guard, i % 2 ? 0 : page, MEM_RELEASE));
        EXPECT_TRUE(UnmapViewOfFile(view));
        EXPECT_TRUE(VirtualFree(buffer, i % 2 ? page : 0, MEM_RELEASE));
      }
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
}

TEST_F(PosixMappingTests, OverflowAndReleaseByBase) {
  // More than 128 shards of 16 entries each. Release in allocation order
  // to exercise moves from overflow slabs into the inline storage.
  std::vector<void *> bases(4096);
  for (size_t i = 0; i < bases.size(); ++i) {
    bases[i] = i % 2 ? VirtualAlloc(nullptr, page, MEM_COMMIT, PAGE_NOACCESS)
                     : MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    ASSERT_NE(bases[i], nullptr);
  }
  EXPECT_FALSE(VirtualFree(bases[0], page, MEM_RELEASE));
  EXPECT_EQ(GetLastError(), DWORD(EINVAL));
  EXPECT_FALSE(UnmapViewOfFile(bases[1]));
  EXPECT_EQ(GetLastError(), DWORD(EINVAL));
  for (size_t i = 0; i < bases.size(); ++i) {
    if (i % 2) {
      EXPECT_TRUE(VirtualFree(bases[i], page, MEM_RELEASE));
      EXPECT_FALSE(VirtualFree(bases[i], 0, MEM_RELEASE));
    } else {
      EXPECT_TRUE(UnmapViewOfFile(bases[i]));
      EXPECT_FALSE(UnmapViewOfFile(bases[i]));
    }
  }
}

} // namespace
