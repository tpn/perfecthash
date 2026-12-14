// Copyright (c) 2026 Trent Nelson <trent@trent.me>
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdio>
#include <memory>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <PerfectHash/PerfectHash.h>

#ifdef PH_LINUX
#include <sys/syscall.h>
#include "../src/PerfectHash/PerfectHashCompatView.h"
#if __has_include(<linux/memfd.h>)
#include <linux/memfd.h>
#endif
#endif

namespace {

class PosixMappingTests : public ::testing::Test {
protected:
  void SetUp() override {
    std::unique_ptr<FILE, int (*)(FILE *)> file(tmpfile(), fclose);
    ASSERT_NE(file, nullptr);
    const char marker = 'x';
    ASSERT_EQ(pwrite(fileno(file.get()), &marker, 1, page), 1);
    // tmpfile can occupy slot zero when the runner has no standard input.
    const int fd = fcntl(fileno(file.get()), F_DUPFD, 3);
    ASSERT_GE(fd, 3);
    mapping = CreateFileMappingW(reinterpret_cast<HANDLE>(intptr_t(fd)),
                                 nullptr, PAGE_READONLY, 0, 0, nullptr);
    EXPECT_EQ(close(fd), 0);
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

TEST(PosixDescriptorTests, RawDescriptorIsNotAMappingPointer) {
  std::unique_ptr<FILE, int (*)(FILE *)> file(tmpfile(), fclose);
  ASSERT_NE(file, nullptr);
  const char marker = 'x';
  ASSERT_EQ(pwrite(fileno(file.get()), &marker, 1, 0), 1);
  const int fd = fcntl(fileno(file.get()), F_DUPFD, 3);
  ASSERT_GE(fd, 3);
  const auto handle = reinterpret_cast<HANDLE>(intptr_t(fd));
  EXPECT_EQ(WaitForSingleObject(handle, 0), DWORD(WAIT_FAILED));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_FALSE(SetEvent(handle));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  auto view = static_cast<const char *>(MapViewOfFile(handle, FILE_MAP_READ,
                                                       0, 0, 0));
  EXPECT_EQ(close(fd), 0);
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(view[0], marker);
  EXPECT_TRUE(UnmapViewOfFile(view));
}

TEST(PosixDescriptorTests, ClosedDescriptorAboveReducedLimit) {
  // Change the descriptor limit in a child only. A closed descriptor can
  // exceed the current limit and must still never be probed as a pointer.
  ASSERT_EXIT(
      {
        struct rlimit limit;
        FILE *file = tmpfile();
        const int fd = file ? fcntl(fileno(file), F_DUPFD, 3) : -1;
        if (fd < 3 || getrlimit(RLIMIT_NOFILE, &limit) != 0) {
          _exit(1);
        }
        limit.rlim_cur = static_cast<rlim_t>(fd);
        if (setrlimit(RLIMIT_NOFILE, &limit) != 0 || close(fd) != 0) {
          _exit(2);
        }
        const auto handle = reinterpret_cast<HANDLE>(intptr_t(fd));
        const auto view = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0);
        _exit(view == nullptr && GetLastError() == EBADF ? 0 : 3);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(PosixDescriptorTests, MapsRedirectedStandardInput) {
  ASSERT_EXIT(
      {
        FILE *file = tmpfile();
        if (!file || pwrite(fileno(file), "x", 1, 0) != 1 ||
            dup2(fileno(file), STDIN_FILENO) != STDIN_FILENO) {
          _exit(1);
        }
        auto input = GetStdHandle(STD_INPUT_HANDLE);
        auto raw = static_cast<const char *>(
            MapViewOfFile(input, FILE_MAP_READ, 0, 0, 0));
        if (!raw || *raw != 'x' || !UnmapViewOfFile(raw)) {
          _exit(2);
        }
        auto mapping = CreateFileMappingW(input, nullptr, PAGE_READONLY,
                                          0, 0, nullptr);
        if (!mapping || close(STDIN_FILENO) != 0) {
          _exit(3);
        }
        auto view = static_cast<const char *>(
            MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!view || *view != 'x' || !UnmapViewOfFile(view)) {
          _exit(4);
        }
        _exit(CloseHandle(mapping) ? 0 : 5);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(PosixDescriptorTests, MappingCanOwnDescriptorZero) {
  ASSERT_EXIT(
      {
        struct rlimit limit;
        FILE *file = tmpfile();
        if (!file || getrlimit(RLIMIT_NOFILE, &limit) != 0) {
          _exit(1);
        }
        const int fd = fcntl(fileno(file), F_DUPFD, 3);
        if (fd < 0 || pwrite(fd, "x", 1, 0) != 1) {
          _exit(2);
        }
        // Leave only slot zero available for the mapping's duplicate.
        close(STDIN_FILENO);
        limit.rlim_cur = 1;
        if (setrlimit(RLIMIT_NOFILE, &limit) != 0) {
          _exit(3);
        }
        const auto handle = reinterpret_cast<HANDLE>(intptr_t(fd));
        auto mapping = CreateFileMappingW(handle, nullptr, PAGE_READONLY,
                                          0, 0, nullptr);
        if (!mapping || close(fd) != 0) {
          _exit(4);
        }
        if (MapViewOfFile(nullptr, FILE_MAP_READ, 0, 0, 0) ||
            GetLastError() != EBADF) {
          _exit(7);
        }
        auto view = static_cast<const char *>(
            MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!view || *view != 'x' || !UnmapViewOfFile(view) ||
            !CloseHandle(mapping)) {
          _exit(5);
        }
        _exit(fcntl(STDIN_FILENO, F_GETFD) == -1 && errno == EBADF ? 0 : 6);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST(PosixDescriptorTests, EventRemainsDistinctFromDescriptors) {
  auto event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  ASSERT_NE(event, nullptr);
  ASSERT_NE(event, INVALID_HANDLE_VALUE);
  EXPECT_FALSE(MapViewOfFile(INVALID_HANDLE_VALUE, FILE_MAP_READ, 0, 0, 0));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_FALSE(MapViewOfFile(event, FILE_MAP_READ, 0, 0, 0));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_TRUE(SetEvent(event));
  EXPECT_EQ(WaitForSingleObject(event, 0), DWORD(WAIT_OBJECT_0));
  EXPECT_TRUE(ResetEvent(event));
  EXPECT_EQ(WaitForSingleObject(event, 0), DWORD(WAIT_TIMEOUT));
  EXPECT_TRUE(CloseHandle(event));
}

TEST_F(PosixMappingTests, MappingCannotTruncateOrWriteTheFile) {
  LARGE_INTEGER zero{};
  DWORD written = 1;
  ASSERT_FALSE(SetFilePointerEx(mapping, zero, nullptr, FILE_BEGIN));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_FALSE(WriteFile(mapping, "y", 1, &written, nullptr));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_EQ(written, 0u);

  auto view = static_cast<const char *>(
      MapViewOfFile(mapping, FILE_MAP_READ, 0, page, 0));
  ASSERT_NE(view, nullptr);
  EXPECT_EQ(*view, 'x');
  EXPECT_TRUE(UnmapViewOfFile(view));
}

TEST_F(PosixMappingTests, MappingIsNotAnEvent) {
  EXPECT_EQ(WaitForSingleObject(mapping, 0), DWORD(WAIT_FAILED));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_FALSE(SetEvent(mapping));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_FALSE(ResetEvent(mapping));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
  EXPECT_FALSE(CloseEvent(mapping));
  EXPECT_EQ(GetLastError(), DWORD(EBADF));
}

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

TEST_F(PosixMappingTests, ReleaseIncludesTrailingGuardPage) {
  // RtlCreateBuffer reports just the usable bytes to RtlDestroyBuffer.
  auto base = static_cast<BYTE *>(
      VirtualAlloc(nullptr, 2 * page, MEM_COMMIT, PAGE_READWRITE));
  ASSERT_NE(base, nullptr);
  DWORD old = 0;
  ASSERT_TRUE(VirtualProtect(base + page, page, PAGE_NOACCESS, &old));
  ASSERT_TRUE(VirtualFree(base, page, MEM_RELEASE));

  // Probe both pages before any other allocation can reuse either one.
  const int first = mprotect(base, page, PROT_NONE);
  const int second = mprotect(base + page, page, PROT_NONE);
  EXPECT_EQ(first, -1);
  EXPECT_EQ(second, -1);
}

#ifdef PH_LINUX
TEST(PosixDescriptorTests, ViewLengthWithoutFileSystemStatistics) {
  std::unique_ptr<FILE, int (*)(FILE *)> file(tmpfile(), fclose);
  ASSERT_NE(file, nullptr);
  const int fd = fileno(file.get());
  ASSERT_EQ(ftruncate(fd, 4096), 0);
  struct stat info{};
  ASSERT_EQ(fstat(fd, &info), 0);

  // A preferred I/O size larger than the view need not mean hugetlbfs.
  const auto huge = GetLargePageMinimum();
  info.st_blksize = huge;
  EXPECT_TRUE(PhCanUseViewLength(fd, &info, 0, 4096));
  EXPECT_TRUE(PhCanUseViewLength(fd, &info, 0, huge));

#if defined(SYS_memfd_create) && defined(MFD_HUGETLB) && defined(MFD_HUGE_2MB)
  // No reserved pages are required. The unaligned offset fails before
  // a huge page can be reserved. Model an unaligned EOF from fallocate.
  const int backing = static_cast<int>(
      syscall(SYS_memfd_create, "ph-length", MFD_HUGETLB | MFD_HUGE_2MB));
  if (backing >= 0) {
    EXPECT_FALSE(PhCanUseViewLength(backing, &info, 0, 4096));
    EXPECT_TRUE(PhCanUseViewLength(backing, &info, 0, huge));
    EXPECT_EQ(close(backing), 0);
  }
#endif
}

TEST_F(PosixMappingTests, ReleaseRoundsUpToHugePage) {
  // Probe availability independently so an allocator failure cannot skip
  // the assertion on a machine with a usable 2 MiB hugetlb pool.
  const auto size = GetLargePageMinimum();
  const auto flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB;
  auto probe = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, -1, 0);
  if (probe == MAP_FAILED) {
    GTEST_SKIP() << "No usable 2 MiB huge page (errno " << errno << ")";
  }
  ASSERT_EQ(munmap(probe, size), 0);

  auto base = VirtualAlloc(nullptr, page, MEM_COMMIT | MEM_LARGE_PAGES,
                           PAGE_READWRITE);
  ASSERT_NE(base, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(base) % size, 0u);
  ASSERT_TRUE(VirtualFree(base, page, MEM_RELEASE));

#if defined(SYS_memfd_create) && defined(MFD_HUGETLB) && defined(MFD_HUGE_2MB)
  // A short file view has the same release alignment requirement even
  // though the caller never passed MEM_LARGE_PAGES.
  const int fd = static_cast<int>(
      syscall(SYS_memfd_create, "ph-huge", MFD_HUGETLB | MFD_HUGE_2MB));
  if (fd < 0) {
    GTEST_SKIP() << "hugetlb memfd unavailable (errno " << errno << ")";
  }
  const int result = ftruncate(fd, size);
  const auto handle = fd == 0 ? GetStdHandle(STD_INPUT_HANDLE)
                              : reinterpret_cast<HANDLE>(intptr_t(fd));
  auto view = result == 0 ? MapViewOfFile(handle, FILE_MAP_READ, 0, 0, page)
                          : nullptr;
  EXPECT_EQ(close(fd), 0);
  ASSERT_EQ(result, 0);
  ASSERT_NE(view, nullptr);
  EXPECT_TRUE(UnmapViewOfFile(view));
#endif
}
#endif

TEST_F(PosixMappingTests, OverflowAndReleaseByBase) {
  // Exceed the 16-entry inline load limit in at least one of 128 shards.
  // Remove entries in allocation order to exercise probe chain repair.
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
