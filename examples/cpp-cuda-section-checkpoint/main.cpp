// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint.hpp"
#include "format.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {

using namespace checkpoint;

void require(bool condition, const char *message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct File {
    int fd;
    explicit File(const std::string &path, bool readOnly = false)
    {
        if (path.empty()) {
            const char *tmp = std::getenv("TMPDIR");
            auto name = std::string(tmp ? tmp : "/tmp") + "/ph-checkpoint.XXXXXX";
            fd = mkostemp(name.data(), O_CLOEXEC | O_DIRECT);
            if (fd >= 0) {
                if (readOnly) {
                    // Exercise a real write failure on an empty regular file.
                    close(fd);
                    fd = open(name.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
                }
                if (unlink(name.c_str()) != 0) {
                    if (fd >= 0) {
                        close(fd);
                    }
                    throw std::runtime_error("Cannot unlink test file");
                }
            }
        } else {
            fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
        }
        require(fd >= 0, "Use a new file on a filesystem supporting O_DIRECT");
    }
    ~File() { close(fd); }
};

template<typename Operation>
void expectFailure(const char *expected, Operation operation)
{
    try {
        operation();
    } catch (const std::runtime_error &e) {
        require(std::string(e.what()) == expected, "Wrong validation failure");
        return;
    }
    throw std::runtime_error("Expected a checkpoint error");
}

// The small self-test index fits in one page. Inspect the serialized
// offsets independently of the in-memory ranges used for restoration.
void checkIndex(int fd, const std::vector<Extent> &extents)
{
    alignas(4096) unsigned char page[4096];
    require(pread(fd, page, sizeof(page), 0) == sizeof(page), "Short index");
    Header header{};
    std::memcpy(&header, page, sizeof(header));
    size_t pos = sizeof(header) + extents.size() * sizeof(Record);
    require(std::memcmp(header.magic, "PHCHECK", 8) == 0 && header.version == 1 &&
            header.sections == extents.size() && header.blockBytes == 65536 &&
            header.indexBytes == sizeof(page) && pos <= sizeof(page) &&
            header.chunks <= (sizeof(page) - pos) / sizeof(Chunk), "Bad header");

    size_t next = sizeof(page);
    size_t first = 0;
    for (size_t i = 0; i < extents.size(); ++i) {
        const auto &e = extents[i];
        Record r{};
        std::memcpy(&r, page + sizeof(header) + i * sizeof(r), sizeof(r));
        require(std::strncmp(r.name, e.name.c_str(), sizeof(r.name)) == 0 &&
                r.offset == next && r.offset == e.offset && r.logical == e.logical &&
                r.stored == e.stored && (r.codec != 0) == e.compressed &&
                r.first == first && r.count <= header.chunks - first, "Bad section");
        size_t remaining = e.logical;
        size_t cursor = next;
        next += e.stored;
        for (size_t j = 0; j < r.count; ++j) {
            Chunk c{};
            std::memcpy(&c, page + pos, sizeof(c));
            pos += sizeof(c);
            require(c.offset == cursor && remaining &&
                    c.logical == std::min<size_t>(header.blockBytes, remaining) &&
                    c.stored && c.stored <= 4194304 &&
                    (e.compressed || c.stored == c.logical), "Bad chunk");
            cursor += c.stored;
            if (e.compressed) {
                cursor = (cursor + 255) & ~size_t(255);
            }
            remaining -= c.logical;
        }
        require(!remaining && cursor <= next && next - cursor < 4096, "Bad extent");
        first += r.count;
    }
    require(first == header.chunks && next == header.fileBytes &&
            lseek(fd, 0, SEEK_END) == off_t(next), "Bad index totals");
}

void test(bool random, bool compress)
{
    // Exercise a short last chunk in each integer column.
    Table table(524289, random);
    Checkpoint session(table, compress);
    File file("");
    session.save(file.fd);
    session.restore(file.fd);
    checkIndex(file.fd, session.extents());
    const auto &out = session.restore(file.fd);
    require(out.size() == table.sections().size(), "Missing section");
    for (size_t i = 0; i < out.size(); ++i) {
        const auto &input = table.sections()[i];
        require(out[i].name == input.name && out[i].bytes == input.bytes &&
                out[i].width == input.width && out[i].data != input.data,
                "Invalid restore destination");
    }

    size_t payload = 0;
    bool rows = false, keys = false;
    for (const auto &e : session.extents()) {
        require(e.offset % 4096 == 0 && e.stored % 4096 == 0, "Unaligned data");
        if (e.compressed) {
            require(compress && e.logical * 100 >= e.stored * 115, "Ratio gate failed");
            require(e.name != "desc" && e.name != "pilots", "Expected raw bytes");
            payload = e.offset;
            rows |= e.name == "rows";
            keys |= e.name == "ordered";
        }
    }
    require(rows == compress && keys == (compress && !random), "Unexpected dispatch");

    if (!compress) {
        // Reject a nonempty file before starting a new save. The last
        // image remains available until a save actually begins.
        expectFailure("Expected an empty O_DIRECT file", [&] { session.save(file.fd); });
        session.restore(file.fd);

        File readOnly("", true);
        expectFailure("Checkpoint write failed", [&] { session.save(readOnly.fd); });
        File fresh("");
        expectFailure("Discard the failed session", [&] { session.save(fresh.fd); });
        expectFailure("No completed save", [&] { session.restore(file.fd); });
    }

    if (compress && !random) {
        // Change the version, a raw section, and a compressed block.
        for (size_t offset : {size_t(0), session.extents().front().offset, payload}) {
            alignas(4096) unsigned char page[4096];
            File bad("");
            session.save(bad.fd);
            require(pread(bad.fd, page, sizeof(page), offset) == sizeof(page), "Short read");
            page[offset == 0 ? 8 : 0] ^= 1;
            require(pwrite(bad.fd, page, sizeof(page), offset) == sizeof(page), "Short write");
            expectFailure("Incomplete or changed checkpoint", [&] {
                session.restore(bad.fd);
            });
        }
        File truncated("");
        session.save(truncated.fd);
        require(ftruncate(truncated.fd, 4096) == 0, "Cannot truncate");
        expectFailure("Unexpected checkpoint length", [&] {
            session.restore(truncated.fd);
        });
    }
}

} // namespace

int main(int argc, char **argv)
try {
    bool selfTest = argc == 2 && std::string(argv[1]) == "--self-test";
    int devices = 0;
    auto status = cudaGetDeviceCount(&devices);
    if (selfTest && (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
                     (status == cudaSuccess && devices == 0))) {
        return 77;
    }
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    require(devices > 0, "CUDA device required");
    int device = 0, pools = 0;
    status = cudaGetDevice(&device);
    if (status == cudaSuccess) {
        status = cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, device);
    }
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
    if (selfTest && !pools) {
        return 77;
    }
    require(pools, "CompactPilot requires CUDA memory pool support");
    if (selfTest) {
        test(false, true);
        test(true, true);
        test(false, false);
        return 0;
    }

    bool compress = true, random = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        std::string arg(argv[i]);
        if (arg == "--raw") {
            compress = false;
        } else if (arg == "--random") {
            random = true;
        } else if (!arg.empty() && arg[0] != '-') {
            paths.push_back(arg);
        } else {
            throw std::runtime_error("Expected FILE... [--raw] [--random]");
        }
    }
    require(!paths.empty(), "Expected FILE... [--raw] [--random]");
    Table table(4194304, random);
    Checkpoint session(table, compress);
    for (const auto &path : paths) {
        File file(path);
        try {
            session.save(file.fd);
            session.restore(file.fd);
        } catch (...) {
            unlink(path.c_str());
            throw;
        }
        std::cout << path << "\nsection codec logical offset stored\n";
        for (const auto &e : session.extents()) {
            std::cout << e.name << (e.compressed ? " bitcomp " : " raw ") << e.logical
                      << ' ' << e.offset << ' ' << e.stored << '\n';
        }
        std::cout << "All restored bytes verified\n";
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
