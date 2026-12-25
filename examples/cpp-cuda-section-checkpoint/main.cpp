// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint.hpp"
#include <cuda_runtime_api.h>
#include <cstdlib>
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
    explicit File(const std::string &path)
    {
        if (path.empty()) {
            const char *tmp = std::getenv("TMPDIR");
            auto name = std::string(tmp ? tmp : "/tmp") + "/ph-checkpoint.XXXXXX";
            fd = mkostemp(name.data(), O_CLOEXEC | O_DIRECT);
            if (fd >= 0 && unlink(name.c_str()) != 0) {
                close(fd);
                throw std::runtime_error("Cannot unlink test file");
            }
        } else {
            fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_DIRECT | O_CLOEXEC, 0600);
        }
        require(fd >= 0, "Use a new file on a filesystem supporting O_DIRECT");
    }
    ~File() { close(fd); }
};

void rejectChange(Checkpoint &session, int fd, const char *expected)
{
    try {
        session.restore(fd);
    } catch (const std::runtime_error &e) {
        require(std::string(e.what()) == expected, "Wrong validation failure");
        return;
    }
    throw std::runtime_error("Accepted a changed checkpoint");
}

void test(bool random, bool compress)
{
    // Exercise a short last chunk in each integer column.
    Table table(524289, random);
    Checkpoint session(table, compress);
    File file("");
    session.save(file.fd);
    session.restore(file.fd);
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

    if (compress && !random) {
        // Change the version, a raw section, and a compressed block.
        for (size_t offset : {size_t(0), session.extents().front().offset, payload}) {
            alignas(4096) unsigned char page[4096];
            File bad("");
            session.save(bad.fd);
            require(pread(bad.fd, page, sizeof(page), offset) == sizeof(page), "Short read");
            page[offset == 0 ? 8 : 0] ^= 1;
            require(pwrite(bad.fd, page, sizeof(page), offset) == sizeof(page), "Short write");
            rejectChange(session, bad.fd, "Incomplete or changed checkpoint");
        }
        File truncated("");
        session.save(truncated.fd);
        require(ftruncate(truncated.fd, 4096) == 0, "Cannot truncate");
        rejectChange(session, truncated.fd, "Unexpected checkpoint length");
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
