// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "checkpoint.hpp"
#include "format.hpp"
#include "kernels.cuh"
#include <PerfectHash/PerfectHashCudaDecompression.h>
#include <nvcomp.h>
#include <nvcomp/bitcomp.h>
#include <nvcomp/version.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

#if NVCOMP_VER_MAJOR != 5 || NVCOMP_VER_MINOR < 3
#error Use nvCOMP 5.3 or later 5.x headers
#endif

namespace checkpoint {
namespace {

using Byte = unsigned char;
constexpr size_t page = 4096;
constexpr size_t block = 65536;
constexpr size_t request = 4 * 1024 * 1024;

constexpr size_t rounded(size_t n, size_t unit = page)
{
    return (n + unit - 1) & ~(unit - 1);
}

constexpr size_t retainedBytes(size_t logical, size_t packed)
{
    const size_t stored = rounded(packed);
    return stored * 115 <= logical * 100 ? stored : 0;
}

// Keep equality. Reject an otherwise good ratio lost to sector padding.
static_assert(retainedBytes(115 * page, 100 * page) == 100 * page);
static_assert(retainedBytes(115 * page + 512, 100 * page + 256) == 0);

void require(bool ok, const char *message)
{
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void check(cudaError_t status)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

void check(nvcompStatus_t status)
{
    require(status == nvcompSuccess, "nvCOMP encode failed");
}

void check(PH_CUDA_DECOMPRESSION_STATUS status)
{
    if (status == PhCudaDecompressionUnsupported) {
        throw std::runtime_error("Bitcomp unavailable. Check the SDK or use --raw.");
    }
    require(status == PhCudaDecompressionSuccess, "Device restore failed");
}

template<typename T, bool pinned = false>
class Buffer {
    void *base = nullptr;
public:
    T *data = nullptr;

    explicit Buffer(size_t count)
    {
        if (pinned) {
            check(cudaMallocHost(&base, count * sizeof(T) + page - 1));
            data = reinterpret_cast<T *>(rounded(reinterpret_cast<uintptr_t>(base)));
        } else {
            check(cudaMalloc(&base, count * sizeof(T)));
            data = static_cast<T *>(base);
        }
    }

    ~Buffer() { pinned ? cudaFreeHost(base) : cudaFree(base); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};

bool lowEntropy(const Byte *sample)
{
    std::array<unsigned, 256> histogram{};
    for (size_t i = 0; i < block; ++i) {
        ++histogram[sample[i]];
    }
    double entropy = 0;
    for (unsigned count : histogram) {
        if (count) {
            double p = double(count) / block;
            entropy -= p * std::log2(p);
        }
    }
    return entropy < 7.5;
}

struct Encoder {
    nvcompBatchedBitcompCompressOpts_t options = nvcompBatchedBitcompCompressDefaultOpts;
    size_t count, bound, stride, tempBytes = 0;
    Buffer<const void *> inputs;
    Buffer<void *> outputs;
    Buffer<size_t> sizes, lengths, offsets;
    Buffer<nvcompStatus_t> statuses;
    Buffer<size_t, true> actual, starts;
    Buffer<nvcompStatus_t, true> results;
    std::unique_ptr<Buffer<Byte>> slots, temp;
    Buffer<Byte> packed;
    std::vector<PH_CUDA_DECOMPRESSION_CHUNK> chunks;

    explicit Encoder(const Section &s)
        : count(rounded(s.bytes, block) / block), inputs(count), outputs(count),
          sizes(count), lengths(count), offsets(count + 1), statuses(count),
          actual(count), starts(count + 1), results(count), packed(rounded(s.bytes)),
          chunks(count)
    {
        options.data_type = s.width == 4 ? NVCOMP_TYPE_UINT : NVCOMP_TYPE_ULONGLONG;
        nvcompAlignmentRequirements_t align{};
        check(nvcompBatchedBitcompCompressGetRequiredAlignments(options, &align));
        require(align.input && page % align.input == 0 &&
                align.output && 256 % align.output == 0 &&
                align.temp && 256 % align.temp == 0, "Unsupported encoder alignment");
        check(nvcompBatchedBitcompCompressGetMaxOutputChunkSize(block, options, &bound));
        require(bound && bound <= request, "Unsupported chunk limit");
        stride = rounded(bound, 256);
        slots = std::make_unique<Buffer<Byte>>(count * stride);
        check(nvcompBatchedBitcompCompressGetTempSizeAsync(
            count, block, options, &tempBytes, s.bytes));
        if (tempBytes) {
            temp = std::make_unique<Buffer<Byte>>(tempBytes);
        }

        std::vector<const void *> src(count);
        std::vector<void *> dst(count);
        std::vector<size_t> bytes(count);
        for (size_t i = 0; i < count; ++i) {
            src[i] = s.data + i * block;
            dst[i] = slots->data + i * stride;
            bytes[i] = std::min(block, s.bytes - i * block);
            chunks[i].DecodedBytes = bytes[i];
        }
        check(cudaMemcpy(inputs.data, src.data(), count * sizeof(void *), cudaMemcpyHostToDevice));
        check(cudaMemcpy(outputs.data, dst.data(), count * sizeof(void *), cudaMemcpyHostToDevice));
        check(cudaMemcpy(sizes.data, bytes.data(), count * sizeof(size_t), cudaMemcpyHostToDevice));
    }

    void start(cudaStream_t stream)
    {
        check(nvcompBatchedBitcompCompressAsync(
            inputs.data, sizes.data, block, count, temp ? temp->data : nullptr,
            tempBytes, outputs.data, lengths.data, options, statuses.data, stream));
        check(cudaMemcpyAsync(actual.data, lengths.data, count * sizeof(size_t),
                              cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(results.data, statuses.data, count * sizeof(nvcompStatus_t),
                              cudaMemcpyDeviceToHost, stream));
    }

    // Discard the attempt if the final sector-padded size fails the ratio gate.
    size_t finish(size_t logical, cudaStream_t stream)
    {
        check(cudaStreamSynchronize(stream));
        size_t bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            check(results.data[i]);
            size_t n = actual.data[i];
            require(n && n <= bound, "Invalid compressed length");
            starts.data[i] = bytes;
            chunks[i].Offset = bytes;
            chunks[i].CompressedBytes = n;
            bytes += rounded(n, 256);
        }
        bytes = retainedBytes(logical, bytes);
        if (!bytes) {
            return 0;
        }
        starts.data[count] = bytes;
        check(cudaMemcpyAsync(offsets.data, starts.data, (count + 1) * sizeof(size_t),
                              cudaMemcpyHostToDevice, stream));
        pack(slots->data, stride, lengths.data, offsets.data, count, packed.data, stream);
        check(cudaGetLastError());
        return bytes;
    }
};

struct Lane {
    const Section &input;
    Buffer<Byte, true> saved, read;
    Buffer<Byte> restored;
    Buffer<unsigned> mismatch{1};
    std::unique_ptr<Encoder> encoder;
    cudaStream_t stream = nullptr;
    bool attempted = false;

    Lane(const Section &s, bool enable)
        : input(s), saved(rounded(s.bytes)), read(rounded(s.bytes)),
          restored(rounded(s.bytes))
    {
        // Descriptor and pilots are byte arrays. Only try integer columns.
        if (enable && s.width != 1 && s.bytes >= block) {
            encoder = std::make_unique<Encoder>(s);
        }
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~Lane()
    {
        // An exception can leave copies pending on other lanes. Follow
        // the decoder's bounded drain policy before releasing any buffers.
        if (cudaStreamSynchronize(stream) != cudaSuccess &&
            cudaStreamQuery(stream) != cudaSuccess &&
            cudaStreamSynchronize(stream) != cudaSuccess &&
            cudaStreamQuery(stream) != cudaSuccess) {
            std::fputs("Cannot drain checkpoint stream\n", stderr);
            std::_Exit(EXIT_FAILURE);
        }
        cudaStreamDestroy(stream);
    }

    void download(const Byte *source, size_t bytes)
    {
        check(cudaMemcpyAsync(saved.data, source, bytes, cudaMemcpyDeviceToHost, stream));
    }

    void encode()
    {
        if (encoder) {
            check(cudaStreamSynchronize(stream));
            attempted = lowEntropy(saved.data);
            if (attempted) {
                encoder->start(stream);
            }
        }
    }

    void stage(Extent &e)
    {
        size_t bytes = attempted ? encoder->finish(input.bytes, stream) : 0;
        e.compressed = bytes != 0;
        e.stored = bytes ? bytes : rounded(input.bytes);
        download(bytes ? encoder->packed.data : input.data, e.stored);
    }

    void restore(const Extent &e)
    {
        check(cudaMemsetAsync(restored.data, 0xa5, input.bytes, stream));
        auto target = e.compressed ? encoder->packed.data : restored.data;
        check(cudaMemcpyAsync(target, read.data, e.stored, cudaMemcpyHostToDevice, stream));
        if (e.compressed) {
            // Bind this exact, verified image. A subsequent save can change
            // chunk boundaries, so do not carry plans across checkpoints.
            PPH_CUDA_DECOMPRESSION_PLAN plan = nullptr;
            check(PhCudaCreateDecompressionPlan(
                PhCudaNvcomp, PhCudaBitcomp, encoder->chunks.data(), encoder->count,
                target, e.stored, restored.data, e.logical, stream, &plan));
            auto result = PhCudaSubmitDecompression(plan);
            if (result == PhCudaDecompressionSuccess) {
                result = PhCudaFinishDecompression(plan);
            }
            auto cleanup = PhCudaDestroyDecompressionPlan(&plan);
            if (plan) {
                // A failed drain forbids freeing the buffers or stream.
                std::fputs("Cannot drain CUDA decoder\n", stderr);
                std::_Exit(EXIT_FAILURE);
            }
            check(cleanup);
            check(result);
        }

        check(cudaMemsetAsync(mismatch.data, 0, sizeof(unsigned), stream));
        compare(input.data, restored.data, input.bytes, mismatch.data, stream);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        unsigned failed;
        check(cudaMemcpy(&failed, mismatch.data, sizeof(failed), cudaMemcpyDeviceToHost));
        require(!failed, "Restored section differs");
    }
};

struct Transfer {
    Byte *saved;
    Byte *read;
    size_t offset;
    size_t bytes;
};

size_t chunkCount(size_t bytes)
{
    return rounded(bytes, block) / block;
}

} // namespace

struct Checkpoint::Impl {
    std::vector<std::unique_ptr<Lane>> lanes;
    std::vector<Extent> extents;
    std::vector<Section> output;
    std::vector<Transfer> transfers;
    size_t indexBytes = 0;
    size_t fileBytes = 0;
    std::unique_ptr<Buffer<Byte, true>> index, readIndex;
    enum class State { Empty, Saved, Failed };
    State state = State::Empty;

    Impl(const Table &table, bool compress)
    {
        if (compress) {
            nvcompProperties_t props{};
            check(nvcompGetProperties(&props));
            require(props.version == NVCOMP_VER &&
                    props.cudart_version / 1000 == CUDART_VERSION / 1000,
                    "Incompatible nvCOMP library");
        }
        size_t bytes = sizeof(Header);
        for (const auto &s : table.sections()) {
            lanes.emplace_back(std::make_unique<Lane>(s, compress));
            output.push_back({s.name, lanes.back()->restored.data, s.bytes, s.width});
            extents.push_back({s.name, s.bytes, 0, 0, false});
            bytes += sizeof(Record) + chunkCount(s.bytes) * sizeof(Chunk);
        }
        indexBytes = rounded(bytes);
        index = std::make_unique<Buffer<Byte, true>>(indexBytes);
        readIndex = std::make_unique<Buffer<Byte, true>>(indexBytes);
        check(cudaDeviceSynchronize());
    }

    void buildIndex()
    {
        transfers.clear();
        auto *base = index->data;
        std::memset(base, 0, indexBytes);
        Header header{};
        std::memcpy(header.magic, "PHCHECK", 8);
        header.version = 1;
        header.nvcompVersion = NVCOMP_VER;
        header.algorithm = nvcompBatchedBitcompCompressDefaultOpts.algorithm;
        header.blockBytes = block;
        header.indexBytes = indexBytes;
        header.sections = lanes.size();
        auto *records = base + sizeof(header);
        auto *chunks = records + lanes.size() * sizeof(Record);
        fileBytes = indexBytes;
        for (size_t i = 0; i < lanes.size(); ++i) {
            auto &lane = *lanes[i];
            auto &e = extents[i];
            e.offset = fileBytes;
            Record record{};
            require(e.name.size() < sizeof(record.name), "Section name too long");
            std::memcpy(record.name, e.name.data(), e.name.size());
            record.offset = e.offset;
            record.logical = e.logical;
            record.stored = e.stored;
            record.width = lane.input.width;
            if (e.compressed) {
                record.codec = PhCudaBitcomp;
                record.type = lane.encoder->options.data_type;
            }
            record.first = header.chunks;
            record.count = chunkCount(e.logical);
            std::memcpy(records + i * sizeof(record), &record, sizeof(record));
            for (size_t j = 0; j < record.count; ++j) {
                Chunk chunk{};
                chunk.logical = std::min(block, e.logical - j * block);
                chunk.offset = e.offset + j * block;
                chunk.stored = chunk.logical;
                if (e.compressed) {
                    auto &part = lane.encoder->chunks[j];
                    chunk.offset = e.offset + part.Offset;
                    chunk.stored = part.CompressedBytes;
                }
                std::memcpy(chunks + header.chunks++ * sizeof(chunk), &chunk, sizeof(chunk));
            }
            for (size_t j = 0; j < e.stored; j += request) {
                transfers.push_back({lane.saved.data + j, lane.read.data + j,
                                     e.offset + j, std::min(request, e.stored - j)});
            }
            fileBytes += e.stored;
        }
        header.fileBytes = fileBytes;
        std::memcpy(base, &header, sizeof(header));
        transfers.push_back({base, readIndex->data, 0, indexBytes});
    }

    void transfer(int fd, bool writing)
    {
        int failed = 0;
        #pragma omp parallel for num_threads(8) schedule(dynamic, 1) reduction(|:failed)
        for (size_t i = 0; i < transfers.size(); ++i) {
            const auto &t = transfers[i];
            if (writing) {
                failed |= pwrite(fd, t.saved, t.bytes, t.offset) != ssize_t(t.bytes);
            } else {
                // Trust only the producer's retained layout and exact bytes.
                // Never let metadata read from storage select a decode range.
                failed |= pread(fd, t.read, t.bytes, t.offset) != ssize_t(t.bytes) ||
                          std::memcmp(t.saved, t.read, t.bytes) != 0;
            }
        }
        require(!failed, writing ? "Checkpoint write failed" : "Incomplete or changed checkpoint");
    }
};

Checkpoint::Checkpoint(const Table &table, bool compress)
    : impl(std::make_unique<Impl>(table, compress))
{
}

Checkpoint::~Checkpoint() = default;

const std::vector<Extent> &Checkpoint::extents() const
{
    return impl->extents;
}

void Checkpoint::save(int fd)
{
    auto &s = *impl;
    require(s.state != Impl::State::Failed, "Discard the failed session");
    struct stat st{};
    int flags = fcntl(fd, F_GETFL);
    require(flags >= 0 && (flags & O_DIRECT) && !(flags & O_APPEND) &&
            fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && !st.st_size,
            "Expected an empty O_DIRECT file");
    s.state = Impl::State::Failed;
    for (auto &lane : s.lanes) {
        if (lane->encoder) {
            lane->download(lane->input.data, block);
        }
    }
    for (auto &lane : s.lanes) {
        lane->encode();
    }
    for (size_t i = 0; i < s.lanes.size(); ++i) {
        s.lanes[i]->stage(s.extents[i]);
    }
    s.buildIndex();
    for (auto &lane : s.lanes) {
        check(cudaStreamSynchronize(lane->stream));
    }
    s.transfer(fd, true);
    require(fdatasync(fd) == 0, "Cannot synchronize checkpoint");
    s.state = Impl::State::Saved;
}

const std::vector<Section> &Checkpoint::restore(int fd)
{
    auto &s = *impl;
    require(s.state == Impl::State::Saved, "No completed save");
    s.state = Impl::State::Empty;
    struct stat st{};
    require(fstat(fd, &st) == 0 && st.st_size == off_t(s.fileBytes),
            "Unexpected checkpoint length");
    s.transfer(fd, false);
    // If CUDA fails, a transfer may still be using the pinned buffers.
    // Allow only destruction, which drains the streams before release.
    s.state = Impl::State::Failed;
    for (size_t i = 0; i < s.lanes.size(); ++i) {
        s.lanes[i]->restore(s.extents[i]);
    }
    s.state = Impl::State::Saved;
    return s.output;
}

} // namespace checkpoint
