// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
#include "gpu.hpp"
#include "restore.hpp"
#include "wordpiece.hpp"
#ifdef BPE_CHM
#include "ordered.cuh"
#endif
#include <PerfectHash/PerfectHashCudaDeviceView.cuh>
#include <chrono>
#include <cuda.h>
#ifdef BPE_CUCO
#include <cuco/static_map.cuh>
#endif

namespace bpe {
namespace {

using Ref = perfecthash::cuda::static_mphf_ref<Key>;
using perfecthash::cuda::staging;
constexpr Id threads = 128;

void cuda_check(cudaError_t result)
{
    if (result != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(result));
    }
}

// Capture after the first allocation initializes the CUDA runtime.
// A device ordinal alone does not distinguish two contexts on one GPU.
struct UploadContext {
    CUcontext owner = nullptr;

    UploadContext()
    {
        if (cuCtxGetCurrent(&owner) != CUDA_SUCCESS || !owner) {
            throw std::runtime_error("no CUDA context after upload");
        }
    }
};

// An unbound worker can borrow the upload context for a single call,
// including a caller-created context or a nondefault GPU. Never replace
// a different current context. Pop only after all batch buffers are freed.
class ScopedContext {
    CUcontext borrowed = nullptr;

public:
    explicit ScopedContext(const UploadContext &upload)
    {
        CUcontext current = nullptr;
        if (cuCtxGetCurrent(&current) != CUDA_SUCCESS) {
            throw std::runtime_error("cannot query CUDA context");
        }
        if (!current) {
            if (!borrow(upload.owner, cuCtxPushCurrent, cuCtxPopCurrent,
                        cuCtxGetCurrent, cuCtxSetCurrent)) {
                throw std::runtime_error("cannot bind upload context");
            }
            borrowed = upload.owner;
        } else if (current != upload.owner) {
            throw std::runtime_error("CUDA context changed after model upload");
        }
    }

    ScopedContext(const ScopedContext &) = delete;
    ScopedContext &operator=(const ScopedContext &) = delete;
    bool release() noexcept
    {
        CUcontext owner = borrowed;
        borrowed = nullptr;
        return !owner || restore(owner, cuCtxPopCurrent, cuCtxGetCurrent,
                                 cuCtxSetCurrent);
    }

    void close()
    {
        if (!release()) {
            throw std::runtime_error("failed to pop borrowed CUDA context");
        }
    }

    // During exception unwinding keep the original error.
    ~ScopedContext() { release(); }
};

template<class T>
struct Buffer {
    T *data = nullptr;
    size_t size;

    explicit Buffer(size_t count, const T *source = nullptr)
        : size(count * sizeof(T))
    {
        cuda_check(cudaMalloc(&data, size));
        if (source) {
            const auto status = cudaMemcpy(data, source, size, cudaMemcpyHostToDevice);
            if (status != cudaSuccess) {
                cudaFree(data);
                cuda_check(status);
            }
        }
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { cudaFree(data); }
};

struct Pilot {
    Buffer<uint8_t> table;
    Ref ref{};

    explicit Pilot(const Index &index)
        : table(index.descriptor.TableDataSizeInBytes)
    {
        void *raw = nullptr;
        size_t size = 0;
        check(PhOnlineJitGetCudaTableData(index.table.get(), &raw, &size,
                                         nullptr, nullptr));
        const std::unique_ptr<void, decltype(&PhOnlineJitFreeCudaTableData)>
            snapshot(raw, PhOnlineJitFreeCudaTableData);
        if (size != table.size || !Ref::make(ref, index.descriptor, table.data)) {
            throw std::runtime_error("invalid CompactPilot descriptor");
        }
        cuda_check(cudaMemcpy(table.data, raw, size, cudaMemcpyHostToDevice));
    }
};

__global__ void prefix(Batch b, Ref index, const Piece *pieces, const char *pool,
                       Id longest, Id unknown)
{
    const Id i = blockIdx.x * (threads / 32) + threadIdx.x / 32;
    if (i >= b.size) {
        return;
    }
    const Id lane = threadIdx.x % 32;
    const Id start = b.offsets[i], size = b.offsets[i + 1] - start;
    const char *text = b.text + start;
    // The host already applied the code-point cutoff. A zero span
    // has no backing output space and is expanded to [UNK] on the host.
    Id count = 0, pos = 0;
    while (pos < size) {
        const Id marker = pos ? 2 : 0;
        Id best = 0;
        for (Id bound = min(longest, size - pos); bound; bound -= min(32u, bound)) {
            const Id n = lane < bound ? bound - lane : 0;
            Id token = miss;
            if (n && (n + pos == size || (text[pos + n] & 0xc0) != 0x80)) {
                Key hash = marker ? digest("##", 2) : 14695981039346656037ULL;
                for (Id j = 0; j < n; ++j) {
                    hash = (hash ^ static_cast<unsigned char>(text[pos + j])) *
                           1099511628211ULL;
                }
                const Id slot = index.lookup(hash);
                if (slot < index.Count) {
                    const Piece p = pieces[slot];
                    if (p.length == n + marker) {
                        const char *s = pool + p.offset;
                        bool same = !marker || (s[0] == '#' && s[1] == '#');
                        for (Id j = 0; same && j < n; ++j) {
                            same = s[marker + j] == text[pos + j];
                        }
                        if (same) {
                            token = Id(p.ids);
                        }
                    }
                }
            }
            const Id matches = __ballot_sync(0xffffffffu, token != miss);
            if (matches) {
                const Id winner = __ffs(matches) - 1;
                best = bound - winner;
                const Id value = __shfl_sync(0xffffffffu, token, winner);
                if (lane == 0) {
                    b.output[start + count] = value;
                }
                break;
            }
        }
        if (!best) {
            break;
        }
        ++count;
        pos += best;
    }
    if (lane == 0) {
        if (pos != size) {
            b.output[start] = unknown;
            count = 1;
        }
        b.counts[i] = count;
    }
}

struct PrefixGpu final : PrefixDevice {
    Pilot index;
    Buffer<Piece> pieces;
    Buffer<char> pool;
    Id longest, unknown;
    UploadContext context;
    explicit PrefixGpu(const Dictionary &d)
        : index(d.index), pieces(d.pieces.size(), d.pieces.data()),
          pool(d.pool.size(), d.pool.data()), longest(d.longest), unknown(d.unknown)
    {
        cudaFuncAttributes attrs{};
        cuda_check(cudaFuncGetAttributes(&attrs, prefix));
    }

    std::vector<Id> encode(const std::string &text,
                           const std::vector<Id> &ends) override
    {
        ScopedContext scope(context);
        auto result = encode_bound(text, ends);
        scope.close();
        return result;
    }

    std::vector<Id> encode_bound(const std::string &text,
                                 const std::vector<Id> &ends)
    {
        const Id count = Id(ends.size() - 1);
        if (text.empty()) {
            return std::vector<Id>(count, unknown);
        }
        Buffer<char> data(text.size(), text.data());
        Buffer<Id> offsets(ends.size(), ends.data()), out(text.size()), counts(count);
        const Batch batch{data.data, offsets.data, count, out.data, counts.data};
        cuda_check(cudaMemset(out.data, 0, out.size));
        prefix<<<(count + 3) / 4, threads>>>(batch, index.ref, pieces.data,
                                             pool.data, longest, unknown);
        cuda_check(cudaGetLastError());
        std::vector<Id> output(text.size()), lengths(count), flat;
        cuda_check(cudaMemcpy(output.data(), out.data, out.size, cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(lengths.data(), counts.data, counts.size,
                              cudaMemcpyDeviceToHost));
        for (Id i = 0; i < count; ++i) {
            if (ends[i] == ends[i + 1]) {
                flat.push_back(unknown);
                continue;
            }
            if (lengths[i] == 0 || lengths[i] > ends[i + 1] - ends[i]) {
                throw std::runtime_error("invalid WordPiece output length");
            }
            const auto *p = output.data() + ends[i];
            flat.insert(flat.end(), p, p + lengths[i]);
        }
        return flat;
    }
};

__global__ void resolve(Batch b, Ref words, const Piece *pieces,
                        const char *pool, const Id *bytes)
{
    const Id i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.size) {
        return;
    }
    const Id start = b.offsets[i], n = b.offsets[i + 1] - start;
    const char *text = b.text + start;
    Id count = 0;
    if (n == 1) {
        b.output[start] = bytes[static_cast<unsigned char>(*text)];
        count = 1;
    } else if (n <= 512) {
        const Id slot = words.lookup(digest(text, n));
        if (slot < words.Count) {
            count = pieces[slot].unpack(pool, text, n, b.output + start);
        }
        if (!count && n <= 32) {
            b.queue[atomicAdd(b.queued, 1u)] = i;
        }
    }
    b.counts[i] = count;
}

template<class View>
struct Packed {
    View view;
    const Key *rules;

    __device__ Id operator()(Key key) const
    {
        const Id slot = view.lookup(key);
        return slot < view.Count ? verify(rules[slot], key) : miss;
    }
};

// Each warp handles an entire short piece. A live lane holds a token and
// its original byte position. The live mask encodes the links. Dead lanes
// still execute every collective with the full warp mask.
template<class Lookup>
__device__ void consume(Batch b, const Id *bytes, Lookup lookup)
{
    constexpr Id full = 0xffffffffu;
    const Id lane = threadIdx.x % 32, bit = 1u << lane;
    const Id step = gridDim.x * (threads / 32);
    for (Id q = blockIdx.x * (threads / 32) + threadIdx.x / 32;
         q < *b.queued; q += step) {
        const Id i = b.queue[q];
        const Id start = b.offsets[i], n = b.offsets[i + 1] - start;
        Id live = __ballot_sync(full, lane < n);
        Id token = lane < n ?
            bytes[static_cast<unsigned char>(b.text[start + lane])] : miss;
        for (;;) {
            const Id after = live & ~(bit | (bit - 1));
            const Id next = after ? __ffs(after) - 1 : lane;
            const Id right = __shfl_sync(full, token, next);
            Id rank = (live & bit) && after ? lookup(pair_key(token, right)) : miss;
            Id best = rank;
#pragma unroll
            for (int delta = 16; delta; delta >>= 1) {
                best = min(best, __shfl_xor_sync(full, best, delta));
            }
            if (best == miss) {
                break;
            }
            const Id winner = __ffs(__ballot_sync(full, best == rank)) - 1;
            const Id removed = __shfl_sync(full, next, winner);
            if (lane == winner) {
                token = best;
            }
            live &= ~(1u << removed);
        }
        if (live & bit) {
            b.output[start + __popc(live & (bit - 1))] = token;
        }
        if (lane == 0) {
            b.counts[i] = __popc(live);
        }
    }
}

template<bool Shared>
__global__ void merge_pilot(Batch b, const Id *bytes, Ref ref, const Key *rules)
{
    if constexpr (Shared) {
        // The preceding resolver kernel finalized the queue. The entire
        // block can skip staging before the first shared-memory barrier.
        if (blockIdx.x * (threads / 32) >= *b.queued) {
            return;
        }
        extern __shared__ uint32_t buffer[];
        if (ref.load_to_smem<staging::pilots>(
                buffer, ref.shared_bytes<staging::pilots>())) {
            auto view = ref.make_smem_view<staging::pilots>(buffer);
            consume(b, bytes, Packed<decltype(view)>{view, rules});
        }
    } else {
        consume(b, bytes, Packed<Ref>{ref, rules});
    }
}

#ifdef BPE_CUCO
using Map = cuco::static_map<Key, Id, cuco::extent<size_t>,
    cuda::thread_scope_device, cuda::std::equal_to<Key>,
    cuco::linear_probing<1, cuco::default_hash_function<Key>>>;
template<class View>
struct Find {
    View view;
    __device__ Id operator()(Key key) const
    {
        auto it = view.find(key);
        return it == view.end() ? miss : it->second;
    }
};

template<class View>
__global__ void merge_map(Batch b, const Id *bytes, View view)
{
    consume(b, bytes, Find<View>{view});
}
#endif

#ifdef BPE_CHM
__global__ void merge_ordered(Batch b, const Id *bytes, Ordered ordered)
{
    consume(b, bytes, ordered);
}
#endif

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

class Gpu final : public Device {
    Pilot words;
    Buffer<Piece> pieces;
    Buffer<char> pool;
    Buffer<Id> bytes;
    std::unique_ptr<Pilot> pairs;
    std::unique_ptr<Buffer<Key>> rules;
#ifdef BPE_CUCO
    std::unique_ptr<Map> map;
#endif
#ifdef BPE_CHM
    Ordered ordered;
    std::unique_ptr<Buffer<Id>> vertices;
#endif
    int blocks;
    UploadContext context;

    void launch(Batch b)
    {
        cuda_check(cudaMemsetAsync(b.queued, 0, sizeof(Id)));
        resolve<<<(b.size + threads - 1) / threads, threads>>>(
            b, words.ref, pieces.data, pool.data, bytes.data);
        cuda_check(cudaGetLastError());
#ifdef BPE_CUCO
        if (map) {
            merge_map<<<blocks, threads>>>(b, bytes.data, map->ref(cuco::find));
        } else
#endif
#ifdef BPE_CHM
        if (vertices) {
            merge_ordered<<<blocks, threads>>>(b, bytes.data, ordered);
        } else
#endif
        if (shared) {
            merge_pilot<true><<<blocks, threads, shared>>>(
                b, bytes.data, pairs->ref, rules->data);
        } else {
            merge_pilot<false><<<blocks, threads>>>(
                b, bytes.data, pairs->ref, rules->data);
        }
        cuda_check(cudaGetLastError());
    }

public:
    Gpu(const std::string &mode, const Index &w, const Index &p,
        const std::vector<Piece> &entries, const std::vector<char> &strings,
        const std::array<Id, 256> &alphabet, const std::vector<Key> &packed)
        : words(w), pieces(entries.size(), entries.data()),
          pool(strings.size(), strings.data()), bytes(256, alphabet.data())
    {
        // Charge first-use kernel resolution to preparation for every
        // mode, even when the runtime uses lazy loading.
        cudaFuncAttributes attrs{};
        cuda_check(cudaFuncGetAttributes(&attrs, resolve));
        int ordinal;
        cuda_check(cudaGetDevice(&ordinal));
        cuda_check(cudaDeviceGetAttribute(&blocks, cudaDevAttrMultiProcessorCount,
                                          ordinal));
        storage = words.table.size + pieces.size + pool.size + bytes.size;
#ifdef BPE_CUCO
        if (mode == "cuco") {
            using Pair = cuco::pair<Key, Id>;
            std::vector<Pair> input;
            for (Key rule : packed) {
                input.emplace_back(rule & key_mask, Id(rule >> 36));
            }
            Buffer<Pair> items(input.size(), input.data());
            map = std::make_unique<Map>(input.size() * 2, cuco::empty_key<Key>{~Key{0}},
                                        cuco::empty_value<Id>{miss});
            map->insert(items.data, items.data + input.size());
            if (map->size() != input.size()) {
                throw std::runtime_error("incomplete cuco build");
            }
            using View = decltype(map->ref(cuco::find));
            cuda_check(cudaFuncGetAttributes(&attrs, merge_map<View>));
            storage += map->capacity() * sizeof(Pair);
            return;
        }
#endif
#ifdef BPE_CHM
        if (mode == "ordered") {
            cuda_check(cudaFuncGetAttributes(&attrs, merge_ordered));
            auto keys = packed;
            auto graph = ordered.build(keys, ordinal);
            vertices = std::make_unique<Buffer<Id>>(graph.size(), graph.data());
            rules = std::make_unique<Buffer<Key>>(keys.size(), keys.data());
            ordered.keys = rules->data;
            ordered.vertices = vertices->data;
            storage += vertices->size + rules->size;
            return;
        }
#endif
        pairs = std::make_unique<Pilot>(p);
        rules = std::make_unique<Buffer<Key>>(packed.size(), packed.data());
        storage += pairs->table.size + rules->size;
        if (mode == "shared") {
            shared = pairs->ref.shared_bytes<staging::pilots>();
            int cap = 0;
            cuda_check(cudaDeviceGetAttribute(
                &cap, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal));
            // This attribute belongs to the kernel, shared across models.
            cuda_check(cudaFuncGetAttributes(&attrs, merge_pilot<true>));
            cap -= int(attrs.sharedSizeBytes);
            if (cap < 0 || shared > size_t(cap)) {
                throw std::runtime_error("pilot exceeds shared memory limit");
            }
            cuda_check(cudaFuncSetAttribute(merge_pilot<true>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, cap));
        } else if (mode == "global") {
            cuda_check(cudaFuncGetAttributes(&attrs, merge_pilot<false>));
        } else {
            throw std::invalid_argument("unsupported GPU mode");
        }
    }

    GpuResult run(const char *text, const Id *offsets, Id count, Id repeats) override
    {
        ScopedContext scope(context);
        auto result = run_bound(text, offsets, count, repeats);
        scope.close();
        return result;
    }

    GpuResult run_bound(const char *text, const Id *offsets,
                        Id count, Id repeats)
    {
        const Id size = offsets[count];
        Buffer<char> data(size);
        Buffer<Id> ends(count + 1), out(size), lengths(count), queue(count), total(1);
        const Batch b{data.data, ends.data, count, out.data, lengths.data,
                      queue.data, total.data};
        GpuResult result{};
        result.scratch = data.size + ends.size + out.size + lengths.size +
                         queue.size + total.size;
        auto start = Clock::now();
        cuda_check(cudaMemcpy(data.data, text, data.size, cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(ends.data, offsets, ends.size, cudaMemcpyHostToDevice));
        cuda_check(cudaMemset(out.data, 0, out.size));
        cuda_check(cudaStreamSynchronize(nullptr));
        result.upload_ms = elapsed(start);
        start = Clock::now();
        for (Id i = 0; i < repeats; ++i) {
            launch(b);
        }
        cuda_check(cudaStreamSynchronize(nullptr));
        result.resident_ms = elapsed(start) / repeats;
        result.output.resize(size);
        result.counts.resize(count);
        start = Clock::now();
        cuda_check(cudaMemcpy(result.output.data(), out.data, out.size,
                              cudaMemcpyDeviceToHost));
        cuda_check(cudaMemcpy(result.counts.data(), lengths.data, lengths.size,
                              cudaMemcpyDeviceToHost));
        result.download_ms = elapsed(start);
        return result;
    }
};

} // namespace

bool cuda_available()
{
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        return false;
    }
    cuda_check(status);
    return count > 0;
}

std::unique_ptr<PrefixDevice> upload_prefix(const Dictionary &dict)
{
    return std::make_unique<PrefixGpu>(dict);
}

std::unique_ptr<Device> upload(
    const std::string &mode, const Index &words, const Index &pairs,
    const std::vector<Piece> &pieces, const std::vector<char> &pool,
    const std::array<Id, 256> &bytes, const std::vector<Key> &rules)
{
    return std::make_unique<Gpu>(mode, words, pairs, pieces, pool, bytes, rules);
}

} // namespace bpe
