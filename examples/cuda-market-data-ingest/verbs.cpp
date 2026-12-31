// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#include "transport.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>
#include <iostream>
#include <system_error>
#include <type_traits>

namespace ingest {
namespace {

constexpr unsigned grh = sizeof(ibv_grh);
static_assert(grh == 40);
constexpr uint32_t qkey = 0x50485544;

template<class T, auto Destroy>
using Handle = std::unique_ptr<T, std::integral_constant<decltype(Destroy), Destroy>>;

void check(int error, const char* what) {
    if (error) throw std::system_error(error, std::generic_category(), what);
}

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

int completions(ibv_cq* queue, unsigned limit, ibv_wc* wc) {
    const int n = ibv_poll_cq(queue, int(limit), wc);
    if (n < 0) throw std::runtime_error("ibv_poll_cq failed");
    for (int i = 0; i < n; ++i) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            throw std::runtime_error(ibv_wc_status_str(wc[i].status));
        }
    }
    return n;
}

// Keep looking after a failed probe. Only a clean search with no matching
// address qualifies as a hardware skip.
struct Discovery {
    int error = 0;
    const char* operation = nullptr;

    bool failed(int status, const char* name, int empty = 0) {
        if (status && status != empty && !error) {
            error = status;
            operation = name;
        }
        return status != 0;
    }

    [[noreturn]] void exhausted() const {
        if (error) check(error, operation);
        throw Unavailable("No matching active mlx5 RoCE v2 IPv4 GID");
    }
};

// A signaled tail retires its batch on this ordered send queue. Tickets
// advance across bank wraps so a stale completion cannot free a live bank.
struct SendWindow {
    static constexpr unsigned echo_banks = 2;
    uint64_t posted = 0, retired = 0;

    unsigned pending() const { return unsigned(posted - retired); }
    unsigned bank() const {
        if (pending() >= echo_banks) throw std::runtime_error("UD TX banks busy");
        return unsigned(posted % echo_banks);
    }
    void complete(const ibv_wc& wc, uint32_t qp_num) {
        if (!pending() || wc.opcode != IBV_WC_SEND || wc.qp_num != qp_num ||
            wc.wr_id != retired + 1) {
            throw std::runtime_error("Unexpected UD send completion");
        }
        ++retired;
    }
};

class Ud final : public Transport {
    // Reverse destruction order stops the QP before retiring registrations
    // and frees storage only after deregistration.
    Handle<ibv_context, ibv_close_device> ctx;
    Handle<ibv_pd, ibv_dealloc_pd> pd;
    Handle<ibv_cq, ibv_destroy_cq> rx, tx;
    Handle<Slot, cudaFree> direct;
    Handle<Slot, cudaFreeHost> mapped;
    std::unique_ptr<Slot[]> echoes;
    std::unique_ptr<Slot[]> staging;
    Handle<ibv_mr, ibv_dereg_mr> receive_mr, send_mr;
    Handle<ibv_ah, ibv_destroy_ah> ah;
    Handle<ibv_qp, ibv_destroy_qp> qp;
    ibv_gid_entry gid{};
    uint32_t peer_qp = 0;
    uint32_t peer_mtu = 0;
    bool flush = false;
    const bool async_echo;
    SendWindow sends;

    unsigned batch_limit() const {
        return async_echo ? route_batch_size : batch_size;
    }

    void wait_until(unsigned limit) {
        if (sends.pending() <= limit) return;
        progress();
        if (sends.pending() <= limit) return;
        const auto deadline = now_ns() + 500'000'000;
        while (sends.pending() > limit) {
            if (now_ns() >= deadline) throw std::runtime_error("UD TX timeout");
            progress();
        }
    }

    void open(const std::string& local) {
        in_addr ip{};
        if (!local.empty() && inet_pton(AF_INET, local.c_str(), &ip) != 1) {
            throw std::invalid_argument("Expected a local IPv4 address");
        }
        int count = 0;
        Handle<ibv_device*, ibv_free_device_list> list(ibv_get_device_list(&count));
        if (!list) {
            const int error = errno;
            if (error == ENOSYS || error == ENODEV) {
                throw Unavailable("No kernel RDMA support");
            }
            check(error ? error : EIO, "ibv_get_device_list");
        }
        Discovery search;
        for (int i = 0; i < count; ++i) {
            auto* nic = list.get()[i];
            if (!mlx5dv_is_supported(nic)) continue;
            auto* candidate = ibv_open_device(nic);
            if (!candidate) {
                const int error = errno;
                search.failed(error ? error : EIO, "ibv_open_device");
                continue;
            }
            ctx.reset(candidate);
            ibv_device_attr attr{};
            if (search.failed(ibv_query_device(ctx.get(), &attr),
                              "ibv_query_device")) continue;
            for (unsigned p = 1; p <= attr.phys_port_cnt; ++p) {
                ibv_port_attr port{};
                if (search.failed(ibv_query_port(ctx.get(), p, &port),
                                  "ibv_query_port") ||
                    port.state != IBV_PORT_ACTIVE ||
                    port.link_layer != IBV_LINK_LAYER_ETHERNET) continue;
                for (int g = 0; g < port.gid_tbl_len && g <= UINT8_MAX; ++g) {
                    if (search.failed(ibv_query_gid_ex(ctx.get(), p, g, &gid, 0),
                                      "ibv_query_gid_ex", ENODATA) ||
                        gid.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
                    in6_addr addr{};
                    std::memcpy(&addr, gid.gid.raw, sizeof(addr));
                    if (!IN6_IS_ADDR_V4MAPPED(&addr)) continue;
                    if (!local.empty() && std::memcmp(gid.gid.raw + 12, &ip, 4)) continue;
                    mtu = 128u << port.active_mtu;
                    return;
                }
            }
        }
        search.exhausted();
    }

    void register_ring(bool gpu_rx) {
        constexpr size_t bytes = ud_ring_size * slot_bytes;
        Slot* ptr = nullptr;
        if (gpu_rx) {
            check_cuda(cudaMalloc(&ptr, bytes));
            direct.reset(ptr);
            unsigned enabled = 1;
            const auto synced = cuPointerSetAttribute(&enabled,
                CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, reinterpret_cast<CUdeviceptr>(ptr));
            receive_mr.reset(ibv_reg_mr(pd.get(), ptr, bytes, IBV_ACCESS_LOCAL_WRITE));
            if (receive_mr && synced == CUDA_SUCCESS) {
                int id, supported, order, options;
                check_cuda(cudaGetDevice(&id));
                check_cuda(cudaDeviceGetAttribute(&supported,
                    cudaDevAttrGPUDirectRDMASupported, id));
                check_cuda(cudaDeviceGetAttribute(&order,
                    cudaDevAttrGPUDirectRDMAWritesOrdering, id));
                check_cuda(cudaDeviceGetAttribute(&options,
                    cudaDevAttrGPUDirectRDMAFlushWritesOptions, id));
                flush = order < cudaGPUDirectRDMAWritesOrderingOwner;
                if (supported &&
                    (!flush || (options & cudaFlushGPUDirectRDMAWritesOptionHost))) {
                    device = ptr;
                    mem_mode = "gpudirect-device";
                    return;
                }
                flush = false;
            }
            std::cerr << "Device MR or ordering unavailable, using pinned-mapped\n";
            receive_mr.reset();
            direct.reset();
            check_cuda(cudaHostAlloc(&ptr, bytes,
                                     cudaHostAllocPortable | cudaHostAllocMapped));
            mapped.reset(ptr);
            Slot* alias = nullptr;
            check_cuda(cudaHostGetDevicePointer(&alias, ptr, 0));
            device = alias;
            mem_mode = "pinned-mapped";
        } else {
            echoes.reset(new Slot[ud_ring_size]);
            host = ptr = echoes.get();
        }
        receive_mr.reset(ibv_reg_mr(pd.get(), ptr, bytes, IBV_ACCESS_LOCAL_WRITE));
        if (!receive_mr) check(errno ? errno : EIO, "ibv_reg_mr RX");
    }

    void post(unsigned first, unsigned count) {
        ibv_sge sge[route_batch_size];
        ibv_recv_wr wr[route_batch_size], *bad = nullptr;
        for (unsigned i = 0; i < count; ++i) {
            const unsigned at = first + i;
            const auto base = reinterpret_cast<uintptr_t>(receive_mr->addr);
            sge[i] = {base + at * slot_bytes, slot_bytes, receive_mr->lkey};
            wr[i] = {at, i + 1 < count ? &wr[i + 1] : nullptr, &sge[i], 1};
        }
        check(ibv_post_recv(qp.get(), wr, &bad), "ibv_post_recv");
    }

public:
    Ud(const std::string& local, bool gpu_rx) : async_echo(gpu_rx) {
        open(local);
        pd.reset(ibv_alloc_pd(ctx.get()));
        if (!pd) check(errno ? errno : EIO, "ibv_alloc_pd");
        register_ring(gpu_rx);
        const unsigned tx_slots = batch_limit() * (async_echo ? SendWindow::echo_banks : 1);
        staging.reset(new Slot[tx_slots]);
        // Fault in every bank before the first timed burst.
        for (unsigned i = 0; i < tx_slots; ++i) {
            *static_cast<volatile uint8_t*>(staging[i].bytes) = 0;
        }
        send_mr.reset(ibv_reg_mr(pd.get(), staging.get(),
                                tx_slots * sizeof(Slot), 0));
        if (!send_mr) check(errno ? errno : EIO, "ibv_reg_mr TX");
        rx.reset(ibv_create_cq(ctx.get(), ud_ring_size, nullptr, nullptr, 0));
        tx.reset(ibv_create_cq(ctx.get(), tx_slots, nullptr, nullptr, 0));
        if (!rx || !tx) throw std::runtime_error("ibv_create_cq failed");

        // Prevent the provider from copying inline CQE data through a CPU
        // pointer into a device-only allocation.
        ibv_qp_init_attr_ex init{};
        init.send_cq = tx.get();
        init.recv_cq = rx.get();
        init.qp_type = IBV_QPT_UD;
        init.cap = {tx_slots, ud_ring_size, 1, 1, 0};
        init.comp_mask = IBV_QP_INIT_ATTR_PD;
        init.pd = pd.get();
        mlx5dv_qp_init_attr mlx{};
        mlx.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_QP_CREATE_FLAGS;
        mlx.create_flags = MLX5DV_QP_CREATE_DISABLE_SCATTER_TO_CQE;
        qp.reset(mlx5dv_create_qp(ctx.get(), &init, &mlx));
        if (!qp) check(errno ? errno : EIO, "mlx5dv_create_qp");

        ibv_qp_attr attr{};
        attr.port_num = gid.port_num;
        attr.qkey = qkey;
        attr.qp_state = IBV_QPS_INIT;
        check(ibv_modify_qp(qp.get(), &attr, IBV_QP_STATE | IBV_QP_PORT |
              IBV_QP_PKEY_INDEX | IBV_QP_QKEY), "UD INIT");
        attr.qp_state = IBV_QPS_RTR;
        check(ibv_modify_qp(qp.get(), &attr, IBV_QP_STATE), "UD RTR");
        attr.qp_state = IBV_QPS_RTS;
        check(ibv_modify_qp(qp.get(), &attr, IBV_QP_STATE | IBV_QP_SQ_PSN), "UD RTS");
        for (unsigned i = 0; i < ud_ring_size; i += batch_limit()) {
            post(i, std::min(batch_limit(), ud_ring_size - i));
        }
    }

    Address address() const override {
        Address out{};
        const uint32_t fields[] = {htonl(qp->qp_num), htonl(mtu)};
        std::memcpy(out.data(), gid.gid.raw, 16);
        std::memcpy(out.data() + 16, fields, sizeof(fields));
        return out;
    }

    void connect(const Address& peer) override {
        ibv_ah_attr addr{};
        addr.is_global = 1;
        addr.port_num = gid.port_num;
        addr.grh.sgid_index = gid.gid_index;
        addr.grh.hop_limit = 1;
        std::memcpy(addr.grh.dgid.raw, peer.data(), 16);
        uint32_t fields[2];
        std::memcpy(fields, peer.data() + 16, sizeof(fields));
        peer_qp = ntohl(fields[0]);
        peer_mtu = ntohl(fields[1]);
        ah.reset(ibv_create_ah(pd.get(), &addr));
        if (!ah) check(errno ? errno : EIO, "ibv_create_ah");
    }

    unsigned poll(Descriptor* desc, unsigned limit) override {
        ibv_wc wc[route_batch_size];
        limit = std::min({limit, batch_limit(), ud_ring_size - head});
        if (!limit) return 0;
        const int n = completions(rx.get(), limit, wc);
        if (!n) return 0;
        const auto timestamp = now_ns();
        for (int i = 0; i < n; ++i) {
            if (wc[i].wr_id != head + i || wc[i].src_qp != peer_qp ||
                wc[i].byte_len < grh || wc[i].byte_len > slot_bytes) {
                throw std::runtime_error("Unexpected UD receive completion");
            }
            desc[i] = {timestamp, 0, grh, uint16_t(wc[i].byte_len - grh),
                       0, Status::ready};
        }
        if (flush) {
            check_cuda(cudaDeviceFlushGPUDirectRDMAWrites(
                cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
                cudaFlushGPUDirectRDMAWritesToOwner));
        }
        return n;
    }

    void release(unsigned count) override {
        if (count) {
            post(head, count);
            head = (head + count) % ud_ring_size;
        }
    }

    void progress() override {
        if (!sends.pending()) return;
        ibv_wc wc[SendWindow::echo_banks];
        const int n = completions(tx.get(), sends.pending(), wc);
        for (int i = 0; i < n; ++i) sends.complete(wc[i], qp->qp_num);
    }

    void drain() override { wait_until(0); }

    void send(const Slot* packets, unsigned count, unsigned bytes) override {
        if (!count) return;
        if (count > batch_limit() || bytes > slot_bytes - grh ||
            bytes + grh > std::min(mtu, peer_mtu)) {
            throw std::invalid_argument("UD batch exceeds capacity or active MTU");
        }
        wait_until(SendWindow::echo_banks - 1);
        auto* bank = staging.get() + (async_echo ? sends.bank() * route_batch_size : 0);
        ibv_sge sge[route_batch_size];
        ibv_send_wr wr[route_batch_size], *bad = nullptr;
        for (unsigned i = 0; i < count; ++i) {
            std::memcpy(&bank[i], &packets[i], bytes);
            sge[i] = {reinterpret_cast<uintptr_t>(&bank[i]), bytes, send_mr->lkey};
            wr[i] = {};
            wr[i].sg_list = &sge[i];
            wr[i].num_sge = 1;
            wr[i].opcode = IBV_WR_SEND;
            wr[i].wr.ud = {ah.get(), peer_qp, qkey};
            wr[i].next = i + 1 < count ? &wr[i + 1] : nullptr;
        }
        // A single completion retires the entire ordered send batch.
        wr[count - 1].send_flags = IBV_SEND_SIGNALED;
        wr[count - 1].wr_id = sends.posted + 1;
        check(ibv_post_send(qp.get(), wr, &bad), "ibv_post_send");
        ++sends.posted;
        if (!async_echo) drain();
    }
};

} // namespace

void test_discovery() {
    SendWindow sends;
    ibv_wc wc{};
    wc.opcode = IBV_WC_SEND;
    wc.qp_num = 7;
    auto rejects = [](auto fn) {
        try { fn(); } catch (const std::runtime_error&) { return; }
        throw std::runtime_error("Invalid UD TX ownership accepted");
    };
    for (unsigned i = 0; i < 1024; ++i) {
        if (sends.pending() == SendWindow::echo_banks) {
            rejects([&] { sends.bank(); });
            wc.wr_id = sends.retired + 2;
            rejects([&] { sends.complete(wc, 7); });
            --wc.wr_id;
            sends.complete(wc, 7);
            rejects([&] { sends.complete(wc, 7); });
        }
        if (sends.bank() != i % 2) throw std::runtime_error("Wrong UD TX bank");
        ++sends.posted;
    }
    while (sends.pending()) {
        wc.wr_id = sends.retired + 1;
        sends.complete(wc, 7);
    }

    Discovery search;
    if (!search.failed(ENODATA, "ibv_query_gid_ex", ENODATA)) {
        throw std::runtime_error("Empty GID accepted");
    }
    try {
        search.exhausted();
    } catch (const Unavailable&) {
        // A table with only empty GIDs is a valid skip.
    }
    search.failed(EACCES, "ibv_open_device");
    search.failed(EIO, "ibv_query_port");
    if (search.failed(0, "ibv_query_device")) {
        throw std::runtime_error("Later device rejected");
    }
    try {
        search.exhausted();
    } catch (const std::system_error& e) {
        if (e.code().value() != EACCES) throw;
    }
}

std::unique_ptr<Transport> verbs(const std::string& local, bool gpu_rx) {
    return std::make_unique<Ud>(local, gpu_rx);
}

} // namespace ingest
