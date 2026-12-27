// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <ifaddrs.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#ifdef PH_INGEST_CUDA
#include <cuda_runtime_api.h>
#endif

#include "transport.hpp"
#include <algorithm>
#include <cstring>
#include <new>
#include <system_error>
#include <vector>

namespace ingest {
namespace {

#ifdef _WIN32
using Handle = SOCKET;
using Length = int;
constexpr auto invalid = INVALID_SOCKET;
int error_code() { return WSAGetLastError(); }
bool retry(int code) {
    return code == WSAEWOULDBLOCK || code == WSAEINTR || code == WSAENOBUFS;
}

struct Winsock {
    Winsock() {
        WSADATA data;
        if (int code = WSAStartup(MAKEWORD(2, 2), &data)) {
            throw std::system_error(code, std::system_category(), "WSAStartup");
        }
    }
    ~Winsock() { WSACleanup(); }
};

unsigned interface_mtu(Handle, in_addr local) {
    ULONG bytes = 0;
    if (GetAdaptersAddresses(AF_INET, 0, nullptr, nullptr, &bytes) ==
        ERROR_BUFFER_OVERFLOW) {
        using Adapter = IP_ADAPTER_ADDRESSES;
        std::vector<Adapter> adapters((bytes + sizeof(Adapter) - 1) / sizeof(Adapter));
        if (GetAdaptersAddresses(AF_INET, 0, nullptr, adapters.data(), &bytes) ==
            NO_ERROR) {
            for (auto* a = adapters.data(); a; a = a->Next) {
                for (auto* u = a->FirstUnicastAddress; u; u = u->Next) {
                    auto* ip = reinterpret_cast<sockaddr_in*>(u->Address.lpSockaddr);
                    if (ip && ip->sin_family == AF_INET &&
                        ip->sin_addr.s_addr == local.s_addr) {
                        return a->Mtu;
                    }
                }
            }
        }
    }
    throw std::runtime_error("cannot determine IPv4 interface MTU");
}
#else
using Handle = int;
using Length = socklen_t;
constexpr auto invalid = -1;
int error_code() { return errno; }
bool retry(int code) {
    return code == EAGAIN || code == EWOULDBLOCK ||
           code == EINTR || code == ENOBUFS;
}

unsigned interface_mtu(Handle fd, in_addr local) {
    ifaddrs* list = nullptr;
    if (getifaddrs(&list) == 0) {
        std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> owner(list, freeifaddrs);
        for (auto* a = list; a; a = a->ifa_next) {
            auto* ip = reinterpret_cast<sockaddr_in*>(a->ifa_addr);
            if (ip && ip->sin_family == AF_INET &&
                ip->sin_addr.s_addr == local.s_addr) {
                ifreq query{};
                std::strncpy(query.ifr_name, a->ifa_name, sizeof(query.ifr_name) - 1);
                if (ioctl(fd, SIOCGIFMTU, &query) == 0 && query.ifr_mtu > 0) {
                    return static_cast<unsigned>(query.ifr_mtu);
                }
            }
        }
    }
    throw std::runtime_error("cannot determine IPv4 interface MTU");
}
#endif

[[noreturn]] void fail(const char* op, int code = error_code()) {
    throw std::system_error(code, std::system_category(), op);
}

sockaddr_in ipv4(const std::string& text, uint16_t port) {
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, text.c_str(), &addr.sin_addr) != 1 ||
        addr.sin_addr.s_addr == INADDR_ANY) {
        throw std::invalid_argument("expected a specific IPv4 address");
    }
    return addr;
}

struct Socket {
#ifdef _WIN32
    Winsock runtime;
#endif
    Handle fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);

    ~Socket() {
        if (fd != invalid) {
#ifdef _WIN32
            closesocket(fd);
#else
            close(fd);
#endif
        }
    }
};

class Udp final : public Transport {
    Socket sock;
    sockaddr_in peer;
    Address bound{};
    std::unique_ptr<Slot[], void (*)(Slot*)> slots{
        nullptr, [](Slot* p) { delete[] p; }};

#if defined(HAVE_RECVMMSG) || defined(HAVE_SENDMMSG)
    // A single owner alternates RX and TX. Reuse the kernel argument arrays.
    mmsghdr messages[socket_batch]{};
    iovec vectors[socket_batch];
    sockaddr_in sources[socket_batch]{};

    void prepare(unsigned i, void* buffer, unsigned bytes, sockaddr_in& addr) {
        vectors[i] = {buffer, bytes};
        auto& h = messages[i].msg_hdr;
        h.msg_name = &addr;
        h.msg_namelen = sizeof(addr);
        h.msg_iov = &vectors[i];
        h.msg_iovlen = 1;
        h.msg_flags = 0;
    }
#endif

    void received(Descriptor& desc, const sockaddr_in& from, unsigned bytes,
                  uint64_t stamp) const {
        if (from.sin_family != AF_INET || from.sin_port != peer.sin_port ||
            from.sin_addr.s_addr != peer.sin_addr.s_addr) {
            throw std::runtime_error("unexpected UDP peer");
        }
        // recvfrom may silently truncate. Leave a byte of headroom to
        // distinguish every valid packet from a full or truncated slot.
        if (bytes >= slot_bytes || bytes + 28 > mtu) {
            throw std::runtime_error("oversized UDP datagram");
        }
        desc = {stamp, 0, 0, static_cast<uint16_t>(bytes), 0, Status::ready};
    }

public:
    Udp(const std::string& local, uint16_t port, const std::string& remote,
        bool gpu_rx) {
        if (sock.fd == invalid) fail("socket");
        auto addr = ipv4(local, port);
        peer = ipv4(remote, 0);
        auto* sa = reinterpret_cast<sockaddr*>(&addr);
        Length size = sizeof(addr);
        if (bind(sock.fd, sa, size) != 0) fail("bind");
        if (getsockname(sock.fd, sa, &size) != 0) fail("getsockname");
        std::memcpy(bound.data(), &addr.sin_port, 2);
        mtu = interface_mtu(sock.fd, addr.sin_addr);
        auto buffer = [&](int option) {
            int value = 0;
            Length len = sizeof(value);
            if (getsockopt(sock.fd, SOL_SOCKET, option,
                           reinterpret_cast<char*>(&value), &len)) {
                fail("getsockopt");
            }
            return value;
        };
        rcvbuf = buffer(SO_RCVBUF);
        sndbuf = buffer(SO_SNDBUF);
#ifdef _WIN32
        u_long one = 1;
        if (ioctlsocket(sock.fd, FIONBIO, &one) != 0) fail("ioctlsocket");
#else
        int one = 1;
        if (ioctl(sock.fd, FIONBIO, &one) != 0) fail("ioctl");
#endif
        if (!gpu_rx) {
            slots.reset(new Slot[ring_size]);
            host = slots.get();
            return;
        }
#ifdef PH_INGEST_CUDA
        void *raw = nullptr, *alias = nullptr;
        auto flags = cudaHostAllocMapped | cudaHostAllocPortable;
        auto status = cudaHostAlloc(&raw, sizeof(Slot) * ring_size, flags);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        slots = {new (raw) Slot[ring_size], [](Slot* p) { cudaFreeHost(p); }};
        status = cudaHostGetDevicePointer(&alias, raw, 0);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        device = static_cast<Slot*>(alias);
        mem_mode = "pinned-mapped";
#else
        throw Unavailable("GPU receiver requires CUDA");
#endif
    }

    Address address() const override { return bound; }

    void connect(const Address& addr) override {
        std::memcpy(&peer.sin_port, addr.data(), 2);
        if (!peer.sin_port) throw std::invalid_argument("missing UDP peer port");
    }

    unsigned poll(Descriptor* desc, unsigned limit) override {
        auto count = std::min({limit, socket_batch, ring_size - head});
        if (!count) return 0;
#ifdef HAVE_RECVMMSG
        for (unsigned i = 0; i < count; ++i) {
            prepare(i, slots[head + i].bytes, slot_bytes, sources[i]);
        }
        int n = recvmmsg(sock.fd, messages, count, 0, nullptr);
        if (n < 0) {
            int code = error_code();
            if (retry(code)) return 0;
            fail("recvmmsg", code);
        }
        const auto stamp = now_ns();
        for (int i = 0; i < n; ++i) {
            if (messages[i].msg_hdr.msg_flags & MSG_TRUNC) {
                throw std::runtime_error("truncated UDP datagram");
            }
            received(desc[i], sources[i], messages[i].msg_len, stamp);
        }
        return static_cast<unsigned>(n);
#else
        for (unsigned i = 0; i < count; ++i) {
            sockaddr_in from{};
            Length size = sizeof(from);
            auto* data = reinterpret_cast<char*>(slots[head + i].bytes);
            auto n = recvfrom(sock.fd, data, slot_bytes, 0,
                              reinterpret_cast<sockaddr*>(&from), &size);
            if (n < 0) {
                int code = error_code();
                if (retry(code)) return i;
                fail("recvfrom", code);
            }
            received(desc[i], from, static_cast<unsigned>(n), now_ns());
        }
        return count;
#endif
    }

    void release(unsigned count) override { head = (head + count) % ring_size; }

    void send(const Slot* packets, unsigned count, unsigned bytes) override {
        if (count > socket_batch || bytes >= slot_bytes || bytes + 28 > mtu) {
            throw std::invalid_argument("UDP batch or datagram exceeds capacity");
        }
#ifdef HAVE_SENDMMSG
        for (unsigned i = 0; i < count; ++i) {
            prepare(i, const_cast<uint8_t*>(packets[i].bytes), bytes, peer);
        }
#endif
        auto deadline = now_ns() + 100'000'000;
        for (unsigned sent = 0; sent < count;) {
            if (now_ns() >= deadline) throw std::runtime_error("UDP send timeout");
#ifdef HAVE_SENDMMSG
            int n = sendmmsg(sock.fd, messages + sent, count - sent, 0);
#else
            auto* data = reinterpret_cast<const char*>(packets[sent].bytes);
            auto n = sendto(sock.fd, data, static_cast<int>(bytes), 0,
                            reinterpret_cast<sockaddr*>(&peer), sizeof(peer));
#endif
            if (n < 0) {
                int code = error_code();
                if (retry(code)) continue;
                fail("UDP send", code);
            }
#ifdef HAVE_SENDMMSG
            sent += static_cast<unsigned>(n);
#else
            if (static_cast<unsigned>(n) != bytes) {
                throw std::runtime_error("short UDP send");
            }
            ++sent;
#endif
        }
    }
};

} // namespace

std::unique_ptr<Transport> udp(const std::string& local, uint16_t port,
                               const std::string& peer_ip, bool gpu_rx) {
    return std::make_unique<Udp>(local, port, peer_ip, gpu_rx);
}

} // namespace ingest
