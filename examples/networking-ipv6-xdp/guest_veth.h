/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    guest_veth.h

Abstract:

    Create a private veth pair in the test guest. Keep the same native
    XDP attachment across rule changes and check each injected verdict.

--*/

#pragma once

#include <arpa/inet.h>
#include <errno.h>
#include <linux/if_ether.h>
#include <linux/if_packet.h>
#include <linux/rtnetlink.h>
#include <linux/veth.h>
#include <net/if.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/socket.h>
#include <unistd.h>

//
// These two fixed RTM_NEWLINK requests use four-byte-aligned attributes.
// Each enclosing nest extends to the end of its request.
//

typedef struct _CREATE_VETH {
    struct nlmsghdr Header;
    struct ifinfomsg Link;
    struct rtattr Name;
    char LocalName[RTA_ALIGN(sizeof("veth0"))];
    struct rtattr Info;
    struct rtattr Kind;
    char Driver[RTA_ALIGN(sizeof("veth"))];
    struct rtattr Data;
    struct rtattr Peer;
    struct ifinfomsg PeerLink;
    struct rtattr PeerName;
    char RemoteName[RTA_ALIGN(sizeof("veth1"))];
} CREATE_VETH, *PCREATE_VETH;

typedef struct _ENABLE_LINK {
    struct nlmsghdr Header;
    struct ifinfomsg Link;
    struct rtattr Xdp;
    struct rtattr Fd;
    int Program;
    struct rtattr Flags;
    unsigned int Mode;
} ENABLE_LINK, *PENABLE_LINK;

#define LINK_NEST(Type, Field, Id)                                \
    { sizeof(Type) - offsetof(Type, Field), (Id) | NLA_F_NESTED }

static
void
RequestLink(
    _Inout_ struct nlmsghdr *Header,
    _In_ const char *Operation
    )
{
    int Socket;
    ssize_t Size;
    struct sockaddr_nl Kernel = { .nl_family = AF_NETLINK };
    struct {
        struct nlmsghdr Header;
        struct nlmsgerr Ack;
    } Reply;

    Socket = socket(AF_NETLINK, SOCK_RAW, NETLINK_ROUTE);
    Header->nlmsg_type = RTM_NEWLINK;
    Header->nlmsg_flags |= NLM_F_REQUEST | NLM_F_ACK;
    if (Socket < 0 ||
        sendto(Socket, Header, Header->nlmsg_len, 0,
               (struct sockaddr *)&Kernel, sizeof(Kernel)) < 0) {
        Fail(Operation);
    }
    Size = recv(Socket, &Reply, sizeof(Reply), 0);
    if (Size < 0) {
        Fail(Operation);
    }
    close(Socket);
    if (Size != sizeof(Reply) || Reply.Header.nlmsg_type != NLMSG_ERROR) {
        errno = EPROTO;
        Fail(Operation);
    }
    if (Reply.Ack.error) {
        errno = -Reply.Ack.error;
        Fail(Operation);
    }
}

static
void
EnableLink(
    _In_ const char *Name,
    _In_ int Program
    )
{
    ENABLE_LINK Request = {
        .Header.nlmsg_len = Program < 0 ? offsetof(ENABLE_LINK, Xdp)
                                        : sizeof(ENABLE_LINK),
        .Link.ifi_index = if_nametoindex(Name),
        .Link.ifi_flags = IFF_UP,
        .Link.ifi_change = IFF_UP,
        .Xdp = LINK_NEST(ENABLE_LINK, Xdp, IFLA_XDP),
        .Fd = { RTA_LENGTH(sizeof(Program)), IFLA_XDP_FD },
        .Program = Program,
        .Flags = { RTA_LENGTH(sizeof(unsigned int)), IFLA_XDP_FLAGS },
        .Mode = XDP_FLAGS_DRV_MODE | XDP_FLAGS_UPDATE_IF_NOEXIST
    };

    if (!Request.Link.ifi_index) {
        Fail(Name);
    }
    RequestLink(&Request.Header, Name);
}

//
// Linkwatch activates the transmit queue asynchronously. Wait for
// both ends before the first probe, even after the netlink ACK.
//

static
void
WaitForLink(
    _In_ const char *Path
    )
{
    unsigned int Attempt;
    char State[32];
    FILE *File;

    for (Attempt = 0; Attempt < 1000; Attempt++) {
        File = fopen(Path, "r");
        if (!File || !fgets(State, sizeof(State), File)) {
            Fail(Path);
        }
        fclose(File);
        if (!strcmp(State, "up\n")) {
            return;
        }
        usleep(1000);
    }
    errno = ETIMEDOUT;
    Fail(Path);
}

static
void
AttachVeth(
    _In_ int Program
    )
{
    CREATE_VETH Request = {
        .Header.nlmsg_len = sizeof(CREATE_VETH),
        .Header.nlmsg_flags = NLM_F_CREATE | NLM_F_EXCL,
        .Name = { RTA_LENGTH(sizeof("veth0")), IFLA_IFNAME },
        .LocalName = "veth0",
        .Info = LINK_NEST(CREATE_VETH, Info, IFLA_LINKINFO),
        .Kind = { RTA_LENGTH(sizeof("veth")), IFLA_INFO_KIND },
        .Driver = "veth",
        .Data = LINK_NEST(CREATE_VETH, Data, IFLA_INFO_DATA),
        .Peer = LINK_NEST(CREATE_VETH, Peer, VETH_INFO_PEER),
        .PeerName = { RTA_LENGTH(sizeof("veth1")), IFLA_IFNAME },
        .RemoteName = "veth1"
    };

    EnableLink("lo", -1);
    RequestLink(&Request.Header, "create veth");
    EnableLink("veth1", -1);
    EnableLink("veth0", Program);
    WaitForLink("/sys/class/net/veth0/operstate");
    WaitForLink("/sys/class/net/veth1/operstate");
}

#undef LINK_NEST

static
void
InjectFrame(
    _In_ int Socket,
    _In_reads_(Size) const unsigned char *Frame,
    _In_ unsigned int Size,
    _In_ unsigned int Action
    )
{
    struct sockaddr_ll Peer = {
        .sll_family = AF_PACKET,
        .sll_protocol = htons(ETH_P_IP),
        .sll_ifindex = if_nametoindex("veth1")
    };
    unsigned long long Before = Counter(Action);
    unsigned int Attempt;

    if (!Peer.sll_ifindex ||
        sendto(Socket, Frame, Size, 0,
               (struct sockaddr *)&Peer, sizeof(Peer)) != Size) {
        Fail("send veth frame");
    }

    // The driver processes the receive queue asynchronously via NAPI.
    for (Attempt = 0; Attempt < 1000; ++Attempt) {
        if (Counter(Action) == Before + 1) {
            return;
        }
        usleep(1000);
    }
    fprintf(stderr, "before=%llu drop=%llu pass=%llu tx=%llu\n", Before,
            Counter(XDP_DROP), Counter(XDP_PASS), Counter(XDP_TX));
    errno = ETIMEDOUT;
    Fail(Action == XDP_DROP ? "veth XDP_DROP" : "veth XDP_PASS");
}

static
void
VerifyVeth(
    _In_ int Program,
    _In_reads_(Size) const unsigned char *Drop,
    _In_reads_(Size) const unsigned char *Pass,
    _In_ unsigned int Size
    )
{
    static int Attached = -1;
    int Socket;
    unsigned long long Drops;
    unsigned long long Passes;

    if (Attached < 0) {
        AttachVeth(Program);
        Attached = Program;
    }
    Socket = socket(AF_PACKET, SOCK_RAW, 0);
    if (Socket < 0) {
        Fail("packet socket");
    }
    Drops = Counter(XDP_DROP);
    Passes = Counter(XDP_PASS);
    InjectFrame(Socket, Drop, Size, XDP_DROP);
    InjectFrame(Socket, Pass, Size, XDP_PASS);
    close(Socket);
    Drops = Counter(XDP_DROP) - Drops;
    Passes = Counter(XDP_PASS) - Passes;
    if (Attached != Program || Drops != 1 || Passes != 1) {
        errno = EPROTO;
        Fail("unexpected veth counters");
    }
    printf("{\"veth0\":\"XDP_FLAGS_DRV_MODE\",\"drop\":%llu,\"pass\":%llu}\n",
           Drops, Passes);
}
