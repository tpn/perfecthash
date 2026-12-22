/*++

Copyright (c) 2026 Trent Nelson
SPDX-License-Identifier: Apache-2.0

Module Name:

    kernel_verify.c

Abstract:

    Disposable guest init and raw Linux XDP loader for locally built
    fixtures. Never perform privileged operations during ordinary CTest.

--*/

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <time.h>
#include <unistd.h>

#include "table.h"

#define _Inout_
#define _In_reads_(Size)
#define ADDRESS(Pointer) ((__u64)(uintptr_t)(Pointer))
#define REPEATS 100000
#define SWAPS 64

static int Active;
static int Counters;
static int Program;
static unsigned int Zero;

static
_Noreturn void
PowerOff(
    void
    )
{
    fflush(NULL);
    reboot(RB_POWER_OFF);
    _exit(1);
}

static
_Noreturn void
Fail(
    _In_ const char *Operation
    )
{
    perror(Operation);
    puts("XDP guest FAIL");
    PowerOff();
}

static
void
Require(
    _In_ int Condition,
    _In_ const char *Message
    )
{
    if (!Condition) {
        errno = EPROTO;
        Fail(Message);
    }
}

//
// The kernel checks the entire attribute buffer, including unused
// bytes beyond the selected union member. Clear it before assignment.
//

static
int
Bpf(
    _In_ enum bpf_cmd Command,
    _Inout_ union bpf_attr *Attributes
    )
{
    int Result;

    Result = syscall(SYS_bpf, Command, Attributes, sizeof(*Attributes));
    if (Result < 0) {
        fprintf(stderr, "bpf command %u failed\n", Command);
        Fail("bpf");
    }
    return Result;
}

static
unsigned long long
Counter(
    _In_ unsigned int Action
    )
{
    VERDICTS Stats;
    union bpf_attr Attributes;

    memset(&Attributes, 0, sizeof(Attributes));
    Attributes.map_fd = Counters;
    Attributes.key = ADDRESS(&Zero);
    Attributes.value = ADDRESS(&Stats);

    Bpf(BPF_MAP_LOOKUP_ELEM, &Attributes);
    return Stats.Count[Action];
}

#include "guest_veth.h"

static
int
Create(
    _In_ enum bpf_map_type Type,
    _In_ unsigned int Size,
    _In_ int Template,
    _In_ unsigned int Flags
    )
{
    union bpf_attr Attributes;

    memset(&Attributes, 0, sizeof(Attributes));
    Attributes.map_type = Type;
    Attributes.key_size = sizeof(Zero);
    Attributes.value_size = Size;
    Attributes.max_entries = 1;
    Attributes.map_flags = Flags;
    Attributes.inner_map_fd = Template;

    return Bpf(BPF_MAP_CREATE, &Attributes);
}

static
void
Update(
    _In_ int Map,
    _In_ const void *Value
    )
{
    union bpf_attr Attributes;

    memset(&Attributes, 0, sizeof(Attributes));
    Attributes.map_fd = Map;
    Attributes.key = ADDRESS(&Zero);
    Attributes.value = ADDRESS(Value);

    Bpf(BPF_MAP_UPDATE_ELEM, &Attributes);
}

static
FILE *
Open(
    _In_ const char *Path
    )
{
    FILE *File = fopen(Path, "rb");

    if (!File) {
        Fail(Path);
    }
    return File;
}

static
int
Snapshot(
    _In_ const char *Name,
    _In_ int Report
    )
{
    FILE *File;
    int Map;
    size_t Size;
    char Path[64];
    PRULE_SET Image;
    union bpf_attr Freeze;

    snprintf(Path, sizeof(Path), "%s.map", Name);
    File = Open(Path);
    Image = calloc(1, sizeof(*Image));
    if (!Image) {
        Fail("allocate map image");
    }
    Size = fread(Image, 1, sizeof(*Image), File);
    Require(fgetc(File) == EOF && !ferror(File) &&
            Size >= sizeof(XDP_HEADER) && XdpValid(&Image->Header) &&
            XdpImageBytes(&Image->Header) == Size, Path);
    fclose(File);
    Map = Create(BPF_MAP_TYPE_ARRAY, sizeof(*Image), 0, BPF_F_RDONLY_PROG);
    Update(Map, Image);
    memset(&Freeze, 0, sizeof(Freeze));
    Freeze.map_fd = Map;
    Bpf(BPF_MAP_FREEZE, &Freeze);
    if (Report) {
        union bpf_attr Write;

        memset(&Write, 0, sizeof(Write));
        Write.map_fd = Map;
        Write.key = ADDRESS(&Zero);
        Write.value = ADDRESS(Image);

        Require(syscall(SYS_bpf, BPF_MAP_UPDATE_ELEM, &Write,
                        sizeof(Write)) < 0 && errno == EPERM,
                "expected frozen map to reject writes");
        printf("{\"snapshot\":\"%s\",\"fd\":%d,\"count\":%u,"
               "\"seeds\":[%u,%u]}\n", Name, Map, Image->Header.Count,
               Image->Header.Seed1, Image->Header.Seed2);
    }
    free(Image);
    return Map;
}

static
void
Load(
    void
    )
{
    static char Log[8 << 20];
    static struct bpf_insn Code[4096];
    FILE *File = Open("program");
    unsigned int Bytes = fread(Code, 1, sizeof(Code), File);
    unsigned int Count = Bytes / sizeof(*Code);
    unsigned int Index;
    int Error;
    union bpf_attr Attributes;

    memset(&Attributes, 0, sizeof(Attributes));
    Attributes.prog_type = BPF_PROG_TYPE_XDP;
    Attributes.insn_cnt = Count;
    Attributes.insns = ADDRESS(Code);
    Attributes.license = ADDRESS("Apache 2.0");
    Attributes.log_level = 1 | 4;
    Attributes.log_size = sizeof(Log);
    Attributes.log_buf = ADDRESS(Log);

    Require(Count && Bytes == Count * sizeof(*Code) &&
            fgetc(File) == EOF && !ferror(File), "program size");
    fclose(File);
    for (Index = 0; Index < Count; Index++) {
        if (Code[Index].code == (BPF_LD | BPF_DW | BPF_IMM)) {
            if (Code[Index].src_reg == BPF_PSEUDO_MAP_FD) {
                Require(Code[Index].imm == 1 || Code[Index].imm == 2,
                        "map relocation");
                Code[Index].imm = Code[Index].imm == 1 ? Active : Counters;
            }
            Index++;
        }
    }

    Program = syscall(SYS_bpf, BPF_PROG_LOAD, &Attributes, sizeof(Attributes));
    Error = errno;
    printf("VERIFIER BEGIN\n%sVERIFIER END\n", Log);
    if (Program < 0) {
        errno = Error;
        Fail("BPF_PROG_LOAD");
    }
    printf("{\"xdp_program_fd\":%d,\"slots\":%u}\n", Program, Count);
}

static
unsigned int
Test(
    _In_reads_(Size) const unsigned char *Frame,
    _In_ unsigned int Size,
    _In_ unsigned int Action,
    _In_ unsigned int Repeat
    )
{
    union bpf_attr Attributes;

    memset(&Attributes, 0, sizeof(Attributes));
    Attributes.test.prog_fd = Program;
    Attributes.test.data_in = ADDRESS(Frame);
    Attributes.test.data_size_in = Size;
    Attributes.test.repeat = Repeat;

    Bpf(BPF_PROG_TEST_RUN, &Attributes);
    if (Attributes.test.retval != Action) {
        fprintf(stderr, "expected %u, got %u\n", Action, Attributes.test.retval);
        Require(0, "XDP verdict");
    }
    return Attributes.test.duration;
}

static
__u64
Now(
    void
    )
{
    struct timespec Time;

    if (clock_gettime(CLOCK_MONOTONIC, &Time)) {
        Fail("clock_gettime");
    }
    return Time.tv_sec * 1000000000ULL + Time.tv_nsec;
}

static unsigned char SharedHit[64];
static unsigned char SharedMiss[64];
static unsigned char DestinationOnly[64];
static atomic_uint Runs;
static atomic_uint Probe;
static atomic_int Stop;

static
void *
Reader(
    _In_ void *Unused
    )
{
    int Socket = socket(AF_PACKET, SOCK_RAW, 0);

    (void)Unused;
    if (Socket < 0) {
        Fail("reader socket");
    }
    while (!atomic_load(&Stop)) {
        unsigned int Expected = atomic_load(&Probe);

        if (Expected) {
            Test(DestinationOnly, sizeof(DestinationOnly), Expected, 1);
            atomic_store(&Probe, 0);
        }
        InjectFrame(Socket, SharedHit, sizeof(SharedHit), XDP_DROP);
        InjectFrame(Socket, SharedMiss, sizeof(SharedMiss), XDP_PASS);
        atomic_fetch_add(&Runs, 1);
    }
    close(Socket);
    return NULL;
}

//
// Userspace lookups on an ARRAY_OF_MAPS return an inner map ID. Check
// publication independently of the reader's invariant packet verdicts.
// Drop the last userspace reference before checking the live slot.
//

static
__u64
Publish(
    _In_ int Map
    )
{
    __u64 Start;
    __u64 Elapsed;
    __u32 Id;
    struct bpf_map_info Info = {0};
    union bpf_attr Query;
    union bpf_attr Lookup;

    memset(&Query, 0, sizeof(Query));
    Query.info.bpf_fd = Map;
    Query.info.info_len = sizeof(Info);
    Query.info.info = ADDRESS(&Info);

    memset(&Lookup, 0, sizeof(Lookup));
    Lookup.map_fd = Active;
    Lookup.key = ADDRESS(&Zero);
    Lookup.value = ADDRESS(&Id);

    Bpf(BPF_OBJ_GET_INFO_BY_FD, &Query);
    Start = Now();
    Update(Active, &Map);
    Elapsed = Now() - Start;
    if (close(Map)) {
        Fail("close published map");
    }
    Bpf(BPF_MAP_LOOKUP_ELEM, &Lookup);
    Require(Id && Id == Info.id, "unexpected active map");
    return Elapsed;
}

//
// The shared member must always drop. A missing or partial table
// could pass it. The shared nonmember must always pass. Inject both
// through the attached driver while retiring and replacing maps.
//

static
void
Stress(
    void
    )
{
    pthread_t Thread;
    unsigned int Index;
    unsigned int Before;
    unsigned int During;
    __u64 Elapsed;
    __u64 Drops;
    __u64 Passes;

    Elapsed = Publish(Snapshot("chm", 0));
    Drops = Counter(XDP_DROP);
    Passes = Counter(XDP_PASS);
    Require(!pthread_create(&Thread, NULL, Reader, NULL), "reader");

    //
    // Only count complete pairs between the first and last updates.
    // Require progress on every snapshot. The first increment after
    // sampling Runs might finish an earlier probe, so wait for five.
    // The reader also checks the expected verdict of a distinguishing
    // packet before we allow another update. Only this thread publishes.
    //

    atomic_store(&Probe, XDP_PASS);
    for (Index = 1; Index < SWAPS; Index++) {
        int Map = Snapshot(Index & 1 ? "dest" : "chm", 0);

        Before = atomic_load(&Runs);
        do {
            sched_yield();
            During = atomic_load(&Runs);
        } while (During - Before < 5 || atomic_load(&Probe));
        Elapsed += Publish(Map);
        atomic_store(&Probe, Index & 1 ? XDP_DROP : XDP_PASS);
    }
    while (atomic_load(&Probe)) {
        sched_yield();
    }
    atomic_store(&Stop, 1);
    Require(!pthread_join(Thread, NULL), "join reader");

    // Exclude the single TEST_RUN for each stable snapshot.
    Drops = Counter(XDP_DROP) - Drops - SWAPS / 2;
    Passes = Counter(XDP_PASS) - Passes - (SWAPS + 1) / 2;
    Require(Drops == atomic_load(&Runs) && Passes == atomic_load(&Runs),
            "lost or unexpected verdict during swap");
    printf("{\"swaps\":%d,\"publish_total_ns\":%llu,\"probe_pairs\":%u,"
           "\"sent_pairs\":%u,\"drop\":%llu,\"pass\":%llu}\n",
           SWAPS, Elapsed, During, atomic_load(&Runs), Drops, Passes);
}

static
void
Exercise(
    _In_ const char *Name,
    _In_ int Map,
    _In_ int Live
    )
{
    unsigned char Frame[2048];
    unsigned char Drop[64];
    unsigned int Record[2];
    unsigned int Count = 0;
    unsigned int Duration = 0;
    __u64 Elapsed;
    FILE *File;
    char Path[64];

    snprintf(Path, sizeof(Path), "%s.packets", Name);
    File = Open(Path);
    Elapsed = Publish(Map);
    for (;;) {
        size_t Bytes = fread(Record, 1, sizeof(Record), File);

        if (!Bytes) {
            break;
        }
        Require(Bytes == sizeof(Record), Path);
        Require(Record[0] <= sizeof(Frame) &&
                fread(Frame, 1, Record[0], File) == Record[0], Path);
        Test(Frame, Record[0], Record[1], 1);
        if (!Count) {
            Require(Record[1] == XDP_DROP, "member fixture");
            Duration = Test(Frame, Record[0], Record[1], REPEATS);
        }
        if (Count == 1 && !strcmp(Name, "dest")) {
            Require(Record[0] == sizeof(SharedMiss) && Record[1] == XDP_PASS,
                    "shared nonmember fixture");
            memcpy(SharedMiss, Frame, sizeof(SharedMiss));
        }
        if (Live && Count < 2) {
            Require(Record[0] == sizeof(Drop), "veth frame size");
            if (!Count) {
                memcpy(Drop, Frame, sizeof(Drop));
                if (!strcmp(Name, "chm")) {
                    memcpy(SharedHit, Frame, sizeof(SharedHit));
                } else {
                    memcpy(DestinationOnly, Frame, sizeof(DestinationOnly));
                }
            } else {
                Require(Record[1] == XDP_PASS, "veth nonmember fixture");
                VerifyVeth(Program, Drop, Frame, sizeof(Drop));
            }
        }
        Count++;
    }
    Require(feof(File) && !ferror(File) && Count >= 2, Path);
    fclose(File);
    printf("{\"table\":\"%s\",\"test_run\":%u,\"repeat\":%d,"
           "\"ns_per_packet\":%u,\"publish_ns\":%llu}\n",
           Name, Count, REPEATS, Duration, Elapsed);
}

int
main(
    void
    )
{
    const char *Guest = getenv("ph_xdp_guest");
    struct utsname Kernel;
    int Module;
    int Source;

    if (getpid() != 1 || geteuid() || !Guest || strcmp(Guest, "1")) {
        puts("SKIP kernel verification requires the disposable guest init");
        return 77;
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    if (mount("proc", "/proc", "proc", 0, NULL) ||
        mount("sysfs", "/sys", "sysfs", 0, NULL) ||
        mount("bpf", "/sys/fs/bpf", "bpf", 0, NULL) || uname(&Kernel)) {
        Fail("guest setup");
    }
    printf("\n{\"kernel\":\"%s\",\"value_bytes\":%zu}\n",
           Kernel.release, sizeof(RULE_SET));
    Module = open("veth.ko", O_RDONLY);
    if (Module >= 0) {
        if (syscall(SYS_finit_module, Module, "", 0)) {
            Fail("guest veth module");
        }
        close(Module);
    }

    Source = Snapshot("chm", 1);
    Active = Create(BPF_MAP_TYPE_ARRAY_OF_MAPS, sizeof(int), Source, 0);
    Counters = Create(BPF_MAP_TYPE_ARRAY, sizeof(VERDICTS), 0, 0);
    Load();
    Exercise("chm", Source, 1);
    Exercise("pilot", Snapshot("pilot", 1), 1);
    Exercise("dest", Snapshot("dest", 1), 0);
    Stress();
    Exercise("ipv6", Snapshot("ipv6", 1), 0);
    Exercise("flow", Snapshot("flow", 1), 0);
    puts("XDP guest PASS");
    PowerOff();
}
