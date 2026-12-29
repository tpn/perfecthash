/*++

Copyright (c) 2026 Trent Nelson <trent@trent.me>
SPDX-License-Identifier: Apache-2.0

Module Name:

    Link64Extra.cu

Abstract:

    The optional Link64 kernels: the degree-one pre-strip (mark, build
    and fixup), the verification pass and the shared-memory screen.

    They are instantiated here, apart from the build and resolve kernels
    in Link64.cu, so that they form a device image of their own.  A
    process loads it on the first request that needs one of them, and a
    request that only builds and resolves never pays for it.

--*/

#include "Link64Private.cuh"

HOST
PVOID
Link64ExtraMarkKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    )
{
    return Link64Select(
        HashFunctionId, Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64MarkKernel<Hash, Layout>;
        });
}

HOST
PVOID
Link64ExtraBuildKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    )
{
    return Link64Select(
        HashFunctionId, Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64BuildKernel<Hash, Layout, true>;
        });
}

template<typename AssignedType>
HOST
static
PVOID
Link64ExtraFixupKernelTyped(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    )
{
    return Link64Select(
        HashFunctionId, Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64FixupKernel<Hash, Layout, AssignedType>;
        });
}

HOST
PVOID
Link64ExtraFixupKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ ULONG AssignedBytes
    )
{
    if (AssignedBytes == sizeof(USHORT)) {
        return Link64ExtraFixupKernelTyped<USHORT>(HashFunctionId, Layout);
    }
    if (AssignedBytes == sizeof(ULONG)) {
        return Link64ExtraFixupKernelTyped<ULONG>(HashFunctionId, Layout);
    }
    return nullptr;
}

template<typename AssignedType>
HOST
static
PVOID
Link64ExtraVerifyKernelTyped(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    )
{
    return Link64Select(
        HashFunctionId, Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64VerifyKernel<Hash, Layout, AssignedType>;
        });
}

HOST
PVOID
Link64ExtraVerifyKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout,
    _In_ ULONG AssignedBytes
    )
{
    if (AssignedBytes == sizeof(USHORT)) {
        return Link64ExtraVerifyKernelTyped<USHORT>(HashFunctionId, Layout);
    }
    if (AssignedBytes == sizeof(ULONG)) {
        return Link64ExtraVerifyKernelTyped<ULONG>(HashFunctionId, Layout);
    }
    return nullptr;
}

HOST
PVOID
Link64ExtraScreenKernel(
    _In_ PERFECT_HASH_HASH_FUNCTION_ID HashFunctionId,
    _In_ ULONG Layout
    )
{
    return Link64Select(
        HashFunctionId, Layout,
        [](auto Id, auto Kind) {
            constexpr auto Hash = decltype(Id)::value;
            constexpr auto Layout = decltype(Kind)::value;

            return (PVOID)Link64ScreenKernel<Hash, Layout>;
        });
}

// vim:set ts=8 sw=4 sts=4 tw=80 expandtab filetype=cuda formatoptions=croql   :
