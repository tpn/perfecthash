# SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)

# The SDK version predates the fixed-size creation flag. Check the
# header and the exported symbols instead of relying on its version.
function(ph_string_check_sdk result)
    if(NOT CMAKE_CXX_COMPILER_LOADED OR
       NOT TARGET PerfectHash::PerfectHashOnlineCore)
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()
    # An isolated try_compile cannot link to a source-tree alias.
    get_target_property(imported PerfectHash::PerfectHashOnlineCore IMPORTED)
    if(NOT imported)
        set(${result} FALSE PARENT_SCOPE)
        return()
    endif()
    cmake_push_check_state(RESET)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    if(CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_TRY_COMPILE_CONFIGURATION "${CMAKE_BUILD_TYPE}")
    endif()
    set(CMAKE_REQUIRED_LIBRARIES PerfectHash::PerfectHashOnlineCore)
    unset(PH_STRING_SDK CACHE)
    check_cxx_source_compiles([=[
        #include <PerfectHash/PerfectHashOnlineJit.h>
        int main() {
            PH_ONLINE_JIT_CUDA_TABLE_DESCRIPTOR D{};
            auto volatile Create = &PhOnlineJitCreateTable32Ex;
            auto volatile Get = &PhOnlineJitGetCudaTableDescriptor;
            auto volatile Data = &PhOnlineJitGetCudaTableData;
            auto volatile Free = &PhOnlineJitFreeCudaTableData;
            D.Flags = PH_ONLINE_JIT_CREATE_FLAG_NO_TABLE_RESIZE;
            return !(Create && Get && Data && Free && D.Flags);
        }
    ]=] PH_STRING_SDK)
    cmake_pop_check_state()
    set(${result} "${PH_STRING_SDK}" PARENT_SCOPE)
endfunction()
