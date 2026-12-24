# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS R11.sv)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/R11.sv" R11_SOURCE)
configure_file(R11Source.h.in R11Source.h @ONLY)

# Compile the solver privately. No R11 table enters the CompactPilot ABI.
find_package(Threads REQUIRED)
add_executable(PerfectHashR11 Main.cpp ../PerfectHash/PilotMphf.cpp)
target_include_directories(PerfectHashR11 PRIVATE
    "${PERFECTHASH_ROOT_DIR}/include" ../PerfectHash ../PerfectHashCuda
    "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(PerfectHashR11 PRIVATE PERFECT_HASH_CMAKE PH_R11_EXPORT)
target_link_libraries(PerfectHashR11 PRIVATE Threads::Threads)
if(MSVC)
    target_compile_options(PerfectHashR11 PRIVATE /Zc:preprocessor)
endif()

if(PERFECTHASH_HAS_CUDA)
    add_library(PerfectHashR11Cuda OBJECT ../PerfectHashCuda/PilotMphfCuda.cu)
    perfecthash_apply_cuda_settings(PerfectHashR11Cuda)
    target_include_directories(PerfectHashR11Cuda PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}" ../PerfectHashCuda)
    target_compile_definitions(PerfectHashR11Cuda PRIVATE PH_R11_EXPORT)
    set_target_properties(PerfectHashR11Cuda PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
    target_sources(PerfectHashR11 PRIVATE $<TARGET_OBJECTS:PerfectHashR11Cuda>)
    target_compile_definitions(PerfectHashR11 PRIVATE PH_R11_CUDA)
    if(TARGET CUDA::cudart_static)
        target_link_libraries(PerfectHashR11 PRIVATE CUDA::cudart_static)
    else()
        target_link_libraries(PerfectHashR11 PRIVATE CUDA::cudart)
        if(PERFECTHASH_IS_LINUX)
            set_property(TARGET PerfectHashR11 APPEND PROPERTY INSTALL_RPATH
                "$<TARGET_FILE_DIR:CUDA::cudart>")
            set_property(TARGET PerfectHashR11 PROPERTY BUILD_WITH_INSTALL_RPATH TRUE)
        endif()
    endif()
endif()
