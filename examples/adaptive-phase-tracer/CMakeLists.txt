# Copyright (c) 2026 PerfectHash contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20)
project(adaptive-phase-tracer LANGUAGES C CXX)

include(CTest)
find_package(Threads REQUIRED)
find_package(PerfectHash CONFIG REQUIRED)
option(ADAPTIVE_AVX2 "Require AVX2 for Int8 inference on x86-64" OFF)

add_library(adaptive STATIC profile.cpp tables.cpp router.cpp)
target_compile_features(adaptive PUBLIC cxx_std_17)
target_link_libraries(adaptive PUBLIC PerfectHash::PerfectHashOnlineCore Threads::Threads)
if(ADAPTIVE_AVX2)
    if(MSVC)
        set_source_files_properties(router.cpp PROPERTIES COMPILE_OPTIONS /arch:AVX2)
    else()
        set_source_files_properties(router.cpp PROPERTIES COMPILE_OPTIONS -mavx2)
    endif()
endif()

function(tracer_program name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE adaptive)
endfunction()

tracer_program(adaptive-phase-tracer main.cpp)
if(WIN32)
    # All executables share one output directory. Stage the DLL once
    # so parallel links cannot write the same file concurrently.
    set(runtime_dir "$<TARGET_FILE_DIR:adaptive-phase-tracer>")
    add_custom_target(stage-runtime
        COMMAND ${CMAKE_COMMAND} -E make_directory "${runtime_dir}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:PerfectHash::PerfectHashOnlineCore>" "${runtime_dir}"
        VERBATIM)
    add_dependencies(adaptive stage-runtime)
endif()

if(BUILD_TESTING)
    tracer_program(phase-stress stress.cpp)
    foreach(readers 16 32)
        add_test(NAME retire-${readers} COMMAND phase-stress ${readers})
        set_tests_properties(retire-${readers} PROPERTIES TIMEOUT 300)
    endforeach()
    foreach(test tables router profile)
        tracer_program(${test}-test ${test}_test.cpp)
        add_test(NAME ${test} COMMAND ${test}-test)
    endforeach()
    set_tests_properties(profile PROPERTIES FIXTURES_SETUP data)
    add_test(NAME replay-cold COMMAND adaptive-phase-tracer
        --keys=test.keys --trace=test.bin --method=mlp --phases=6 --attempts=64)
    set_tests_properties(replay-cold PROPERTIES FIXTURES_REQUIRED data)
    set(warm --keys=test.keys --phases=6 --attempts=64 --cache=test.phphase)
    add_test(NAME oracle-repeat COMMAND adaptive-phase-tracer ${warm}
        --trace=test.bin --method=oracle --repeat=2)
    # Five switches on each pass plus the switch back to the first phase.
    set_tests_properties(oracle-repeat PROPERTIES FIXTURES_REQUIRED data
        PASS_REGULAR_EXPRESSION "oracle,warm,257,393438,[0-9.]+,[0-9.]+,[0-9.]+,0,0,0,11,")
    add_test(NAME wrong-schedule COMMAND adaptive-phase-tracer ${warm}
        --trace=other.bin --method=oracle)
    add_test(NAME wrong-training COMMAND adaptive-phase-tracer ${warm}
        --trace=test.bin --profile=other.bin --method=mlp)
    set_tests_properties(wrong-schedule wrong-training PROPERTIES
        FIXTURES_REQUIRED data WILL_FAIL TRUE)

    foreach(method bsearch first global subset oracle drift mlp sample atomic)
        set(cache_args "")
        if(method MATCHES "^(oracle|drift|mlp)$")
            set(cache_args --phases=6 --attempts=64 --cache=test.phphase)
        endif()
        add_test(NAME replay-${method} COMMAND adaptive-phase-tracer
            --keys=test.keys --trace=test.bin --method=${method} ${cache_args})
        set_tests_properties(replay-${method} PROPERTIES FIXTURES_REQUIRED data)
    endforeach()
endif()
