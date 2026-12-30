# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
# The static Core archive includes a C++ thread pool on Linux.
project(InstalledOnlineJit LANGUAGES C CXX)

find_package(PerfectHash CONFIG REQUIRED)
enable_testing()

set(clients PerfectHashOnlineCore PerfectHashOnlineCoreStatic)
if(WIN32 AND TARGET PerfectHash::PerfectHashOnlineStatic)
    list(APPEND clients PerfectHashOnlineStatic)
endif()
foreach(core IN LISTS clients)
    add_executable(${core}-client main.c)
    target_link_libraries(${core}-client PRIVATE PerfectHash::${core})
    if(CMAKE_DL_LIBS AND NOT core MATCHES "Static$")
        # The shared client calls dlopen itself to check the plugin path.
        # The static client receives this link dependency from the archive.
        target_link_libraries(${core}-client PRIVATE ${CMAKE_DL_LIBS})
    endif()
    set(plugin "$<TARGET_FILE:PerfectHash::PerfectHashLLVM>")
    if(WIN32 AND core MATCHES "Static$")
        # Each static client loads its plugin beside the consumer executable.
        # The plugin is deployed alone to show it needs no PerfectHash.dll.
        set_target_properties(${core}-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/static/${core}")
        add_custom_command(TARGET ${core}-client POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${plugin}"
                "$<TARGET_FILE_DIR:${core}-client>" VERBATIM)
        set(plugin "$<TARGET_FILE_DIR:${core}-client>/$<TARGET_FILE_NAME:PerfectHash::PerfectHashLLVM>")
    endif()
    add_test(NAME ${core}-client COMMAND ${core}-client "$<SHELL_PATH:${plugin}>")
endforeach()

# Exercise the companion SDKs in the installed-package CI jobs.
add_subdirectory(../installed-sdk installed-sdk)
