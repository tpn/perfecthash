# Copyright (c) 2026 Trent Nelson
# SPDX-License-Identifier: Apache-2.0

# Keep Google's tests and optional Boost dependency out of this build.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
include(FetchContent)
find_package(absl CONFIG REQUIRED)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(BUILD_TESTING OFF)
set(BUILD_SHARED_LIBS OFF)
set(USE_BOOST OFF)
set(USE_STDMUTEX ON)
set(REGENERATE_METADATA OFF)
set(revision 48eba20d8b96f304d59d0a0f268949cb68b1103f)
FetchContent_Declare(phone
    URL https://codeload.github.com/google/libphonenumber/tar.gz/${revision}
    URL_HASH SHA256=cb35d453513f7a71485ad34dc58021140465d049b5fd42f7c21eafef6d5338d9
    SOURCE_SUBDIR cpp)
FetchContent_MakeAvailable(phone)

# Compile the same geocoder twice more, changing only its name, header
# guard, includes and map type. The stock library keeps its original files.
set(src "${phone_SOURCE_DIR}/cpp/src")
set(geocoder phonenumbers/geocoding/phonenumber_offline_geocoder)
foreach(map Ph Numeric)
    foreach(ext h cc)
        file(READ "${src}/${geocoder}.${ext}" code)
        string(REPLACE "PhoneNumberOfflineGeocoder" "${map}Geocoder" code "${code}")
        string(REPLACE "PHONENUMBER_OFFLINE_GEOCODER" "${map}_GEOCODER" code "${code}")
        string(REPLACE "${geocoder}.h" "${map}Geocoder.h" code "${code}")
        string(REPLACE "phonenumbers/geocoding/area_code_map.h" "Maps.hpp" code "${code}")
        string(REGEX REPLACE " AreaCodeMap([^A-Za-z])" " ${map}Map\\1" code "${code}")
        file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${map}Geocoder.${ext}"
            CONTENT "${code}")
    endforeach()
endforeach()

add_executable(phone-bench Probe.cpp Maps.cpp
    "${CMAKE_CURRENT_BINARY_DIR}/PhGeocoder.cc"
    "${CMAKE_CURRENT_BINARY_DIR}/NumericGeocoder.cc")
target_include_directories(phone-bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}" "${src}"
    "$<TARGET_PROPERTY:geocoding,INCLUDE_DIRECTORIES>")
target_compile_definitions(phone-bench PRIVATE
    "$<TARGET_PROPERTY:geocoding,COMPILE_DEFINITIONS>")
target_link_libraries(phone-bench PRIVATE
    PerfectHash::PhString geocoding phonenumber)

# The two input files are data only. Generate the streams outside timing.
set(inputs "${CMAKE_CURRENT_BINARY_DIR}/inputs")
configure_file("${phone_SOURCE_DIR}/resources/geocoding/en/1.txt"
    "${inputs}/prefixes.txt" COPYONLY)
file(DOWNLOAD
    "https://raw.githubusercontent.com/tpn/website/c39e3e7100655961141fea998da2f6b1f71bb937/posts/libphonenumber-perfecthash/bench/exchanges.bin.gz"
    "${inputs}/exchanges.bin.gz"
    EXPECTED_HASH SHA256=7e4bf7b15271e5242f508f8b97bb1f6c53635185d8809762a3be127d1ad37651)
add_custom_target(phone-inputs
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:phone-bench>"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${inputs}/exchanges.bin.gz" "${inputs}/prefixes.txt"
        "$<TARGET_FILE_DIR:phone-bench>" VERBATIM)
add_dependencies(phone-bench phone-inputs)
