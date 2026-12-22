# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

# Loaded by the generated project's project() call. Compile the pasted file
# by itself and reject unexpected dependencies even in inactive branches.
set(unity "${PROJECT_NAME}_Unity.c")
file(STRINGS "${unity}" includes REGEX "^[ \t]*#[ \t]*include")
foreach(line IN LISTS includes)
  if(NOT line MATCHES "^[ \t]*#[ \t]*include[ \t]*<(stdint|stddef|stdio)\\.h>$")
    message(FATAL_ERROR "Unexpected header in ${unity}: ${line}")
  endif()
endforeach()

# A power-of-two graph may solve with 32-bit assignments even when
# the generated C arrays need only one or two bytes per vertex.
file(STRINGS "${PROJECT_NAME}_TableData.c" data_decl LIMIT_COUNT 1
     REGEX "^const (BYTE|USHORT|ULONG) [^ ]+_TableData\\[")
set(bits_BYTE 8)
set(bits_USHORT 16)
set(bits_ULONG 32)
if(NOT data_decl MATCHES "^const ([A-Z]+) ")
  message(FATAL_ERROR "Missing table data declaration in ${PROJECT_NAME}")
endif()
set(bits "${bits_${CMAKE_MATCH_1}}")
file(READ "${unity}" prefix LIMIT 512)
if(NOT prefix MATCHES "static const uint${bits}_t TableData\\[")
  message(FATAL_ERROR "Expected ${bits}-bit table entries in ${unity}")
endif()

add_executable(SelfTest "${unity}")
target_compile_definitions(SelfTest PRIVATE CPH_STANDALONE_SELFTEST)
add_library(OmitKeys OBJECT "${unity}")
target_compile_definitions(OmitKeys PRIVATE CPH_OMIT_KEYS)
if(CHECK_MIXED_HEADERS)
  string(REGEX REPLACE "^K_" "F_" TEST_FULL_TABLE "${PROJECT_NAME}")
  string(REGEX REPLACE "^K_" "N_" TEST_NATIVE_TABLE "${PROJECT_NAME}")
  string(TOUPPER "${PROJECT_NAME}" INDEX_UPPER)
  string(TOUPPER "${TEST_NATIVE_TABLE}" NATIVE_UPPER)
endif()
configure_file("${CMAKE_CURRENT_LIST_DIR}/CheckUnity.c.in" CheckUnity.c @ONLY)
add_executable(CheckUnity "${CMAKE_CURRENT_BINARY_DIR}/CheckUnity.c")
set(unity_targets SelfTest OmitKeys CheckUnity)
set(callers "$<TARGET_FILE:SelfTest>\n$<TARGET_FILE:CheckUnity>\n")
if(CHECK_PROJECTED_TEXT AND NOT MSVC AND NOT CMAKE_CROSSCOMPILING AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  include(CMakePushCheckState)
  include(CheckCSourceRuns)
  cmake_push_check_state(RESET)
  set(CMAKE_REQUIRED_FLAGS "-mbmi2")
  check_c_source_runs([=[
#if !defined(__BMI2__) || !defined(__x86_64__)
#error Missing BMI2 support
#endif
int
main(
    void
    )
{
    return !__builtin_cpu_supports("bmi2");
}
]=] CAN_RUN_BMI2)
  cmake_pop_check_state()
  if(CAN_RUN_BMI2)
    target_compile_options(CheckUnity PRIVATE -mno-bmi2)
    add_executable(CheckBmi2 "${CMAKE_CURRENT_BINARY_DIR}/CheckUnity.c")
    target_compile_options(CheckBmi2 PRIVATE -mbmi2)
    list(APPEND unity_targets CheckBmi2)
    string(APPEND callers "$<TARGET_FILE:CheckBmi2>\n")
  endif()
endif()
foreach(target IN LISTS unity_targets)
  set_target_properties(${target} PROPERTIES
      C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
  if(MSVC)
    target_compile_options(${target} PRIVATE
        $<$<NOT:$<CONFIG:Debug>>:/O2> /W4 /WX)
  else()
    target_compile_options(${target} PRIVATE
        -O3 -Wall -Wextra -Wpedantic -Werror -Werror=declaration-after-statement)
  endif()
endforeach()
if(CHECK_PROJECTED_TEXT)
  configure_file("${CMAKE_CURRENT_LIST_DIR}/CheckUnity.c.in" CheckProjected.cpp @ONLY)
  add_executable(CheckProjected "${CMAKE_CURRENT_BINARY_DIR}/CheckProjected.cpp")
  target_link_libraries(CheckProjected PRIVATE ${PROJECT_NAME}_CppHeaderOnly)
  string(APPEND callers "$<TARGET_FILE:CheckProjected>\n")
endif()
if(CHECK_MIXED_HEADERS)
  # Test the include orders against the generated libraries. Keep
  # their DLLs beside the callers for the Windows loader.
  get_filename_component(full_dir "../${TEST_FULL_TABLE}" ABSOLUTE)
  get_filename_component(native_dir "../${TEST_NATIVE_TABLE}_Native64" ABSOLUTE)
  add_subdirectory("${full_dir}" F EXCLUDE_FROM_ALL)
  add_subdirectory("${native_dir}" N EXCLUDE_FROM_ALL)
  set_target_properties(${TEST_FULL_TABLE} ${TEST_NATIVE_TABLE} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  # An empty command-line definition must also work for the C++ file.
  if(MSVC)
    set(redefinition_error /we4005)
  else()
    set(redefinition_error -Werror)
  endif()
  set_source_files_properties("${PROJECT_NAME}.cpp" PROPERTIES
      COMPILE_DEFINITIONS "CPH_INDEX_ONLY="
      COMPILE_OPTIONS "${redefinition_error}")
  foreach(target CheckBsearch CheckFullFirst CheckTypesFirst
                 CheckExplicit CheckRepeated)
    add_executable(${target} "${CMAKE_CURRENT_BINARY_DIR}/CheckUnity.c"
                   "${PROJECT_NAME}_Keys.c")
    # Inline callers on Windows need definitions for the table arrays.
    if(WIN32)
      target_sources(${target} PRIVATE "${PROJECT_NAME}_TableData.c"
          "${native_dir}/${TEST_NATIVE_TABLE}_TableData.c")
    endif()
    target_compile_definitions(${target} PRIVATE CHECK_INDEX_ONLY)
    target_include_directories(${target} PRIVATE "${full_dir}" "${native_dir}")
    target_link_libraries(${target} PRIVATE
        ${PROJECT_NAME} ${TEST_FULL_TABLE} ${TEST_NATIVE_TABLE})
    target_compile_options(${target} PRIVATE "${redefinition_error}")
    string(APPEND callers "$<TARGET_FILE:${target}>\n")
  endforeach()
  target_compile_definitions(CheckExplicit PRIVATE EXPLICIT_INDEX_ONLY)
  target_compile_definitions(CheckRepeated PRIVATE REPEATED_REQUEST)
  target_compile_definitions(CheckFullFirst PRIVATE FULL_FIRST)
  target_compile_definitions(CheckTypesFirst PRIVATE TYPES_FIRST)
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/unity-$<CONFIG>.txt" CONTENT "${callers}")
