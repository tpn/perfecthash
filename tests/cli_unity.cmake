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

add_executable(SelfTest "${unity}")
target_compile_definitions(SelfTest PRIVATE CPH_STANDALONE_SELFTEST)
add_library(OmitKeys OBJECT "${unity}")
target_compile_definitions(OmitKeys PRIVATE CPH_OMIT_KEYS)
configure_file("${CMAKE_CURRENT_LIST_DIR}/CheckUnity.c.in" CheckUnity.c @ONLY)
add_executable(CheckUnity "${CMAKE_CURRENT_BINARY_DIR}/CheckUnity.c")
foreach(target SelfTest OmitKeys CheckUnity)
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
set(callers "$<TARGET_FILE:SelfTest>\n$<TARGET_FILE:CheckUnity>\n")
if(TEST_INDEX_ONLY)
  # Link a separate caller through the generated public header and library.
  # As in Test_<table>, compile a local copy of the expected keys.
  add_executable(CheckBsearch "${CMAKE_CURRENT_BINARY_DIR}/CheckUnity.c"
                 "${PROJECT_NAME}_Keys.c")
  target_compile_definitions(CheckBsearch PRIVATE CHECK_INDEX_ONLY)
  target_link_libraries(CheckBsearch PRIVATE ${PROJECT_NAME})
  string(APPEND callers "$<TARGET_FILE:CheckBsearch>\n")
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/unity-$<CONFIG>.txt" CONTENT "${callers}")
