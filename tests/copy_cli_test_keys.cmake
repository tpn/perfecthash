# Copyright (c) 2026 Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

# Give concurrent scalar, NEON and code generation tests private inputs.
set(test_input_dir "${TEST_OUTPUT}/input")
file(MAKE_DIRECTORY "${test_input_dir}")
file(GLOB old_inputs LIST_DIRECTORIES FALSE "${test_input_dir}/*.keys")
if(old_inputs)
  file(REMOVE ${old_inputs})
endif()
if(IS_DIRECTORY "${TEST_KEYS}")
  file(GLOB key_files "${TEST_KEYS}/*.keys")
  set(test_input "${test_input_dir}")
else()
  set(key_files "${TEST_KEYS}")
  get_filename_component(key_name "${TEST_KEYS}" NAME)
  set(test_input "${test_input_dir}/${key_name}")
endif()
foreach(key_file IN LISTS key_files)
  get_filename_component(key_name "${key_file}" NAME)
  configure_file("${key_file}" "${test_input_dir}/${key_name}" COPYONLY)
endforeach()
file(TO_NATIVE_PATH "${test_input}" test_keys_native)
