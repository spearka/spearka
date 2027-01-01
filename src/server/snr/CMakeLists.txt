cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(snr VERSION 0.1.0 LANGUAGES C CXX)
  set(SNR_STANDALONE_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}")
else()
  # The parent SPEARKA project normally needs no C compiler.
  enable_language(C)
endif()

option(SNR_CUDA "Build the optional NVIDIA GGML backend" OFF)
option(SNR_BUILD_TESTS "Build and register SNR tests" ON)
set(GGML_SOURCE_DIR "" CACHE PATH "Path to a pinned GGML source tree (standalone ggml or llama.cpp/ggml)")
if(NOT EXISTS "${GGML_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "Set -DGGML_SOURCE_DIR=/path/to/pinned/ggml")
endif()

# An explicitly installed package of the same pinned source avoids rebuilding
# the CUDA kernels for every SNR-only change. The normal source build remains
# the default. Never discover a system GGML implicitly.
set(SNR_GGML_PREFIX "" CACHE PATH "Optional installed GGML from the pinned source")
if(SNR_GGML_PREFIX)
  find_package(ggml CONFIG REQUIRED PATHS "${SNR_GGML_PREFIX}" NO_DEFAULT_PATH)
  execute_process(COMMAND git -C "${GGML_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE pinned OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE git_rc)
  if(NOT git_rc EQUAL 0 OR NOT GGML_BUILD_COMMIT OR
     NOT pinned MATCHES "^${GGML_BUILD_COMMIT}" OR GGML_GIT_DIRTY)
    message(FATAL_ERROR "Installed GGML does not match the clean pinned source")
  endif()
  if((SNR_CUDA AND NOT GGML_CUDA) OR (NOT SNR_CUDA AND GGML_CUDA) OR GGML_BACKEND_DL)
    message(FATAL_ERROR "Installed GGML has incompatible backend configuration")
  endif()
  add_library(ggml ALIAS ggml::ggml)
  add_library(ggml-base ALIAS ggml::ggml-base)
else()
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GGML_CUDA ${SNR_CUDA} CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
  add_subdirectory("${GGML_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ggml" EXCLUDE_FROM_ALL)
endif()

add_executable(snr-server server.cpp)
target_compile_features(snr-server PRIVATE cxx_std_20)
set_target_properties(snr-server PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(snr-server PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_compile_options(snr-server PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
target_link_libraries(snr-server PRIVATE ggml)
if(SNR_CUDA)
  target_compile_definitions(snr-server PRIVATE SNR_CUDA=1)
endif()

# The harness's top-level build already adds src/client/snr. A standalone
# worker build also provides the sibling client for end-to-end testing.
if(NOT TARGET snr-client)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../client/snr" "${CMAKE_CURRENT_BINARY_DIR}/client")
endif()
if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-server PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
endif()
if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
  enable_testing()
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_test(NAME snr_integration COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/integration.py" "$<TARGET_FILE:snr-server>" "$<TARGET_FILE:snr-client>")
  set_tests_properties(snr_integration PROPERTIES TIMEOUT 45)
endif()

add_executable(snr-ffn-server ffn_server.cpp gguf_ffn.cpp)
target_compile_features(snr-ffn-server PRIVATE cxx_std_20)
set_target_properties(snr-ffn-server PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(snr-ffn-server PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_compile_options(snr-ffn-server PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
target_link_libraries(snr-ffn-server PRIVATE ggml snrffnprotocol)
if(SNR_CUDA)
  target_compile_definitions(snr-ffn-server PRIVATE SNR_CUDA=1)
endif()
if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-ffn-server PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
endif()
if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
  add_test(NAME snr_ffn_integration COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/ffn_integration.py" "$<TARGET_FILE:snr-ffn-server>" "$<TARGET_FILE:snr-ffn-client>")
  set_tests_properties(snr_ffn_integration PROPERTIES TIMEOUT 90)
endif()

add_executable(snr-client-model-export client_model_export.cpp)
target_compile_features(snr-client-model-export PRIVATE cxx_std_20)
target_compile_options(snr-client-model-export PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_include_directories(snr-client-model-export PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_link_libraries(snr-client-model-export PRIVATE ggml snrffnprotocol)
if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-client-model-export PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
endif()

# Built on request only. It needs the GGUF functions of ggml-base, but no backend.
add_executable(snr-hc-export EXCLUDE_FROM_ALL hc_export.cpp)
target_compile_features(snr-hc-export PRIVATE cxx_std_20)
target_compile_options(snr-hc-export PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_include_directories(snr-hc-export PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_link_libraries(snr-hc-export PRIVATE ggml-base snrffnprotocol)
if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-hc-export PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
endif()

# The round trip loads the package with the client library, which exists only
# with SNR_TOKENIZER_ROOT.
if(TARGET snrhc AND SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
  add_executable(snr-hc-export-test EXCLUDE_FROM_ALL tests/hc_export_test.cpp)
  target_compile_options(snr-hc-export-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_link_options(snr-hc-export-test PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-hc-export-test PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-hc-export-test PRIVATE snrhc snrhead)
  add_dependencies(snr-hc-export-test snr-hc-export)
  add_test(NAME snr_hc_export COMMAND snr-hc-export-test "$<TARGET_FILE:snr-hc-export>")
  set_tests_properties(snr_hc_export PROPERTIES TIMEOUT 30)
endif()

# Built on request only, like the hyper-connection exporter.
add_executable(snr-ple-export EXCLUDE_FROM_ALL ple_export.cpp)
target_compile_features(snr-ple-export PRIVATE cxx_std_20)
target_compile_options(snr-ple-export PRIVATE -Wall -Wextra -Wno-unused-parameter)
target_include_directories(snr-ple-export PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_link_libraries(snr-ple-export PRIVATE ggml-base snrffnprotocol)
if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-ple-export PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
endif()

if(TARGET snr_ple AND SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
  add_executable(snr-ple-export-test EXCLUDE_FROM_ALL tests/ple_export_test.cpp)
  target_compile_options(snr-ple-export-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_link_options(snr-ple-export-test PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-ple-export-test PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-ple-export-test PRIVATE snr_ple)
  add_dependencies(snr-ple-export-test snr-ple-export)
  add_test(NAME snr_ple_export COMMAND snr-ple-export-test "$<TARGET_FILE:snr-ple-export>")
  set_tests_properties(snr_ple_export PROPERTIES TIMEOUT 60)
endif()

# The block worker needs the three stages below, so it also enables them.
option(SNR_BLOCK "Build the experimental worker of the first blocks" OFF)

# Only the block worker uses these stages, so the default build and tests leave
# them out. They need a GGML that provides ggml_gated_delta_net_ext().
option(SNR_LINEAR_ATTN "Build the experimental linear-attention stages" OFF)
option(SNR_MOE "Build the experimental mixture-of-experts stage" OFF)

# Also for the block worker. It needs a GGML that provides ggml_top_k_mask().
option(SNR_FULL_ATTN "Build the experimental full-attention (QSA) stage" OFF)

# The stages find their block in the model metadata in the same way.
if(SNR_LINEAR_ATTN OR SNR_MOE OR SNR_BLOCK OR SNR_FULL_ATTN)
  add_library(snrroster STATIC block_roster.cpp)
  target_compile_features(snrroster PUBLIC cxx_std_20)
  target_compile_options(snrroster PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_include_directories(snrroster PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../include")
  target_link_libraries(snrroster PUBLIC ggml snrffnprotocol)
endif()

if(SNR_LINEAR_ATTN OR SNR_BLOCK)
  add_library(snrlinear STATIC linear_attn.cpp)
  target_compile_features(snrlinear PUBLIC cxx_std_20)
  target_compile_options(snrlinear PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_include_directories(snrlinear PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../include")
  target_link_libraries(snrlinear PUBLIC snrroster ggml snrffnprotocol)

  if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
    add_executable(snr-linear-attn-test tests/linear_attn_test.cpp)
    target_compile_options(snr-linear-attn-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(snr-linear-attn-test PRIVATE snrlinear)
    add_test(NAME snr_linear_attn COMMAND snr-linear-attn-test)
    set_tests_properties(snr_linear_attn PROPERTIES TIMEOUT 30)
  endif()
endif()

if(SNR_FULL_ATTN OR SNR_BLOCK)
  add_library(snrfullattn STATIC full_attn.cpp weight_shards.cpp)
  target_compile_features(snrfullattn PUBLIC cxx_std_20)
  target_compile_options(snrfullattn PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_include_directories(snrfullattn PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../include")
  target_link_libraries(snrfullattn PUBLIC snrroster ggml snrffnprotocol)

  if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
    add_executable(snr-full-attn-test tests/full_attn_test.cpp)
    target_compile_options(snr-full-attn-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(snr-full-attn-test PRIVATE snrfullattn)
    add_test(NAME snr_full_attn COMMAND snr-full-attn-test)
  endif()

  # Scalar check of the QSA selection: validation only, no worker links it.
  add_library(snrselection STATIC EXCLUDE_FROM_ALL selection_oracle.cpp)
  target_compile_options(snrselection PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_link_libraries(snrselection PUBLIC snrfullattn)

  add_executable(snr-qsa-check EXCLUDE_FROM_ALL qsa_check.cpp)
  target_compile_options(snr-qsa-check PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_link_libraries(snr-qsa-check PRIVATE snrselection)
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(snr-qsa-check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  endif()

  if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
    add_executable(snr-qsa-boundary-test tests/qsa_boundary_test.cpp)
    target_compile_options(snr-qsa-boundary-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(snr-qsa-boundary-test PRIVATE snrselection)
    add_dependencies(snr-qsa-boundary-test snr-qsa-check)
    add_test(NAME snr_qsa_boundary COMMAND snr-qsa-boundary-test "$<TARGET_FILE:snr-qsa-check>")
  endif()
endif()

# Also used by the block worker only, and independent of the linear attention.
if(SNR_MOE OR SNR_BLOCK)
  add_library(snrmoe STATIC moe.cpp)
  target_compile_features(snrmoe PUBLIC cxx_std_20)
  target_compile_options(snrmoe PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_include_directories(snrmoe PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../include")
  target_link_libraries(snrmoe PUBLIC snrroster ggml snrffnprotocol)

  if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
    add_executable(snr-moe-test tests/moe_test.cpp)
    target_compile_options(snr-moe-test PRIVATE -Wall -Wextra -Wno-unused-parameter)
    target_link_libraries(snr-moe-test PRIVATE snrmoe)
    add_test(NAME snr_moe COMMAND snr-moe-test)
    set_tests_properties(snr_moe PROPERTIES TIMEOUT 30)
  endif()
endif()

if(SNR_BLOCK)
  # The memory plan and the checks of a CUDA run, without CUDA, so that a test can run them.
  add_library(snrblockplan STATIC block_plan.cpp device_preflight.cpp)
  target_compile_features(snrblockplan PUBLIC cxx_std_20)
  set_target_properties(snrblockplan PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_options(snrblockplan PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
  target_link_libraries(snrblockplan PUBLIC snrblockprotocol snrfullattn)

  add_executable(snr-block-server block_server.cpp ../../client/snr/hc.cpp)
  target_compile_features(snr-block-server PRIVATE cxx_std_20)
  set_target_properties(snr-block-server PROPERTIES CXX_EXTENSIONS OFF)
  target_compile_options(snr-block-server PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
  target_link_libraries(snr-block-server PRIVATE snrblockplan snrlinear snrmoe)
  if(SNR_CUDA)
    target_compile_definitions(snr-block-server PRIVATE SNR_CUDA=1)
  endif()
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(snr-block-server PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  endif()

  # The common directory defines the test program, which must be built explicitly.
  if(SNR_BUILD_TESTS AND (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR OR SPEARKA_BUILD_TESTS))
    add_test(NAME snr_block_protocol COMMAND snr-block-protocol-test)
    set_tests_properties(snr_block_protocol PROPERTIES TIMEOUT 30)
    add_test(NAME snr_block_server COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/block_server_test.py" "$<TARGET_FILE:snr-block-server>")
    set_tests_properties(snr_block_server PROPERTIES TIMEOUT 120)

    # Fixed answers replace the driver: this test uses no device, even in a CUDA build.
    add_executable(snr-device-preflight-test tests/device_preflight_test.cpp)
    target_compile_options(snr-device-preflight-test PRIVATE -Wall -Wextra)
    target_link_libraries(snr-device-preflight-test PRIVATE snrblockplan)
    add_test(NAME snr_device_preflight COMMAND snr-device-preflight-test)
  endif()
endif()
