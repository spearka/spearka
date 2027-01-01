cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(snr_client VERSION 0.1.0 LANGUAGES CXX)
endif()

add_executable(snr-client client.cpp)
target_compile_features(snr-client PRIVATE cxx_std_20)
set_target_properties(snr-client PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(snr-client PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_compile_options(snr-client PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)

if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
elseif(DEFINED SNR_STANDALONE_BIN_DIR)
  set_target_properties(snr-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
endif()

if(NOT TARGET snrffnprotocol)
  add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../common/snr"
                   "${CMAKE_CURRENT_BINARY_DIR}/snr-common")
endif()
add_executable(snr-ffn-client ffn_client.cpp)
target_link_libraries(snr-ffn-client PRIVATE snrffnprotocol)
target_compile_features(snr-ffn-client PRIVATE cxx_std_20)
set_target_properties(snr-ffn-client PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(snr-ffn-client PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_compile_options(snr-ffn-client PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
if(DEFINED SPEARKA_BIN_DIR)
  set_target_properties(snr-ffn-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
elseif(DEFINED SNR_STANDALONE_BIN_DIR)
  set_target_properties(snr-ffn-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
endif()

set(SNR_TOKENIZER_ROOT "" CACHE PATH "Optional compatible qwen4exp llama.cpp build root (client tokenizer and hyper-connections)")
if(SNR_TOKENIZER_ROOT)
  find_library(SNR_TOKENIZER_LIBRARY NAMES llama PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
  find_library(SNR_TOKENIZER_GGML_LIBRARY NAMES ggml-base PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
  # Native RAG encoder uses the same pinned shared llama/GGML implementation.
  add_executable(spearka-embed-native EXCLUDE_FROM_ALL embedding_native.cpp)
  target_compile_features(spearka-embed-native PRIVATE cxx_std_20)
  target_compile_options(spearka-embed-native PRIVATE -Wall -Wextra)
  target_include_directories(spearka-embed-native SYSTEM PRIVATE
    "${SNR_TOKENIZER_ROOT}/include" "${SNR_TOKENIZER_ROOT}/ggml/include"
    "${SNR_TOKENIZER_ROOT}/vendor")
  target_link_libraries(spearka-embed-native PRIVATE ${SNR_TOKENIZER_LIBRARY} ${SNR_TOKENIZER_GGML_LIBRARY})
  target_link_options(spearka-embed-native PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(spearka-embed-native PROPERTIES BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(spearka-embed-native PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  elseif(DEFINED SNR_STANDALONE_BIN_DIR)
    set_target_properties(spearka-embed-native PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
  endif()

  add_library(snrtext STATIC EXCLUDE_FROM_ALL text.cpp)
  target_compile_features(snrtext PUBLIC cxx_std_20)
  target_compile_options(snrtext PRIVATE -Wall -Wextra -Wno-unused-parameter)
  target_include_directories(snrtext PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/../../include" "${SNR_TOKENIZER_ROOT}/include"
    "${SNR_TOKENIZER_ROOT}/ggml/include")
  target_link_libraries(snrtext PUBLIC snrffnprotocol ${SNR_TOKENIZER_LIBRARY}
    ${SNR_TOKENIZER_GGML_LIBRARY})

  add_executable(snr-token-client token_client.cpp)
  target_compile_features(snr-token-client PRIVATE cxx_std_20)
  target_compile_options(snr-token-client PRIVATE -Wall -Wextra -Wno-unused-parameter)
  # The compatible GGML dependencies are siblings of libllama. Use transitive
  # RPATH for this explicitly selected development build.
  target_link_options(snr-token-client PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-token-client PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-token-client PRIVATE snrtext)
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(snr-token-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  elseif(DEFINED SNR_STANDALONE_BIN_DIR)
    set_target_properties(snr-token-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
  endif()

  # The hyper-connection operations exist only in the GGML of the qwen4exp tree,
  # so link its CPU library and not the GGML of the worker build.
  find_library(SNR_TOKENIZER_GGML_CPU_LIBRARY NAMES ggml-cpu PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
  add_library(snrhc STATIC EXCLUDE_FROM_ALL hc.cpp)
  target_compile_features(snrhc PUBLIC cxx_std_20)
  target_compile_options(snrhc PRIVATE -Wall -Wextra)
  target_include_directories(snrhc PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/../../include" "${SNR_TOKENIZER_ROOT}/ggml/include")
  target_link_libraries(snrhc PUBLIC snrffnprotocol ${SNR_TOKENIZER_GGML_CPU_LIBRARY}
    ${SNR_TOKENIZER_GGML_LIBRARY})

  # It needs a private weight package, so it is not registered as a test.
  add_executable(snr-hc-verify EXCLUDE_FROM_ALL hc_verify.cpp)
  target_compile_options(snr-hc-verify PRIVATE -Wall -Wextra)
  target_link_options(snr-hc-verify PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-hc-verify PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-hc-verify PRIVATE snrhc)

  # The n-gram hash embedding, on the same GGML.
  add_library(snr_ple STATIC EXCLUDE_FROM_ALL ple.cpp)
  target_compile_features(snr_ple PUBLIC cxx_std_20)
  target_compile_options(snr_ple PRIVATE -Wall -Wextra)
  target_include_directories(snr_ple PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/../../include" "${SNR_TOKENIZER_ROOT}/ggml/include")
  target_link_libraries(snr_ple PUBLIC snrffnprotocol ${SNR_TOKENIZER_GGML_CPU_LIBRARY}
    ${SNR_TOKENIZER_GGML_LIBRARY})

  # It needs private packages, so it is not registered as a test.
  add_executable(snr-ple-verify EXCLUDE_FROM_ALL ple_verify.cpp)
  target_compile_options(snr-ple-verify PRIVATE -Wall -Wextra)
  target_link_options(snr-ple-verify PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-ple-verify PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-ple-verify PRIVATE snr_ple)

  # The output head, on the same GGML.
  add_library(snrhead STATIC EXCLUDE_FROM_ALL head.cpp projection.cpp)
  target_compile_features(snrhead PUBLIC cxx_std_20)
  target_compile_options(snrhead PRIVATE -Wall -Wextra)
  target_include_directories(snrhead PUBLIC
    "${CMAKE_CURRENT_LIST_DIR}/../../include" "${SNR_TOKENIZER_ROOT}/ggml/include")
  target_link_libraries(snrhead PUBLIC snrffnprotocol ${SNR_TOKENIZER_GGML_CPU_LIBRARY}
    ${SNR_TOKENIZER_GGML_LIBRARY})

  # Only libggml-cuda comes from this other build of the same sources. All the CPU operations keep
  # the libraries of SNR_TOKENIZER_ROOT/build, whose directory is first in the BUILD_RPATH below.
  set(SNR_HEAD_CUDA_BUILD "" CACHE PATH "Optional second build of SNR_TOKENIZER_ROOT, with GGML_CUDA=ON, for the output head")
  if(SNR_HEAD_CUDA_BUILD)
    get_filename_component(SNR_HEAD_CUDA_REAL "${SNR_HEAD_CUDA_BUILD}" REALPATH)
    get_filename_component(SNR_HEAD_CPU_REAL "${SNR_TOKENIZER_ROOT}/build" REALPATH)
    get_filename_component(SNR_HEAD_SOURCE_REAL "${SNR_TOKENIZER_ROOT}" REALPATH)
    if(SNR_HEAD_CUDA_REAL STREQUAL SNR_HEAD_CPU_REAL)
      message(FATAL_ERROR "SNR_HEAD_CUDA_BUILD must not be the CPU build of SNR_TOKENIZER_ROOT")
    endif()
    if(NOT EXISTS "${SNR_HEAD_CUDA_REAL}/CMakeCache.txt")
      message(FATAL_ERROR "SNR_HEAD_CUDA_BUILD is not a CMake build directory")
    endif()
    file(STRINGS "${SNR_HEAD_CUDA_REAL}/CMakeCache.txt" SNR_HEAD_CUDA_SOURCE
      REGEX "^CMAKE_HOME_DIRECTORY:")
    string(REGEX REPLACE "^[^=]*=" "" SNR_HEAD_CUDA_SOURCE "${SNR_HEAD_CUDA_SOURCE}")
    get_filename_component(SNR_HEAD_CUDA_SOURCE "${SNR_HEAD_CUDA_SOURCE}" REALPATH)
    if(NOT SNR_HEAD_CUDA_SOURCE STREQUAL SNR_HEAD_SOURCE_REAL)
      message(FATAL_ERROR "SNR_HEAD_CUDA_BUILD is a build of ${SNR_HEAD_CUDA_SOURCE}, not of SNR_TOKENIZER_ROOT")
    endif()


    # Search again at each configuration, so that another build directory is not ignored.
    unset(SNR_HEAD_CUDA_LIBRARY CACHE)
    find_library(SNR_HEAD_CUDA_LIBRARY NAMES ggml-cuda PATHS "${SNR_HEAD_CUDA_REAL}/bin" NO_DEFAULT_PATH REQUIRED)
    target_compile_definitions(snrhead PRIVATE SNR_HEAD_CUDA=1)
    target_link_libraries(snrhead PUBLIC ${SNR_HEAD_CUDA_LIBRARY})
  endif()

  add_executable(snr-head-verify EXCLUDE_FROM_ALL head_verify.cpp)
  target_compile_options(snr-head-verify PRIVATE -Wall -Wextra)
  target_link_options(snr-head-verify PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-head-verify PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-head-verify PRIVATE snrhead)

  # The local half of the blocks, common to the two clients of the block worker.
  add_library(snrmodel STATIC EXCLUDE_FROM_ALL model.cpp
    ../../server/snr/block_roster.cpp ../../server/snr/linear_attn.cpp ../../server/snr/moe.cpp)
  target_compile_options(snrmodel PRIVATE -Wall -Wextra)
  target_link_libraries(snrmodel PUBLIC snrhc snr_ple snrblockprotocol)
  if(SNR_HEAD_CUDA_BUILD)
    target_compile_definitions(snrmodel PRIVATE SNR_HC_CUDA=1)
    target_link_libraries(snrmodel PUBLIC ${SNR_HEAD_CUDA_LIBRARY})
  endif()

  # The chat template of the model, run by the Jinja engine of the same tree. Its headers are not
  # an installed interface: only this library sees them.
  find_library(SNR_TOKENIZER_COMMON_LIBRARY NAMES llama-common PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
  add_library(snrconversation STATIC EXCLUDE_FROM_ALL conversation.cpp)
  target_compile_options(snrconversation PRIVATE -Wall -Wextra)
  target_include_directories(snrconversation SYSTEM PRIVATE "${SNR_TOKENIZER_ROOT}/common")
  target_link_libraries(snrconversation PUBLIC snrtext ${SNR_TOKENIZER_COMMON_LIBRARY})

  # Text generation: tokenizer, all the main blocks and output head.
  add_executable(snr-generate-client EXCLUDE_FROM_ALL generate_client.cpp)
  target_compile_options(snr-generate-client PRIVATE -Wall -Wextra)
  target_link_options(snr-generate-client PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-generate-client PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-generate-client PRIVATE snrmodel snrhead snrconversation snrtext snrgeneration)
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(snr-generate-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  elseif(DEFINED SNR_STANDALONE_BIN_DIR)
    set_target_properties(snr-generate-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
  endif()

  # Built on request only, like the block worker it talks to.
  add_executable(snr-block-client EXCLUDE_FROM_ALL block_client.cpp)
  target_compile_options(snr-block-client PRIVATE -Wall -Wextra)
  target_link_options(snr-block-client PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-block-client PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_link_libraries(snr-block-client PRIVATE snrmodel)
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(snr-block-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  elseif(DEFINED SNR_STANDALONE_BIN_DIR)
    set_target_properties(snr-block-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
  endif()

  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME snr_block_client COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/block_integration.py" "$<TARGET_FILE:snr-block-client>"
      "${CMAKE_CURRENT_SOURCE_DIR}/snr_ssh.py")
    set_tests_properties(snr_block_client PROPERTIES TIMEOUT 300)
    add_test(NAME snr_generation COMMAND snr-generation-test)
    add_test(NAME snr_speculative COMMAND snr-speculative-test)
    add_test(NAME snr_long_context COMMAND snr-long-context-test)
    add_test(NAME snr_idle_session COMMAND snr-idle-session-test)
    set_tests_properties(snr_idle_session PROPERTIES TIMEOUT 50)
    add_test(NAME snr_grouped_transport COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/grouped_transport_test.py")
    set_tests_properties(snr_generation PROPERTIES TIMEOUT 30)
    add_test(NAME snr_generate_client COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_integration.py" "$<TARGET_FILE:snr-generate-client>"
      "${CMAKE_CURRENT_SOURCE_DIR}/snr_ssh.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/../../server/snr/reference/compare_generation.py")
    set_tests_properties(snr_generate_client PROPERTIES TIMEOUT 300)
    add_test(NAME snr_owner COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/owner_integration.py")
    set_tests_properties(snr_owner PROPERTIES TIMEOUT 40)
    add_test(NAME snr_conversation COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/conversation_integration.py" "$<TARGET_FILE:snr-generate-client>"
      "${CMAKE_CURRENT_SOURCE_DIR}/snr_ssh.py"
      "${SNR_TOKENIZER_ROOT}/models/templates/Qwen4-35B-A3B.jinja")
    set_tests_properties(snr_conversation PROPERTIES TIMEOUT 300)
    add_test(NAME snr_check_generation COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_generation_test.py"
      "${CMAKE_CURRENT_SOURCE_DIR}/check_generation.py")
    set_tests_properties(snr_check_generation PROPERTIES TIMEOUT 120)
    add_executable(snr-hc-test EXCLUDE_FROM_ALL tests/hc_test.cpp)
    target_compile_options(snr-hc-test PRIVATE -Wall -Wextra)
    target_link_options(snr-hc-test PRIVATE -Wl,--disable-new-dtags)
    set_target_properties(snr-hc-test PROPERTIES
      BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
    target_link_libraries(snr-hc-test PRIVATE snrhc)
    add_test(NAME snr_hc COMMAND snr-hc-test)
    set_tests_properties(snr_hc PROPERTIES TIMEOUT 30)
    add_executable(snr-ple-test EXCLUDE_FROM_ALL tests/ple_test.cpp)
    target_compile_options(snr-ple-test PRIVATE -Wall -Wextra)
    target_link_options(snr-ple-test PRIVATE -Wl,--disable-new-dtags)
    set_target_properties(snr-ple-test PROPERTIES
      BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
    target_link_libraries(snr-ple-test PRIVATE snr_ple)
    add_test(NAME snr_ple COMMAND snr-ple-test)
    set_tests_properties(snr_ple PROPERTIES TIMEOUT 60)
    add_executable(snr-head-test EXCLUDE_FROM_ALL tests/head_test.cpp)
    target_compile_options(snr-head-test PRIVATE -Wall -Wextra)
    target_link_options(snr-head-test PRIVATE -Wl,--disable-new-dtags)
    set_target_properties(snr-head-test PROPERTIES
      BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
    target_link_libraries(snr-head-test PRIVATE snrhead)
    add_dependencies(snr-head-test snr-head-verify)
    add_test(NAME snr_head COMMAND snr-head-test "$<TARGET_FILE:snr-head-verify>")
    set_tests_properties(snr_head PROPERTIES TIMEOUT 60)
    if(SNR_HEAD_CUDA_BUILD)
      set(SNR_HEAD_TEST_DEVICE 0 CACHE STRING "CUDA device of the snr_head_cuda test")
      add_test(NAME snr_head_cuda COMMAND snr-head-test "$<TARGET_FILE:snr-head-verify>"
        --cuda "${SNR_HEAD_TEST_DEVICE}")
      set_tests_properties(snr_head_cuda PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    endif()
  endif()
endif()
