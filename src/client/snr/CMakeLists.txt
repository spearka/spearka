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

set(SNR_TOKENIZER_ROOT "" CACHE PATH "Optional compatible qwen4exp llama.cpp build root (client tokenizer only)")
if(SNR_TOKENIZER_ROOT)
  find_library(SNR_TOKENIZER_LIBRARY NAMES llama PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
  find_library(SNR_TOKENIZER_GGML_LIBRARY NAMES ggml-base PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
  add_executable(snr-token-client token_client.cpp)
  target_compile_features(snr-token-client PRIVATE cxx_std_20)
  target_compile_options(snr-token-client PRIVATE -Wall -Wextra -Wno-unused-parameter)
  # The compatible GGML dependencies are siblings of libllama. Use transitive
  # RPATH for this explicitly selected development build.
  target_link_options(snr-token-client PRIVATE -Wl,--disable-new-dtags)
  set_target_properties(snr-token-client PROPERTIES
    BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
  target_include_directories(snr-token-client PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/../../include" "${SNR_TOKENIZER_ROOT}/include"
    "${SNR_TOKENIZER_ROOT}/ggml/include")
  target_link_libraries(snr-token-client PRIVATE snrffnprotocol ${SNR_TOKENIZER_LIBRARY}
    ${SNR_TOKENIZER_GGML_LIBRARY})
  if(DEFINED SPEARKA_BIN_DIR)
    set_target_properties(snr-token-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SPEARKA_BIN_DIR}")
  elseif(DEFINED SNR_STANDALONE_BIN_DIR)
    set_target_properties(snr-token-client PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${SNR_STANDALONE_BIN_DIR}")
  endif()
endif()
