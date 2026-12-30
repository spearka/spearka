# Opt-in reference for the block-0 evidence. This is a separate project: no other
# SNR or SPEARKA build includes it, and it links no SNR hyper-connection,
# attention or MoE code.
cmake_minimum_required(VERSION 3.18)
project(snr_block_reference VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(SNR_TOKENIZER_ROOT "" CACHE PATH "Pinned qwen4exp llama.cpp root, with its shared libraries in build/bin")
if(NOT EXISTS "${SNR_TOKENIZER_ROOT}/include/llama.h" OR
   NOT EXISTS "${SNR_TOKENIZER_ROOT}/src/models/qwen4exp.cpp")
  message(FATAL_ERROR "Set -DSNR_TOKENIZER_ROOT=/path/to/llama.cpp with qwen4exp support")
endif()

find_library(SNR_REFERENCE_LLAMA NAMES llama
  PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
find_library(SNR_REFERENCE_GGML_BASE NAMES ggml-base
  PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)
find_library(SNR_REFERENCE_GGML NAMES ggml
  PATHS "${SNR_TOKENIZER_ROOT}/build/bin" NO_DEFAULT_PATH REQUIRED)

# Only the errors and file functions of spearkacommon are used. When imported, that
# target is visible in its own directory only, so it comes through snrffnprotocol.
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../common/snr"
                 "${CMAKE_CURRENT_BINARY_DIR}/snr-common" EXCLUDE_FROM_ALL)

add_executable(snr-block-reference block_reference.cpp)
target_compile_features(snr-block-reference PRIVATE cxx_std_20)
target_compile_options(snr-block-reference PRIVATE -Wall -Wextra)
target_include_directories(snr-block-reference SYSTEM PRIVATE
  "${SNR_TOKENIZER_ROOT}/include" "${SNR_TOKENIZER_ROOT}/ggml/include")

# The other GGML libraries are siblings of libllama: use a transitive RPATH.
target_link_options(snr-block-reference PRIVATE -Wl,--disable-new-dtags)
set_target_properties(snr-block-reference PROPERTIES
  BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
target_link_libraries(snr-block-reference PRIVATE snrffnprotocol
  ${SNR_REFERENCE_LLAMA} ${SNR_REFERENCE_GGML} ${SNR_REFERENCE_GGML_BASE})

# Greedy generation with the original model. It shares only the generation loop with the client.
add_executable(snr-generate-reference EXCLUDE_FROM_ALL generate_reference.cpp)
target_compile_features(snr-generate-reference PRIVATE cxx_std_20)
target_compile_options(snr-generate-reference PRIVATE -Wall -Wextra)
target_include_directories(snr-generate-reference SYSTEM PRIVATE
  "${SNR_TOKENIZER_ROOT}/include" "${SNR_TOKENIZER_ROOT}/ggml/include")
target_link_options(snr-generate-reference PRIVATE -Wl,--disable-new-dtags)
set_target_properties(snr-generate-reference PROPERTIES
  BUILD_RPATH "${SNR_TOKENIZER_ROOT}/build/bin")
target_link_libraries(snr-generate-reference PRIVATE snrgeneration
  ${SNR_REFERENCE_LLAMA} ${SNR_REFERENCE_GGML_BASE})

# The refused options only: a real run needs the model.
enable_testing()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME snr_generate_reference COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_reference_test.py"
  "$<TARGET_FILE:snr-generate-reference>")
set_tests_properties(snr_generate_reference PROPERTIES TIMEOUT 60)
add_test(NAME snr_block_reference_options COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/block_reference_test.py"
  "$<TARGET_FILE:snr-block-reference>")
set_tests_properties(snr_block_reference_options PROPERTIES TIMEOUT 60)
