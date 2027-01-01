# Standalone SNR uses the same error and memory runtime as the harness.
# Reuse an already built common library rather than maintaining a second one.
if(NOT TARGET spearkacommon)
  set(SNR_COMMON_LIBRARY "${CMAKE_CURRENT_SOURCE_DIR}/../../../build/src/common/libspearkacommon.a"
      CACHE FILEPATH "Common library from a SPEARKA harness build")
  if(NOT EXISTS "${SNR_COMMON_LIBRARY}")
    message(FATAL_ERROR "Build spearkacommon first or set SNR_COMMON_LIBRARY")
  endif()
  add_library(spearkacommon STATIC IMPORTED)
  set_target_properties(spearkacommon PROPERTIES IMPORTED_LOCATION "${SNR_COMMON_LIBRARY}")
  find_package(Threads REQUIRED)
  find_library(SNR_GC_LIBRARY NAMES gc libgc.so.1 REQUIRED)
  find_library(SNR_CRYPTO_LIBRARY NAMES crypto libcrypto.so.3 REQUIRED)
  find_library(SNR_SSL_LIBRARY NAMES ssl libssl.so.3 REQUIRED)
  find_library(SNR_CURL_LIBRARY NAMES curl libcurl.so.4 REQUIRED)
  find_library(SNR_PCRE_LIBRARY NAMES pcre2-8 libpcre2-8.so.0 REQUIRED)
  find_library(SNR_SQLITE_LIBRARY NAMES sqlite3 libsqlite3.so.0 REQUIRED)
  find_library(SNR_XML_LIBRARY NAMES xml2 libxml2.so.2 REQUIRED)
  target_link_libraries(spearkacommon INTERFACE Threads::Threads
      ${SNR_GC_LIBRARY} ${SNR_CRYPTO_LIBRARY} ${SNR_SSL_LIBRARY} ${SNR_CURL_LIBRARY}
      ${SNR_PCRE_LIBRARY} ${SNR_SQLITE_LIBRARY} ${SNR_XML_LIBRARY} ${CMAKE_DL_LIBS} m)
endif()
add_library(snrffnprotocol STATIC ffn.cpp)
target_include_directories(snrffnprotocol PUBLIC "${CMAKE_CURRENT_LIST_DIR}/../../include")
target_compile_features(snrffnprotocol PUBLIC cxx_std_20)
target_compile_options(snrffnprotocol PRIVATE -Wall -Wextra)
target_link_libraries(snrffnprotocol PUBLIC spearkacommon)

# Built on request only. The protocol and its test need neither GGML nor a model.
add_library(snrblockprotocol STATIC EXCLUDE_FROM_ALL block.cpp)
target_compile_options(snrblockprotocol PRIVATE -Wall -Wextra)
target_link_libraries(snrblockprotocol PUBLIC snrffnprotocol)
add_executable(snr-block-protocol-test EXCLUDE_FROM_ALL tests/block_test.cpp)
target_compile_options(snr-block-protocol-test PRIVATE -Wall -Wextra)
target_link_libraries(snr-block-protocol-test PRIVATE snrblockprotocol)

# The generation loop, common to the client and to the llama.cpp reference. It needs no model.
add_library(snrgeneration STATIC EXCLUDE_FROM_ALL generation.cpp)
target_compile_options(snrgeneration PRIVATE -Wall -Wextra)
target_link_libraries(snrgeneration PUBLIC snrffnprotocol)
add_executable(snr-generation-test EXCLUDE_FROM_ALL tests/generation_test.cpp)
target_compile_options(snr-generation-test PRIVATE -Wall -Wextra)
target_link_libraries(snr-generation-test PRIVATE snrgeneration)

add_executable(snr-speculative-test EXCLUDE_FROM_ALL tests/speculative_test.cpp)
target_compile_options(snr-speculative-test PRIVATE -Wall -Wextra)
target_link_libraries(snr-speculative-test PRIVATE snrgeneration snrblockprotocol)

add_executable(snr-long-context-test EXCLUDE_FROM_ALL tests/long_context_test.cpp)
target_compile_options(snr-long-context-test PRIVATE -Wall -Wextra)
target_link_libraries(snr-long-context-test PRIVATE snrblockprotocol)

add_executable(snr-idle-session-test EXCLUDE_FROM_ALL tests/idle_session_test.cpp)
target_compile_options(snr-idle-session-test PRIVATE -Wall -Wextra)
target_link_libraries(snr-idle-session-test PRIVATE snrblockprotocol)
