file(GLOB sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/sp_*.cpp)

add_library(spearkacommon STATIC ${sources})
target_include_directories(spearkacommon PUBLIC ${CMAKE_SOURCE_DIR}/src/include)
target_compile_definitions(spearkacommon PUBLIC _GNU_SOURCE)
target_compile_definitions(spearkacommon PRIVATE SPEARKA_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
target_compile_options(spearkacommon PRIVATE ${SPEARKA_WARNINGS})
target_link_libraries(spearkacommon PUBLIC
  PkgConfig::CURL PkgConfig::PCRE2 PkgConfig::SQLITE3 PkgConfig::LIBXML2
  PkgConfig::OPENSSL Threads::Threads m)

# libcurl links against zlib but exposes no pkg-config module for it, and the
# build sysroot carries only the runtime libz (no zlib.h), so find_package
# (ZLIB) cannot locate it and a bare -lz is not on every target's search path.
# The sources include no zlib header; zlib is only a link-time dependency of
# curl. Locate the library at configure time, in the same directory as the
# libcurl the build already resolved, and carry its full path in the public
# closure, so every target that links spearkacommon resolves libz.

find_library(SPEARKA_ZLIB_LIBRARY NAMES z libz
  HINTS "${PKG_CONFIG_LIBDIR}" ENV LIBRARY_PATH
  PATHS ENV LIBRARY_PATH NO_DEFAULT_PATH)

if(NOT SPEARKA_ZLIB_LIBRARY)
  get_filename_component(SPEARKA_CURL_DIR "${pkgcfg_lib_CURL_curl}" DIRECTORY)
  find_library(SPEARKA_ZLIB_LIBRARY NAMES z libz HINTS "${SPEARKA_CURL_DIR}")
endif()

if(SPEARKA_ZLIB_LIBRARY)
  target_link_libraries(spearkacommon PUBLIC "${SPEARKA_ZLIB_LIBRARY}")
else()
  message(WARNING "zlib not found; a shared libcurl link may not resolve libz")
endif()

# The static libxml2 pulls in its private dependencies -- ICU for the encoding
# converters and liblzma for xz -- but its pkg-config module lists them only as
# Libs.private, which CMake does not add when the library is linked by full
# path. Link them the same way: locate each in the sysroot's library directory
# and carry the full path in the public closure. liblzma ships as a runtime
# .so.5 with no development symlink, so it is found by name there too.

get_filename_component(SPEARKA_SYSLIB_DIR "${pkgcfg_lib_LIBXML2_xml2}" DIRECTORY)

foreach(SPEARKA_XML2_LIB icuuc icui18n icudata lzma)
  find_library(SPEARKA_XML2_${SPEARKA_XML2_LIB} NAMES ${SPEARKA_XML2_LIB}
    HINTS "${SPEARKA_SYSLIB_DIR}" PATHS "${SPEARKA_SYSLIB_DIR}" NO_DEFAULT_PATH)
  if(NOT SPEARKA_XML2_${SPEARKA_XML2_LIB})
    find_library(SPEARKA_XML2_${SPEARKA_XML2_LIB} NAMES ${SPEARKA_XML2_LIB}
      HINTS /usr/lib/x86_64-linux-gnu)
  endif()

  # liblzma ships only as a runtime .so.5 with no development symlink, so
  # find_library by the bare name misses it; fall back to the versioned soname.
  if(NOT SPEARKA_XML2_${SPEARKA_XML2_LIB} AND SPEARKA_XML2_LIB STREQUAL "lzma")
    foreach(SPEARKA_LZMA_SONAME liblzma.so.5 liblzma.so.5.4.5)
      find_library(SPEARKA_XML2_lzma NAMES ${SPEARKA_LZMA_SONAME}
        HINTS /usr/lib/x86_64-linux-gnu "${SPEARKA_SYSLIB_DIR}")
      if(SPEARKA_XML2_lzma)
        break()
      endif()
    endforeach()
  endif()

  if(SPEARKA_XML2_${SPEARKA_XML2_LIB})
    target_link_libraries(spearkacommon PUBLIC "${SPEARKA_XML2_${SPEARKA_XML2_LIB}}")
  else()
    message(WARNING "${SPEARKA_XML2_LIB} not found; a static libxml2 link may not resolve it")
  endif()
endforeach()

if(SPEARKA_GC)
  target_link_libraries(spearkacommon PUBLIC PkgConfig::BDWGC)
else()
  target_compile_definitions(spearkacommon PUBLIC SP_NO_GC)
endif()

add_subdirectory(tests)
