add_subdirectory(embed)
add_subdirectory(spearka-embed-server)

spearka_component(server)

# SNR is experimental and must not change the default build or current inference service.
if(SPEARKA_BUILD_SNR)
  add_subdirectory(snr)
endif()

add_subdirectory(tests)
