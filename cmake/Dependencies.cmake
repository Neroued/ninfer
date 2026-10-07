find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
if(NINFER_ENABLE_DISTRIBUTED)
  find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl REQUIRED)
  add_library(ninfer::nccl UNKNOWN IMPORTED GLOBAL)
  set_target_properties(ninfer::nccl PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
endif()
if(NOT WIN32)
  # Linux dependencies: hwloc (CPU topology) and liburing (direct file I/O)
  # are Linux-only facilities; see src/core/cpu and src/core/io. Windows
  # counterparts are cpu/system_win.cpp and io/file_win.cpp.
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(HWLOC REQUIRED IMPORTED_TARGET hwloc>=2.5)
  pkg_check_modules(URING REQUIRED IMPORTED_TARGET liburing>=2.5)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)

if(NINFER_BUILD_ENGINE)
  find_package(JPEG REQUIRED)
  if(WIN32)
    # --- FFmpeg (Windows, vcpkg) ---------------------------------------------
    # Dependencies are declared in vcpkg.json; the vcpkg toolchain (activated via
    # -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake) provides
    # the Find modules.  See README for setup instructions.
    find_package(FFMPEG REQUIRED)
    message(STATUS "FFmpeg: ${FFMPEG_VERSION}")
    if(NOT TARGET PkgConfig::FFMPEG)
      add_library(PkgConfig::FFMPEG INTERFACE IMPORTED)
      set_target_properties(PkgConfig::FFMPEG PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${FFMPEG_INCLUDE_DIRS}")
      # FFMPEG_LIBRARIES from select_library_configurations may contain
      # optimized/debug keywords; target_link_libraries handles them correctly.
      target_link_libraries(PkgConfig::FFMPEG INTERFACE ${FFMPEG_LIBRARIES})
    endif()
  else()
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
      libavformat libavcodec libavutil libswscale)
  endif()
  add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
  add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)
endif()

if(NINFER_BUILD_PRODUCT_SUPPORT)
  add_library(ninfer::toml INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::toml INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)
  target_compile_features(ninfer::toml INTERFACE cxx_std_17)

  if(WIN32)
    # --- libcurl (Windows, vcpkg) ------------------------------------------
    # vcpkg installs curl with Schannel (SSPI) TLS; see vcpkg.json.
    find_package(CURL REQUIRED)
    message(STATUS "libcurl: ${CURL_VERSION_STRING}")
    if(NOT TARGET PkgConfig::LIBCURL)
      add_library(PkgConfig::LIBCURL INTERFACE IMPORTED)
      set_target_properties(PkgConfig::LIBCURL PROPERTIES
        INTERFACE_LINK_LIBRARIES CURL::libcurl)
    endif()
  else()
    # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
    # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
  endif()
  add_library(ninfer::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
