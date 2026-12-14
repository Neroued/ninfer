find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(HWLOC REQUIRED IMPORTED_TARGET hwloc>=2.5)
pkg_check_modules(URING IMPORTED_TARGET liburing>=2.5)
if(URING_FOUND)
  set(NINFER_HAS_LIBURING 1)
else()
  set(NINFER_HAS_LIBURING 0)
endif()

add_library(ninfer_yyjson STATIC "${PROJECT_SOURCE_DIR}/third_party/yyjson/yyjson.c")
target_include_directories(ninfer_yyjson SYSTEM PUBLIC "${PROJECT_SOURCE_DIR}/third_party/yyjson")

add_library(ninfer_utf8proc STATIC "${PROJECT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c")
target_include_directories(ninfer_utf8proc SYSTEM PUBLIC "${PROJECT_SOURCE_DIR}/third_party/utf8proc")

add_library(ninfer::doctest INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::doctest SYSTEM INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/doctest")

add_library(ninfer::xxhash INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::xxhash SYSTEM INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/xxhash")
target_compile_definitions(ninfer::xxhash INTERFACE XXH_INLINE_ALL)

add_library(ninfer::toml INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::toml SYSTEM INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/tomlplusplus")

add_subdirectory(third_party/spdlog EXCLUDE_FROM_ALL)
add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)
add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)

add_library(ninfer_third_party_llhttp STATIC
  "${PROJECT_SOURCE_DIR}/third_party/llhttp/llhttp.c"
  "${PROJECT_SOURCE_DIR}/third_party/llhttp/api.c"
  "${PROJECT_SOURCE_DIR}/third_party/llhttp/http.c"
)
target_include_directories(ninfer_third_party_llhttp SYSTEM PUBLIC
  "${PROJECT_SOURCE_DIR}/third_party/llhttp"
)

add_library(ninfer::asio INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::asio SYSTEM INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/asio/include"
)
target_compile_definitions(ninfer::asio INTERFACE
  ASIO_STANDALONE
  ASIO_SEPARATE_COMPILATION
  ASIO_NO_DEPRECATED
  ASIO_DISABLE_IO_URING
)

add_library(ninfer::unordered_dense INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::unordered_dense SYSTEM INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/unordered_dense/include"
)

add_library(ninfer_internal_containers INTERFACE)
target_include_directories(ninfer_internal_containers INTERFACE
  "${PROJECT_SOURCE_DIR}/src/core/internal"
)
target_link_libraries(ninfer_internal_containers INTERFACE ninfer::unordered_dense)

if(NINFER_HAS_GPU)
  if(COMMAND ninfer_target_configure_dependencies)
    ninfer_target_configure_dependencies()
  else()
    message(FATAL_ERROR
      "GPU target '${NINFER_TARGET}' must define ninfer_target_configure_dependencies()")
  endif()
endif()

find_package(JPEG REQUIRED)
find_package(PNG REQUIRED)
pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
  libavformat libavcodec libavutil libswscale)

# HTTP parse and body-limit failures precede the application handler.
cmake_language(DEFER CALL target_link_libraries ninfer_net PRIVATE ninfer_protocol)
