add_library(ninfer_media STATIC
  acquire.cpp
  decode/decode.cpp
  decode/jpeg.cpp
  decode/png.cpp
  decode/image_transform.cpp
)
target_include_directories(ninfer_media
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${PROJECT_SOURCE_DIR}/src"
)
target_link_libraries(ninfer_media PRIVATE PkgConfig::LIBCURL PkgConfig::FFMPEG JPEG::JPEG PNG::PNG)
ninfer_apply_warnings(ninfer_media)

if(NINFER_BUILD_TESTS)
  cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL target_link_libraries test_weight_meta
    PRIVATE ninfer_text)
  cmake_language(DEFER DIRECTORY "${PROJECT_SOURCE_DIR}" CALL target_sources test_media_decode
    PRIVATE "${PROJECT_SOURCE_DIR}/tests/unit_cpu/test_media_decode.cpp")
endif()
