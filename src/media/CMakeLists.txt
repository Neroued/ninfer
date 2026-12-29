add_library(ninfer_media STATIC
  acquire.cpp
  decode/audio.cpp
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
