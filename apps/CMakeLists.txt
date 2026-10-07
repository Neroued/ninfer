# Embed an activeCodePage=UTF-8 manifest so the MSVC CRT hands apps UTF-8 argv on
# Windows instead of the legacy ANSI code page (breaks non-ASCII --prompt/paths).
# The manifest is appended after each add_executable via target_sources; CMake's
# MSVC rule recognizes .manifest sources and merges them into the default manifest.
if(WIN32 AND MSVC)
  set(NINFER_APP_MANIFEST ${CMAKE_CURRENT_SOURCE_DIR}/windows-utf8.manifest)
endif()

add_executable(ninfer
  cli/main.cpp
  cli/options.cpp)
ninfer_internal_includes(ninfer)
target_link_libraries(ninfer PRIVATE
  ninfer_engine
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input)
if(WIN32 AND MSVC)
  target_sources(ninfer PRIVATE ${NINFER_APP_MANIFEST})
endif()

if(NINFER_ENABLE_DISTRIBUTED)
  add_executable(ninfer-worker worker/main.cpp)
  ninfer_internal_includes(ninfer-worker)
  target_link_libraries(ninfer-worker PRIVATE ninfer_engine ninfer_runtime_distributed)
endif()

add_executable(ninfer-serve serve/main.cpp)
ninfer_internal_includes(ninfer-serve)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve ninfer_product_logging)
if(WIN32 AND MSVC)
  target_sources(ninfer-serve PRIVATE ${NINFER_APP_MANIFEST})
endif()

add_executable(ninfer-perplexity
  perplexity/main.cpp
  perplexity/options.cpp
  perplexity/report.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(ninfer-perplexity)
target_link_libraries(ninfer-perplexity PRIVATE
  ninfer_engine ninfer_product_config ninfer_product_logging ninfer::json)
if(WIN32 AND MSVC)
  target_sources(ninfer-perplexity PRIVATE ${NINFER_APP_MANIFEST})
endif()
