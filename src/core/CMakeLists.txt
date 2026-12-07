add_library(ninfer_base STATIC
  hash.cpp
  log.cpp
  config.cpp
  json/json.cpp
  cpu/system.cpp
  cpu/task_pool.cpp)
target_link_libraries(ninfer_base
  PUBLIC ninfer_headers Threads::Threads
  PRIVATE ninfer_yyjson ninfer::xxhash ninfer::toml PkgConfig::HWLOC ninfer_third_party_spdlog)
ninfer_apply_warnings(ninfer_base)

add_library(ninfer_io STATIC
  io/file.cpp
  io/read_queue.cpp)
target_link_libraries(ninfer_io
  PUBLIC ninfer_base
  PRIVATE $<$<BOOL:${NINFER_HAS_LIBURING}>:PkgConfig::URING>)
target_compile_definitions(ninfer_io PRIVATE NINFER_HAS_LIBURING=${NINFER_HAS_LIBURING})
ninfer_apply_warnings(ninfer_io)

add_library(ninfer_weight_meta STATIC
  tensor.cpp
  layout.cpp
  weight_view.cpp
  weight_bank.cpp
  nf4.cpp
  execution_arena.cpp)
target_link_libraries(ninfer_weight_meta
  PUBLIC ninfer_base ninfer_context)
ninfer_apply_warnings(ninfer_weight_meta)
