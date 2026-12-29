add_library(ninfer_base STATIC
  hash.cpp
  log.cpp
  telemetry.cpp
  obs/types.cpp
  obs/collectors.cpp
  obs/json_codec.cpp
  obs/prometheus.cpp
  obs/format_pretty.cpp
  version.cpp
  config.cpp
  json/json.cpp
  cpu/system.cpp
  cpu/task_pool.cpp)
add_dependencies(ninfer_base ninfer_version_header)
target_include_directories(ninfer_base PRIVATE "${CMAKE_BINARY_DIR}/generated")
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
  q8_row.cpp
  execution_arena.cpp
  memory_planner.cpp
  buffer.cpp
  transfer.cpp)
target_link_libraries(ninfer_weight_meta
  PUBLIC ninfer_base ninfer_context)
ninfer_apply_warnings(ninfer_weight_meta)

if(NINFER_HAS_GPU)
  # L1-internal GPU runtime bridge interface: linked strictly PRIVATE by L1 GPU targets and
  # low-level GPU tests/benches. Never exposed to L2 models, L3 context, L4 engine, or L5 serve/router.
  add_library(ninfer_gpu_internal INTERFACE)
  target_link_libraries(ninfer_gpu_internal INTERFACE ninfer_gpu_runtime)
  target_include_directories(ninfer_gpu_internal INTERFACE "${PROJECT_SOURCE_DIR}/src/core/device")

  set(device_properties_source "targets/${NINFER_TARGET}/device_properties.cpp")
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${device_properties_source}")
    set(device_properties_source "targets/default/device_properties.cpp")
  endif()

  add_library(ninfer_device STATIC
    ${device_properties_source}
    device/device.cu
    device/device_memory.cpp
    device/fabric_probe.cpp
    device/buffer.cu
    device/transfer.cu
    device/decode_graph.cpp
    device/decode_graph.cu
    device/graph.cpp
    device/expert_cache.cpp
    device/context_bridge.cu)
  target_link_libraries(ninfer_device
    PUBLIC ninfer_weight_meta ninfer_model_contract
    PRIVATE ninfer_gpu_internal ninfer_gpu_driver ninfer_internal_containers)
  ninfer_gpu_library(ninfer_device)
  ninfer_apply_target_private_defines(ninfer_device)
  ninfer_apply_warnings(ninfer_device)
endif()
