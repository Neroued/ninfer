if(NOT WIN32)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    message(FATAL_ERROR "NInfer CPU execution currently requires Linux x86-64 or Windows")
  endif()
endif()

# Upstream builds shared libraries; Windows keeps the static layout of the port
# (the sources have no export shells, so a Windows DLL would export nothing).
if(WIN32)
  add_library(ninfer_cpu STATIC)
else()
  add_library(ninfer_cpu SHARED cpu/system.cpp)
endif()
target_sources(ninfer_cpu PRIVATE
  cpu/task_pool.cpp
)
if(WIN32)
  target_sources(ninfer_cpu PRIVATE cpu/system_win.cpp)
else()
  target_sources(ninfer_cpu PRIVATE cpu/system.cpp)
endif()
ninfer_internal_includes(ninfer_cpu)
if(WIN32)
  target_link_libraries(ninfer_cpu PRIVATE Threads::Threads)
else()
  target_link_libraries(ninfer_cpu PRIVATE PkgConfig::HWLOC Threads::Threads)
endif()

if(NINFER_TARGET STREQUAL "rtx5090")
  if(WIN32)
    add_library(ninfer_cpu_executor STATIC cpu/executor.cpp cpu/x86_win.cpp)
  else()
    add_library(ninfer_cpu_executor SHARED cpu/executor.cpp cpu/x86.cpp)
  endif()
  ninfer_internal_includes(ninfer_cpu_executor)
  target_link_libraries(ninfer_cpu_executor PUBLIC ninfer_cpu)
endif()

if(WIN32)
  add_library(ninfer_core STATIC)
else()
  add_library(ninfer_core SHARED)
endif()
target_sources(ninfer_core PRIVATE
  arena.cpp
  buffer.cpp
  buffer.cu
  memory.cpp
  transfer.cpp
  transfer.cu
  device.cu
  device_memory.cpp
  dtype.cpp
  nf4.cpp
  q8_row.cpp
  io/file.cpp
  io/read_queue.cpp
  gdn_replay_records.cpp
  kda_replay_records.cpp
  cyclic_kv_cache.cpp
  context_pool.cpp
  paged_kv_cache.cpp
  paged_kv_geometry.cpp
  linear_attention_state.cpp
  state_image.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  weight_bank.cpp
  expert_cache.cpp
  decode_graph.cpp
  decode_graph.cu
)
if(WIN32)
  target_sources(ninfer_core PRIVATE io/file_win.cpp)
else()
  target_sources(ninfer_core PRIVATE io/file.cpp io/read_queue.cpp)
endif()
ninfer_internal_includes(ninfer_core)
ninfer_cuda_library(ninfer_core)
target_link_libraries(ninfer_core PUBLIC ninfer_cpu CUDA::cudart CUDA::nvtx3 Threads::Threads)
if(NOT WIN32)
  target_link_libraries(ninfer_core PRIVATE PkgConfig::URING)
endif()
