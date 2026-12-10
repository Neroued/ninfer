add_library(ninfer_artifact STATIC
  formats.cpp
  layouts.cpp
  schema.cpp
  reader.cpp
  backing.cpp
  encoded_slice.cpp
  csf_selection.cpp
  placement.cpp
  binder.cpp
  sharding_adapter.cpp
  materializer.cpp
  views.cpp)

target_link_libraries(ninfer_artifact
  PUBLIC ninfer_base ninfer_io ninfer_weight_meta ninfer_model_contract
  PRIVATE $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_device> $<$<BOOL:${NINFER_HAS_GPU}>:ninfer_cuda_internal>)

target_compile_definitions(ninfer_artifact PRIVATE NINFER_HAS_GPU=${NINFER_HAS_GPU})
ninfer_apply_warnings(ninfer_artifact)
