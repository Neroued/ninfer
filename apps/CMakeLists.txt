add_executable(ninfer-serve ninfer_serve_main.cpp)
target_link_libraries(ninfer-serve PRIVATE ninfer_serve)
ninfer_apply_warnings(ninfer-serve)

add_executable(ninfer-router ninfer_router_main.cpp)
target_link_libraries(ninfer-router PRIVATE ninfer_router_service)
ninfer_apply_warnings(ninfer-router)
