add_library(ninfer_net STATIC
  asio_impl.cpp
  mux.cpp
  http_server.cpp
)
target_include_directories(ninfer_net PUBLIC ${NINFER_INCLUDE_DIRS})
target_link_libraries(ninfer_net
  PUBLIC
    ninfer_base
    ninfer_engine
  PRIVATE
    ninfer::asio
    ninfer_third_party_llhttp
    Threads::Threads
)
ninfer_apply_warnings(ninfer_net)
