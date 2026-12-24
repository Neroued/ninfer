add_library(ninfer_net STATIC
  asio_impl.cpp
  mux.cpp
  http_server.cpp
)
target_link_libraries(ninfer_net
  PUBLIC
    ninfer_base
  PRIVATE
    ninfer_protocol
    ninfer::asio
    ninfer_third_party_llhttp
    Threads::Threads
)
ninfer_apply_warnings(ninfer_net)
