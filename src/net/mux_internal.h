#pragma once

#include "ninfer/net/mux.h"

#include <asio.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace ninfer::net::detail {

[[nodiscard]] std::shared_ptr<MuxSession>
make_mux_session_from_socket(std::shared_ptr<void> io_owner, asio::ip::tcp::socket socket,
                             bool is_client, MuxSessionConfig cfg,
                             std::vector<std::byte> initial_bytes = {});

} // namespace ninfer::net::detail
