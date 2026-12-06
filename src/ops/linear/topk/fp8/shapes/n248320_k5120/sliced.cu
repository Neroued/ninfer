#include "ops/linear/topk/fp8/kernel/sliced.cuh"

namespace ninfer::ops::detail {
namespace {

template <std::size_t... Indices>
constexpr auto make_launchers(std::index_sequence<Indices...>) {
    return std::array<LinearTopKProducer, sizeof...(Indices)>{
        &launch_fp8_topk_sliced<5120, 8 * (1 + Indices)>...};
}

constexpr auto kLaunchers = make_launchers(std::make_index_sequence<3>{});

} // namespace

LinearTopKProducer select_topk_fp8_n248320_k5120_sliced(int columns) {
    return kLaunchers[(columns - 1) / 8];
}
} // namespace ninfer::ops::detail
