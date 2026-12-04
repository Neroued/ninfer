#include "ops/linear_attention/gated_delta_net/input_conv/kernels/projected_conv_pairs.cuh"
#include "ops/linear_attention/gated_delta_net/input_conv/kernels/projected_conv_parallel.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using gdn_input::ProjectedConvKernel;
using PairedGeometry = GdnConvGeometry<4096>;
using gdn_projected_pairs::SnapshotDestination;

template <bool Snapshot>
void launch_paired(const Tensor& projected, const Tensor& conv_weight,
                   const ConstStateFieldView& conv_states, const Tensor& valid_columns,
                   Tensor& query, Tensor& key, Tensor& value, SnapshotDestination publish,
                   cudaStream_t stream) {
    const int width = projected.ne[1];
    if (projected.ne[0] != PairedGeometry::channels)
        throw std::logic_error("GDN paired convolution received an unregistered geometry");
    if constexpr (Snapshot) {
        if (width >= 192)
            return gdn_projected_pairs::launch<PairedGeometry, 16, 16, true, 2>(
                projected, conv_weight, conv_states, valid_columns, query, key, value, publish,
                stream);
    }
    if (width <= 8)
        return gdn_projected_pairs::launch<PairedGeometry, 32, 2, Snapshot>(
            projected, conv_weight, conv_states, valid_columns, query, key, value, publish, stream);
    gdn_projected_pairs::launch<PairedGeometry, 32, 4, Snapshot>(
        projected, conv_weight, conv_states, valid_columns, query, key, value, publish, stream);
}

} // namespace

void launch_gdn_projected_conv_parallel_snapshot(const Tensor& projected, const Tensor& conv_weight,
                                                 const ConstStateFieldView& conv_states,
                                                 const Tensor& valid_columns,
                                                 const gdn_input::HistoryDestination& destination,
                                                 Tensor& query, Tensor& key, Tensor& value,
                                                 ProjectedConvKernel kernel, cudaStream_t stream) {
    if (kernel == ProjectedConvKernel::PairedTokenParallel) {
        if (destination.snapshot_bases == nullptr)
            throw std::logic_error("GDN paired snapshot requires snapshot destinations");
        return launch_paired<true>(projected, conv_weight, conv_states, valid_columns, query, key,
                                   value, {destination.data, destination.snapshot_bases}, stream);
    }
    if (kernel != ProjectedConvKernel::TokenParallel)
        throw std::logic_error("GDN snapshot selected an unsupported RTX parallel convolution");
    gdn_projected_parallel::launch<32>(
        projected, conv_weight, conv_states, valid_columns, query, key, value,
        make_snapshot_history_publish(destination, ConvGeometry::channels), stream);
}

void launch_gdn_projected_conv_parallel_record(const Tensor& conv_record, const Tensor& conv_weight,
                                               const ConstStateFieldView& conv_states,
                                               const Tensor& valid_columns, Tensor& query,
                                               Tensor& key, Tensor& value,
                                               ProjectedConvKernel kernel, cudaStream_t stream) {
    if (kernel == ProjectedConvKernel::PairedTokenParallel)
        return launch_paired<false>(conv_record, conv_weight, conv_states, valid_columns, query,
                                    key, value, {}, stream);
    if (kernel != ProjectedConvKernel::TokenParallel)
        throw std::logic_error("GDN record selected an unsupported RTX parallel convolution");
    gdn_projected_parallel::launch<32>(conv_record, conv_weight, conv_states, valid_columns, query,
                                       key, value, NoHistoryPublish{}, stream);
}

} // namespace ninfer::ops::detail
