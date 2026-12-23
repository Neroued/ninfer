#pragma once

#include "ninfer/ops/residual/mhc.h"

#include <span>
#include <vector>

namespace ninfer::ops::common {

// Tensor and weight views here refer to host storage. Keep terminal outputs
// unrounded for error analysis, but round intermediate residuals to BF16.
struct MhcReferencePre {
    std::vector<double> pre, post, mix, block_input;
};

MhcReferencePre reference_mhc_pre_f64(MhcGeometry g, std::span<const std::uint16_t> residual,
                                      const MhcPreWeights& weights, const MhcParams& params,
                                      std::span<const float> external_pre_mix = {});

std::vector<std::uint16_t> reference_mhc_expand(MhcGeometry g,
                                                std::span<const std::uint16_t> embedding);

struct MhcReferencePost {
    std::vector<std::uint16_t> residual;
    std::vector<double> hidden;
    std::vector<std::uint16_t> collapsed_pre_norm;
};

MhcReferencePost reference_mhc_post_f64(MhcGeometry g, std::span<const std::uint16_t> residual,
                                        std::span<const std::uint16_t> block,
                                        std::span<const float> post, std::span<const float> mix,
                                        const Tensor& gamma, float epsilon, const Tensor* mean_tap,
                                        std::span<const float> collapse_pre_mix = {},
                                        bool round_collapse_to_bf16 = false,
                                        std::span<const std::uint16_t> aux = {});

} // namespace ninfer::ops::common
