#pragma once

#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"
#include "shared/sm12x/linear/core/schedule_host.h"
#include "common/linear/operands.h"
#include "common/linear/routing_types.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ninfer::ops::sm12x {

using common::ActivationPath;
using common::ChipHardwareProfile;
using common::RasterOrder;
using common::RasterPlan;
using common::RouteDecision;
using common::SplitKCapability;
using common::SplitKMode;
using common::SplitKPlan;
using common::div_up;
using common::policy_allows_path;
using common::qtype_weight_bytes_per_elem;

enum class KernelArchetype : std::uint8_t {
    Gemv             = 0,
    Simt             = 1,
    SlicedKMma       = 2,
    CpAsyncMma       = 3,
    TmaMma           = 4,
    PersistentTmaMma = 5,
};

[[nodiscard]] inline const char* kernel_archetype_name(KernelArchetype a) noexcept {
    switch (a) {
    case KernelArchetype::Gemv: return "gemv";
    case KernelArchetype::Simt: return "simt";
    case KernelArchetype::SlicedKMma: return "sliced_k";
    case KernelArchetype::CpAsyncMma: return "cpasync_mma";
    case KernelArchetype::TmaMma: return "tma_mma";
    case KernelArchetype::PersistentTmaMma: return "persistent_tma";
    }
    return "unknown";
}

struct KernelDescriptor {
    std::uint32_t id               = 0;
    const char* name               = "";
    KernelArchetype archetype      = KernelArchetype::TmaMma;
    ActivationPath act_path        = ActivationPath::A16;
    SplitKCapability split_k_cap   = SplitKCapability::None;
    std::int32_t bm                = 64;
    std::int32_t bn                = 64;
    std::int32_t bk                = 64;
    std::int32_t k_warps           = 1;
    std::int32_t min_blocks_per_sm = 1;
    std::int32_t smem_bytes        = 0;
    std::int32_t align_m           = 1;
    std::int32_t align_k           = 1;
    std::int32_t min_k             = 0;
    std::int32_t max_k             = std::numeric_limits<std::int32_t>::max();
    std::int32_t min_tokens        = 1;
    std::int32_t max_tokens        = std::numeric_limits<std::int32_t>::max();
    double bw_efficiency           = 0.80;
    double mma_efficiency          = 0.70;
    double fixed_us                = 1.0;
    double occ_overlap_alpha       = 0.55;
    bool internal_tail_split_k     = false;
    std::int32_t fixed_split_k     = 1;
    std::int32_t warps_per_cta     = 4;
    double cta_lat_ns_per_k        = 0.0;
    bool fused_quantize            = false;
    bool single_k_step             = false;
    bool supports_raster           = true;
};

} // namespace ninfer::ops::sm12x
