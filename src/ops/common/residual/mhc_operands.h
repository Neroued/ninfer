#pragma once

#include "ninfer/ops/residual/mhc.h"

namespace ninfer::ops::common::mhc {
// Each hidden tile owns every stream, including all writes in an in-place post.
enum class Form { Pre, Post, ExpandPre, PostPre, PostMeanNorm };

struct Operands {
    MhcGeometry geometry;
    const void* residual   = nullptr;
    const void* block      = nullptr;
    const float* post      = nullptr;
    const float* mix       = nullptr;
    const void* projection = nullptr;
    const void* base       = nullptr;
    const void* scale      = nullptr;
    const void* gamma      = nullptr;
    DType base_type = DType::BF16, scale_type = DType::BF16, gamma_type = DType::BF16;
    void* updated    = nullptr;
    void* output     = nullptr;
    float* next_post = nullptr;
    float* next_mix  = nullptr;
    float* next_pre  = nullptr;
    const float* external_pre_mix = nullptr;
    const float* collapse_pre_mix = nullptr;
    bool round_collapse_to_bf16   = false;
    void* collapsed_pre_norm_out  = nullptr;
    int columns      = 0;
    MhcParams parameters{};
    void* mean_tap                 = nullptr;
    std::int64_t tap_column_stride = 0, tap_batch_stride = 0; // BF16 elements.
    int tap_columns = 0;
};

// Backends can pass just the base operands to kernels without an auxiliary input.
struct BoundOperands : Operands {
    const void* aux = nullptr;
};

enum class Method {
    Generic,
    Projection,
    VectorProjection,
    ClusterProjection,
    Post,
    StreamingPost,
    Mean,
    SplitMean,
    ClusterMean
};

struct Plan {
    Method method;
    int hidden_tile;
    int partials;
    int output_threads;
    int output_vector;
    int interval_end; // Inclusive end of this route; also owns interval capacity traversal.
};

struct Request {
    Form form;
    const Tensor& input;
    const Tensor* block          = nullptr;
    const MhcCoefficients* coeff = nullptr;
    const MhcPreWeights* weights = nullptr;
    const MhcParams* params      = nullptr;
    const Tensor* updated        = nullptr;
    const MhcPreOutputs* out     = nullptr;
    const Tensor* gamma          = nullptr;
    float epsilon                = 0;
    const Tensor* hidden                 = nullptr;
    const Tensor* tap                    = nullptr;
    const Tensor* aux                    = nullptr;
    const Tensor* external_pre_mix       = nullptr;
    const Tensor* collapse_pre_mix       = nullptr;
    bool round_collapse_to_bf16          = false;
    const Tensor* collapsed_pre_norm_out = nullptr;
};

struct Dispatch {
    BoundOperands operands;
    Plan plan;
    float* scratch;
};

std::size_t capacity(Form form, MhcGeometry geometry, int first, int last, int sm_count,
                     bool stage_packet = false);
Dispatch validate(const Request& request, WorkspaceArena* workspace, int device_id,
                  bool stage_packet = false);
} // namespace ninfer::ops::common::mhc
