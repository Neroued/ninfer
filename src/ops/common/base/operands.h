#pragma once

#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/conv1d.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/views.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::common {

[[nodiscard]] bool ranges_overlap(const void* a, std::size_t a_bytes,
                                  const void* b, std::size_t b_bytes) noexcept;
[[nodiscard]] bool tensors_overlap(const Tensor& a, const Tensor& b) noexcept;
[[nodiscard]] bool tensors_exact_alias(const Tensor& a, const Tensor& b) noexcept;
[[nodiscard]] bool same_shape(const Tensor& a, const Tensor& b) noexcept;
[[nodiscard]] std::int64_t tensor_numel(const Tensor& t) noexcept;
[[nodiscard]] std::int64_t tensor_outer_rows(const Tensor& t) noexcept;
[[nodiscard]] std::size_t tensor_span_bytes(const Tensor& t) noexcept;
[[nodiscard]] bool is_aligned_ptr(const void* p, std::size_t align) noexcept;

void check_device_tensor(const Tensor& t, const char* name, std::int32_t exec_device,
                         const char* op_name, bool allow_empty = true);
void check_contiguous_dtype(const Tensor& t, DType expected, const char* name,
                            std::int32_t exec_device, const char* op_name,
                            bool allow_empty = true);
void check_positive_finite(float v, const char* name, const char* op_name);
void check_nonneg_finite(float v, const char* name, const char* op_name);
void check_disjoint(const Tensor& a, const Tensor& b, const char* names, const char* op_name);
void check_disjoint_or_exact_alias(const Tensor& a, const Tensor& b, const char* names,
                                   const char* op_name);

void validate_residual_add(const Tensor& y, const Tensor& x, float scale, std::int32_t exec_device);
void validate_scaled_residual_add(const Tensor& residual, const Tensor& update, const Tensor& gamma,
                                  const Tensor& residual_out, std::int32_t exec_device);
void validate_add_bias(const Tensor& bias, const Tensor& x, std::int32_t exec_device);
void validate_silu_mul(const Tensor& gate, const Tensor& up, const Tensor& out, float clamp_limit,
                       std::int32_t exec_device);
void validate_sigmoid_mul(const Tensor& gate, const Tensor& x, std::int32_t exec_device);
void validate_gelu(const Tensor& x, const Tensor& out, std::int32_t exec_device);
void validate_relu(const Tensor& x, const Tensor& out, std::int32_t exec_device);
void validate_logit_softcap(const Tensor& x, float softcap, const Tensor& out,
                            std::int32_t exec_device);
void validate_cast(const Tensor& src, const Tensor& dst, std::int32_t exec_device);
void validate_sum_contributions(std::span<const Tensor> contributions, const Tensor* residual,
                                const Tensor& destination, const Tensor& valid_columns,
                                std::int32_t tokens_per_row, std::int32_t exec_device);

void validate_embedding(const Tensor& ids, const Weight& table, const Tensor& out,
                        const EmbeddingOptions& opts, std::int32_t exec_device);
void validate_embedding_interpolate_add(const Tensor& table, const Tensor& indices,
                                        const Tensor& weights, const Tensor& x,
                                        std::int32_t exec_device);

void validate_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor* out,
                      const Tensor* gate, const RmsNormOptions& opts, std::int32_t exec_device,
                      const char* op_name);
void validate_layer_norm(const Tensor& x, const Tensor& weight, const Tensor* bias,
                         const Tensor& out, const LayerNormOptions& opts, std::int32_t exec_device);
void validate_l2norm(const Tensor& x, float epsilon, const Tensor& out, std::int32_t exec_device);

[[nodiscard]] bool is_indexing_dtype(DType dt) noexcept;
void validate_state_image_batch(const StateImageBatchView& state, const StateFieldSlice& field,
                                std::uint32_t layer, std::int32_t expected_batch,
                                std::size_t expected_elem_bytes, std::int32_t exec_device,
                                const char* op_name);
void validate_vision_unfold_3x3(const Tensor& patch_hidden, const Tensor& grid_hw,
                                const Tensor& out, std::int32_t exec_device);
void validate_mean_pool_columns(const Tensor& source, std::int32_t group_size, const Tensor& out,
                                std::int32_t exec_device);
void validate_conv1d(const Tensor& input, const Tensor& weight, const Tensor& bias,
                     const Tensor& out, const Conv1dOptions& opts, std::int32_t exec_device);

} // namespace ninfer::ops::common
