#pragma once

#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/views.h"
#include "common/testing/linear/reference.h"
#include "common/linear_attention/operands.h"
#include "common/testing/linear_attention/reference.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"

#include <cuda_runtime.h>
#include <doctest.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>

namespace ninfer::ops::la_test {

using namespace ninfer::ops::test_util;

struct OwnedTensor {
    DeviceBuffer buf;
    Tensor tensor;
};

inline std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

inline OwnedTensor upload_bf16(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                               const std::vector<std::uint16_t>& h) {
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(h.size() * sizeof(std::uint16_t), 16));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::uint16_t));
    Tensor t(buf.span().subspan(0, h.size() * sizeof(std::uint16_t)), DType::BF16, shape);
    return {std::move(buf), t};
}

inline OwnedTensor upload_f32(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                              const std::vector<float>& h) {
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(h.size() * sizeof(float), 16));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(float));
    Tensor t(buf.span().subspan(0, h.size() * sizeof(float)), DType::FP32, shape);
    return {std::move(buf), t};
}

inline OwnedTensor upload_i32(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                              const std::vector<std::int32_t>& h) {
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(h.size() * sizeof(std::int32_t), 16));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::int32_t));
    Tensor t(buf.span().subspan(0, h.size() * sizeof(std::int32_t)), DType::I32, shape);
    return {std::move(buf), t};
}

inline OwnedTensor upload_i64(const DeviceContext& dev, std::initializer_list<std::int32_t> shape,
                              const std::vector<std::int64_t>& h) {
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(h.size() * sizeof(std::int64_t), 16));
    h2d_sync(buf.data(), h.data(), h.size() * sizeof(std::int64_t));
    Tensor t(buf.span().subspan(0, h.size() * sizeof(std::int64_t)), DType::I64, shape);
    return {std::move(buf), t};
}

inline OwnedTensor alloc_tensor(const DeviceContext& dev, DType dtype,
                                std::initializer_list<std::int32_t> shape) {
    std::size_t numel = 1;
    for (auto d : shape) { numel *= static_cast<std::size_t>(d); }
    const std::size_t bytes = numel * dtype_size(dtype);
    DeviceBuffer buf(dev.device_id(), std::max<std::size_t>(bytes, 16));
    if (dtype == DType::BF16) {
        test_poison::poison_bf16_qnan(buf);
    } else if (dtype == DType::FP32) {
        test_poison::poison_f32_qnan(buf);
    } else {
        test_poison::poison_u8_ff(buf);
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    Tensor t(buf.span().subspan(0, bytes), dtype, shape);
    return {std::move(buf), t};
}

struct MaskedBatch {
    DType state_dtype;
    int width;
    std::vector<int> valid;
    std::vector<int> sources;
    bool masked = true;
};

inline std::vector<MaskedBatch> masked_batches() {
    std::vector<MaskedBatch> batches;
    for (auto dt : {DType::FP32, DType::BF16}) {
        // Row b writes slot b. Slot B is a shared, read-only CoW source.
        const std::vector<int> mixed{-1, 1, -1, 4};
        batches.push_back({dt, 4, {0, 1, 3, 4}, mixed});
        batches.push_back({dt, 4, {0, 2, 4, 3}, mixed});
        batches.push_back({dt, 1, {0, 1, 1, 1}, mixed});
        batches.push_back({dt, 1, {1, 1, 1, 1}, mixed, false});
        for (int w : {1, 4, 12, 17}) {
            const std::vector<int> valid{0, 1, w, std::max(1, w - 1), 0};
            batches.push_back({dt, w, valid, {5, 1, -1, 5, 5}});
            batches.push_back({dt, w, valid, {0, 1, -1, 5, 4}});
        }
    }
    return batches;
}

// Poison only the padding in the last two dimensions [width, batch].
template <class T>
inline void poison_padding(std::vector<T>& data, int width, std::span<const int> valid) {
    const std::size_t stride = data.size() / (width * valid.size());
    const T poison = [] {
        if constexpr (std::is_same_v<T, float>) {
            return std::bit_cast<float>(test_poison::kF32QuietNaN);
        } else {
            return test_poison::kBf16QuietNaN;
        }
    }();
    for (std::size_t b = 0; b < valid.size(); ++b) {
        std::fill(data.begin() + (b * width + valid[b]) * stride,
                  data.begin() + (b + 1) * width * stride, poison);
    }
}

template <class T>
inline std::vector<T> download_vec(const void* src, std::size_t count) {
    std::vector<T> out(count);
    if (count > 0) {
        CUDA_CHECK(cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return out;
}

inline std::vector<double> bf16_to_f64_vec(const std::vector<std::uint16_t>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<double>(common::bf16_bits_to_float(v[i]));
    }
    return out;
}

inline std::vector<double> f32_to_f64_vec(const std::vector<float>& v) {
    std::vector<double> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) { out[i] = static_cast<double>(v[i]); }
    return out;
}

// Helper for building an L3 StateImage arena with both conv and recurrent fields across L layers.
struct OwnedStateArena {
    DeviceBuffer arena;
    OwnedTensor src_offsets;
    OwnedTensor dst_offsets;
    StateFieldSlice conv_field{};
    StateFieldSlice rec_field{};
    std::size_t image_bytes = 0;
    std::int32_t num_slots  = 0;

    StateImageBatchView batch_view(std::int32_t num_seqs) {
        return {arena.span(), src_offsets.tensor, dst_offsets.tensor, image_bytes, num_seqs};
    }

    LinearStateView conv_view(std::uint32_t layer_idx, std::int32_t num_seqs) {
        return {batch_view(num_seqs), conv_field, layer_idx};
    }

    LinearStateView rec_view(std::uint32_t layer_idx, std::int32_t num_seqs) {
        return {batch_view(num_seqs), rec_field, layer_idx};
    }

    LinearStateAllLayersView all_layers_view(std::int32_t num_seqs, bool with_conv = true) {
        return {batch_view(num_seqs), with_conv ? conv_field : StateFieldSlice{}, rec_field};
    }

    std::byte* slot_conv_ptr(std::int32_t slot, std::uint32_t layer) {
        return arena.span().data + static_cast<std::size_t>(slot) * image_bytes +
               conv_field.offset_bytes + static_cast<std::size_t>(layer) * conv_field.layer_stride_bytes;
    }

    std::byte* slot_rec_ptr(std::int32_t slot, std::uint32_t layer) {
        return arena.span().data + static_cast<std::size_t>(slot) * image_bytes +
               rec_field.offset_bytes + static_cast<std::size_t>(layer) * rec_field.layer_stride_bytes;
    }
};

// Compare complete inactive images and the shared CoW source, including other layers.
inline void check_preserved_images(OwnedStateArena& arena, std::span<const int> valid,
                                   std::span<const std::byte> before) {
    for (std::size_t slot = 0; slot <= valid.size(); ++slot) {
        if (slot < valid.size() && valid[slot] != 0) { continue; }
        CAPTURE(slot);
        const auto offset = slot * arena.image_bytes;
        const auto after = download_vec<std::byte>(arena.arena.span().data + offset, arena.image_bytes);
        CHECK(std::equal(after.begin(), after.end(), before.begin() + offset));
    }
}

inline void check_replay_conv_tail(const void* dst, int channels, int commit,
                                   std::span<const std::uint16_t> history,
                                   std::span<const std::uint16_t> input) {
    std::vector<std::uint16_t> concatenated(3 * channels, 0);
    std::copy(history.begin(), history.end(), concatenated.begin());
    concatenated.insert(concatenated.end(), input.begin(), input.begin() + commit * channels);
    const auto got = download_vec<std::uint16_t>(dst, 3 * channels);
    CHECK(std::equal(got.begin(), got.end(), concatenated.end() - 3 * channels));
}

inline OwnedStateArena make_state_arena(const DeviceContext& dev, std::int32_t num_slots,
                                        std::uint32_t layers, std::int32_t conv_channels,
                                        LinearAttentionGeometry geom, DType rec_dtype,
                                        const std::vector<std::int32_t>& src_slots,
                                        const std::vector<std::int32_t>& dst_slots) {
    const std::size_t conv_layer_bytes =
        conv_channels > 0 ? static_cast<std::size_t>(conv_channels) * 3 * sizeof(std::uint16_t) : 0;
    const std::size_t conv_stride = conv_channels > 0 ? align256(conv_layer_bytes) : 0;
    const std::size_t rec_layer_bytes = static_cast<std::size_t>(geom.key_dim) * geom.value_dim *
                                        geom.value_heads * dtype_size(rec_dtype);
    const std::size_t rec_stride = align256(rec_layer_bytes);

    std::size_t off = 0;
    StateFieldSlice conv_f{};
    if (conv_channels > 0) {
        conv_f = {off, conv_stride, conv_layer_bytes, DType::BF16, layers};
        off += align256(conv_stride * layers);
    }
    StateFieldSlice rec_f{off, rec_stride, rec_layer_bytes, rec_dtype, layers};
    off += align256(rec_stride * layers);
    const std::size_t image_bytes = std::max<std::size_t>(256, align256(off));

    DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(num_slots) * image_bytes);
    memset_sync(arena.data(), 0, static_cast<std::size_t>(num_slots) * image_bytes);

    std::vector<std::int64_t> src_off(src_slots.size());
    std::vector<std::int64_t> dst_off(dst_slots.size());
    for (std::size_t i = 0; i < src_slots.size(); ++i) {
        src_off[i] = src_slots[i] < 0
                         ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                         : static_cast<std::int64_t>(static_cast<std::size_t>(src_slots[i]) *
                                                     image_bytes);
    }
    for (std::size_t i = 0; i < dst_slots.size(); ++i) {
        dst_off[i] = static_cast<std::int64_t>(static_cast<std::size_t>(dst_slots[i]) * image_bytes);
    }
    auto src_t = upload_i64(dev, {static_cast<std::int32_t>(src_off.size())}, src_off);
    auto dst_t = upload_i64(dev, {static_cast<std::int32_t>(dst_off.size())}, dst_off);
    return {std::move(arena), std::move(src_t), std::move(dst_t),
            conv_f,           rec_f,            image_bytes,
            num_slots};
}

// Only source slots contain live data. All other images, layers and padding stay poisoned.
inline std::vector<std::vector<double>>
seed_recurrent_sources(OwnedStateArena& arena, int layer, std::span<const int> sources,
                       std::uint64_t seed, float scale) {
    const bool fp32 = arena.rec_field.dtype == DType::FP32;
    const auto count = arena.rec_field.per_layer_bytes / dtype_size(arena.rec_field.dtype);
    if (fp32) {
        test_poison::poison_f32_qnan(arena.arena);
    } else {
        test_poison::poison_bf16_qnan(arena.arena);
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    std::vector<std::vector<double>> initial(arena.num_slots);
    for (int slot : sources) {
        if (slot < 0 || !initial[slot].empty()) { continue; }
        auto* dst = arena.slot_rec_ptr(slot, layer);
        if (fp32) {
            const auto data = make_host_f32(count, seed + slot, scale);
            initial[slot] = f32_to_f64_vec(data);
            h2d_sync(dst, data.data(), arena.rec_field.per_layer_bytes);
        } else {
            const auto data = make_host_bf16(count, seed + slot, scale);
            initial[slot] = bf16_to_f64_vec(data);
            h2d_sync(dst, data.data(), arena.rec_field.per_layer_bytes);
        }
    }
    return initial;
}

} // namespace ninfer::ops::la_test
