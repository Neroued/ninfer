#include "ops/suite.h"
#include <map>
#include <tuple>
#include "ops/state_fixture.h"
#include <optional>
#include "ninfer/ops/sliding_window_attention.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/graph_patch_check.h"
#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using ops::ContextBucket;
using ops::ContextBucketRange;

namespace {
constexpr int D = 128, Lanes = 8;
constexpr float Scale = 0.08838834764831844055f;
// BF16 RNE alone permits up to 2^-8 relative error. A constant vector can reach
// that bound in L2 as well; allow 0.45% for final rounding and attention arithmetic.
// All geometries and every input recipe use the same unrounded FP64 oracle and criterion.
constexpr ReductionCriterion Criterion{4.5e-3, 3e-4, 4.5e-3};
constexpr std::array<int, 8> LaneOrder{7, 0, 4, 2, 6, 1, 5, 3};

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& v) {
    std::vector<std::uint16_t> bits(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) bits[i] = f32_to_bf16(v[i]);
    return bits;
}

std::vector<std::uint16_t> fp16_bits(std::vector<float>& v) {
    std::vector<std::uint16_t> bits(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const __half h = __float2half_rn(v[i]);
        std::memcpy(&bits[i], &h, sizeof(h));
        // Persistent V is represented FP16, independently of its producer's earlier BF16 value.
        v[i] = __half2float(h);
    }
    return bits;
}

struct Cache {
    int window, padded, kv_heads;
    bool boundary;

    bool block() const { return window == 1024; }

    bool causal() const { return kv_heads == 2; }

    int query_heads() const { return kv_heads * (causal() ? 8 : block() ? 3 : 4); }

    void set_block_boundary(int length) {
        std::fill(v.begin(), v.end(), 0.F);
        // The oldest key has a distinctive value in every head and lane. Once wrapped,
        // slot zero contains position 1024, with a different value than position zero.
        for (int lane = 0; lane < Lanes; ++lane)
            for (int head = 0; head < kv_heads; ++head)
                for (int d = 0; d < D; ++d) {
                    v[index(lane, head, length - window, d)] = 512.F;
                    if (length > window) v[index(lane, head, window, d)] = 128.F;
                }
        v_bits = fp16_bits(v);
        device_v.copy_from_host(v_bits.data(), v_bits.size() * 2);
    }

    void set_causal_boundary(int length, int width) {
        std::fill(v.begin(), v.end(), 0.F);
        for (int i = 0; i < width; ++i) {
            const int oldest_visible = length + i - (window - 1);
            for (int lane = 0; lane < Lanes; ++lane)
                for (int head = 0; head < kv_heads; ++head) {
                    v[index(lane, head, oldest_visible, 2 * i)] = 512.F;
                    if (oldest_visible > 0)
                        v[index(lane, head, oldest_visible - 1, 2 * i + 1)] = 1024.F;
                }
        }
        v_bits = fp16_bits(v);
        device_v.copy_from_host(v_bits.data(), v_bits.size() * 2);
    }

    std::vector<float> k, v;
    std::vector<std::uint16_t> k_bits, v_bits;
    GuardedDeviceBuffer device_k, device_v;
    std::optional<RecordStateFixture> key_state, value_state;

    std::size_t index(int lane, int head, int position, int d) const {
        return (((static_cast<std::size_t>(lane) * kv_heads + head) * padded +
                 (position & (window - 1))) *
                D) +
               d;
    }

    Cache(int w, bool edge = false, int heads = 8)
        : window(w), padded(w + 8), kv_heads(heads), boundary(edge),
          k(static_cast<std::size_t>(D) * padded * kv_heads * Lanes), v(k.size()),
          device_k(k.size() * 2), device_v(v.size() * 2) {
        if (!edge) {
            fill_uniform(k, 401U + w, -0.4f, 0.4f);
            fill_uniform(v, 503U + w, -0.8f, 0.8f);
        } else {
            for (int lane = 0; lane < Lanes; ++lane)
                for (int head = 0; head < kv_heads; ++head)
                    for (int d = 0; d < D; ++d) {
                        v[index(lane, head, 0, d)] = 512.0f;
                        v[index(lane, head, 1, d)] = 256.0f;
                    }
        }
        round_to_bf16(k);
        round_to_bf16(v);
        k_bits = bf16_bits(k);
        v_bits = fp16_bits(v);
        device_k.copy_from_host(k_bits.data(), k_bits.size() * 2);
        device_v.copy_from_host(v_bits.data(), v_bits.size() * 2);
    }

    CyclicKVCacheLayerView view(const Tensor& offsets) {
        key_state.emplace(Tensor(device_k.span(), DType::BF16, {D, padded, kv_heads, Lanes}), 3);
        value_state.emplace(Tensor(device_v.span(), DType::FP16, {D, padded, kv_heads, Lanes}), 3);
        return {.k               = key_state->view(offsets),
                .v               = value_state->view(offsets),
                .capacity        = static_cast<std::uint32_t>(window),
                .padded_capacity = static_cast<std::uint32_t>(padded),
                .num_kv_heads    = kv_heads,
                .head_dim        = D};
    }

    int verify() const {
        key_state->copy_back();
        value_state->copy_back();
        int failures =
            key_state->verify_guards("cyclic K") + value_state->verify_guards("cyclic V") +
            device_k.verify_guards("context K guards") + device_v.verify_guards("context V guards");
        failures +=
            verify_exact("context K unchanged",
                         from_device<std::uint16_t>(device_k.data(), k_bits.size()), k_bits);
        failures +=
            verify_exact("context V unchanged",
                         from_device<std::uint16_t>(device_v.data(), v_bits.size()), v_bits);
        return failures;
    }
};

// FP64 oracle over the committed interval and the full temporary block. The symmetric
// operation additionally filters by absolute key/query distance.
std::vector<double> oracle(const Cache& cache, int width, int batch, const std::vector<float>& q,
                           const std::vector<float>& qk, const std::vector<float>& qv,
                           const std::vector<int>& lengths, const std::vector<int>& valid,
                           const std::vector<int>& lanes) {
    const int Hkv = cache.kv_heads, Hq = cache.query_heads();
    const ops::AttentionHeadGeometry geometry{D, Hq, Hkv};
    std::vector<double> out(static_cast<std::size_t>(D) * Hq * width * batch, 0.0);
    parallel_rows(
        batch, std::uint64_t(batch) * width * cache.window * D * Hq, [&](int first, int last) {
            for (int b = first; b < last; ++b) {
                if (valid[b] == 0) continue;
                const int length        = lengths[b];
                const int start         = std::max(0, length - cache.window);
                const int context_count = length - start;
                for (int token = 0; token < valid[b]; ++token) {
                    const int p = length + token;
                    naive_dense_softmax_attention(
                        geometry, 1, context_count + valid[b], static_cast<double>(Scale),
                        [&](int d, int h, int) {
                            return static_cast<double>(
                                q[((static_cast<std::size_t>(b) * width + token) * Hq + h) * D +
                                  d]);
                        },
                        [&](int d, int h, int key) {
                            return key < context_count
                                       ? static_cast<double>(
                                             cache.k[cache.index(lanes[b], h, start + key, d)])
                                       : static_cast<double>(
                                             qk[((static_cast<std::size_t>(b) * width + key -
                                                  context_count) *
                                                     Hkv +
                                                 h) *
                                                    D +
                                                d]);
                        },
                        [&](int d, int h, int key) {
                            return key < context_count
                                       ? static_cast<double>(
                                             cache.v[cache.index(lanes[b], h, start + key, d)])
                                       : static_cast<double>(
                                             qv[((static_cast<std::size_t>(b) * width + key -
                                                  context_count) *
                                                     Hkv +
                                                 h) *
                                                    D +
                                                d]);
                        },
                        [&](int, int key) {
                            const int kp =
                                key < context_count ? start + key : length + key - context_count;
                            if (cache.causal()) return kp <= p && p - kp < cache.window;
                            return cache.block() ||
                                   std::abs(static_cast<std::int64_t>(kp) - p) < cache.window;
                        },
                        [&](int d, int h, int, double value) {
                            out[((static_cast<std::size_t>(b) * width + token) * Hq + h) * D + d] =
                                value;
                        });
                }
            }
        });
    return out;
}

enum class Prefix { Full, Mixed, Zero };

int run_case(Cache& cache, int width, int batch, int base_context, ContextBucket initial_bucket,
             Prefix prefix, bool replay, bool cross_bucket = false, bool perturb_future = false) {
    const int Hkv = cache.kv_heads, Hq = cache.query_heads();
    const ops::AttentionHeadGeometry geometry{D, Hq, Hkv};
    const std::size_t q_count  = static_cast<std::size_t>(D) * Hq * width * batch;
    const std::size_t kv_count = static_cast<std::size_t>(D) * Hkv * width * batch;
    std::vector<float> q(q_count), qk(kv_count), qv(kv_count);
    if (!cache.boundary) {
        fill_uniform(q, 101U + width * 131 + batch, -0.35f, 0.35f);
        fill_uniform(qk, 211U + width * 137 + batch, -0.4f, 0.4f);
        fill_uniform(qv, 307U + width * 139 + batch, -0.8f, 0.8f);
    } else if (!cache.causal()) {
        for (int b = 0; b < batch; ++b)
            for (int h = 0; h < Hkv; ++h)
                for (int d = 0; d < D; ++d)
                    qv[((static_cast<std::size_t>(b) * width + width - 1) * Hkv + h) * D + d] =
                        64.0f;
    }
    round_to_bf16(q);
    round_to_bf16(qk);
    round_to_bf16(qv);
    const auto q_base = bf16_bits(q), k_base = bf16_bits(qk), v_base = bf16_bits(qv);
    std::vector<int> lengths(batch), positions(width * batch), valid(batch), lanes(batch);
    constexpr std::array<int, 8> small_lengths{0, 1, 31, 32, 63, 64, 95, 96};
    for (int b = 0; b < batch; ++b) {
        lengths[b] = base_context < 0 ? small_lengths[(b + width) % 8]
                                      : (cache.boundary || batch == 1 || b % 3 == 0 ? base_context
                                         : b % 3 == 1 ? std::max(0, base_context - 63)
                                                      : std::min(128, base_context));
        valid[b]   = prefix == Prefix::Zero   ? 0
                     : prefix == Prefix::Full ? width
                     : b % 4 == 0             ? width
                     : b % 4 == 1             ? std::max(1, width - 1)
                     : b % 4 == 2             ? 1
                                              : 0;
        lanes[b]   = LaneOrder[b % LaneOrder.size()];
    }
    const ContextBucketRange buckets =
        cross_bucket ? ContextBucketRange{ContextBucket::K2, ContextBucket::M1} : initial_bucket;
    const auto capacity_query =
        cache.block()    ? ops::block_sliding_window_attention_workspace_capacity_bytes
        : cache.causal() ? ops::causal_sliding_window_attention_workspace_capacity_bytes
                         : ops::sliding_window_attention_workspace_capacity_bytes;
    const auto capacity = capacity_query(geometry, cache.window, buckets, batch, width, width);
    auto sequence       = cache.block() ? lengths : positions;
    GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
    MemoryArena workspace(scratch.span().subspan(0, std::max<std::size_t>(capacity, 1)));
    GuardedDeviceBuffer dq(q_count * 2), dk(kv_count * 2), dv(kv_count * 2),
        dp(sequence.size() * 4), dvalid(batch * 4), dlane(batch * 8), output(q_count * 2);
    Tensor tq(dq.span(), DType::BF16, {D, Hq, width, batch}),
        tk(dk.span(), DType::BF16, {D, Hkv, width, batch}),
        tv(dv.span(), DType::BF16, {D, Hkv, width, batch});
    Tensor tp(dp.span(), DType::I32,
              cache.block() ? std::initializer_list<std::int32_t>{batch}
                            : std::initializer_list<std::int32_t>{width, batch}),
        tvalid(dvalid.span(), DType::I32, {batch}), tlane(dlane.span(), DType::I64, {batch}),
        to(output.span(), DType::BF16, {D, Hq, width, batch});
    auto context = cache.view(tlane);
    DeviceContext device;
    const auto execution = device.execution_view();
    const auto attention = cache.block()    ? ops::block_sliding_window_attention
                           : cache.causal() ? ops::causal_sliding_window_attention
                                            : ops::sliding_window_attention;
    const auto launch    = [&](ContextBucket bucket, CudaExecutionView cuda) {
        attention(tq, tk, tv, tp, tvalid, geometry, cache.window, Scale, context, bucket, workspace,
                     to, cuda);
    };
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    std::vector<CapturedKernelSequence> captures;
    std::optional<FlatGraphPatchHarness> patched, updated;
    constexpr std::array steps{ContextBucket::K2, ContextBucket::K8, ContextBucket::K64,
                               ContextBucket::M1, ContextBucket::K2};
    int failures = 0;
    if (cross_bucket) {
        if (cache.causal()) {
            const auto reject = [&](const char* label, auto&& call) {
                try {
                    call();
                    std::cerr << "causal SWA accepted " << label << '\n';
                    ++failures;
                } catch (const std::invalid_argument&) {}
            };
            const auto invoke = [&](const Tensor& key, const Tensor& pos, float scale,
                                    const ConstCyclicKVCacheLayerView& record, MemoryArena& scratch,
                                    Tensor& dst) {
                attention(tq, key, tv, pos, tvalid, geometry, cache.window, scale, record,
                          initial_bucket, scratch, dst, execution);
            };
            auto alias = tq;
            reject("Q/out alias", [&] { invoke(tk, tp, Scale, context, workspace, alias); });
            reject("temporary K/V alias", [&] { invoke(tv, tp, Scale, context, workspace, to); });
            auto misaligned = tk;
            misaligned.data = static_cast<std::byte*>(tk.data) + 2;
            reject("misaligned K", [&] { invoke(misaligned, tp, Scale, context, workspace, to); });
            auto bad_positions  = tp;
            bad_positions.dtype = DType::FP32;
            reject("non-I32 positions",
                   [&] { invoke(tk, bad_positions, Scale, context, workspace, to); });
            reject("unsupported scale", [&] { invoke(tk, tp, 1.F, context, workspace, to); });
            auto bad_context = context;
            --bad_context.capacity;
            reject("wrong cyclic capacity",
                   [&] { invoke(tk, tp, Scale, bad_context, workspace, to); });
            auto output_offsets                   = context;
            output_offsets.v.records.byte_offsets = Tensor(to.data, to.device, DType::I64, {batch});
            reject("output/cache-offset alias",
                   [&] { invoke(tk, tp, Scale, output_offsets, workspace, to); });
            Tensor scratch_output(scratch.span(), to.dtype, {D, Hq, width, batch});
            reject("output/workspace alias",
                   [&] { invoke(tk, tp, Scale, context, workspace, scratch_output); });
            if (workspace.used() != 0) {
                std::cerr << "causal SWA validation did not restore the arena cursor\n";
                ++failures;
            }
            workspace.reset_peak();
            if (failures) return failures;
            definition.capture(device.stream(), [&] { launch(ContextBucket::K2, execution); });
            graph.instantiate(definition);
        }
        const auto profile = [&](ContextBucket bucket) {
            const auto query = cache.block()    ? ops::block_sliding_window_attention_graph_profile
                               : cache.causal() ? ops::causal_sliding_window_attention_graph_profile
                                                : ops::sliding_window_attention_graph_profile;
            return query(geometry, cache.window, bucket, batch, width);
        };
        const auto first  = profile(ContextBucket::K2);
        const auto second = profile(ContextBucket::K8);
        failures += (first == second) != (cache.window <= 2048);
        for (const auto bucket : ops::kAllContextBuckets) {
            const std::size_t index = captures.size();
            captures.emplace_back(execution, [&](auto cuda) { launch(bucket, cuda); });
            const std::size_t representative = cache.window <= 2048 || index == 0 ? 0 : 1;
            if (captures.back().params().size() != 2 ||
                profile(bucket) != (representative == 0 ? first : second) ||
                !same_kernel_launches(captures[representative], captures.back())) {
                std::cerr << "SWA window=" << cache.window
                          << " bucket=" << ops::context_bucket_name(bucket)
                          << ": unexpected graph profile or captured launch\n";
                ++failures;
            }
        }
        if (failures) return failures;
        patched.emplace(captures.front());
        updated.emplace(captures.front());
    }
    const int phases = cross_bucket ? static_cast<int>(steps.size()) : replay ? 2 : 1;
    std::vector<std::uint16_t> original_output;
    for (int phase = 0; phase < phases; ++phase) {
        const auto bucket = cross_bucket ? steps[phase] : initial_bucket;
        const int bound   = static_cast<int>(ops::context_bucket_tokens(bucket));
        if (phase && !perturb_future)
            for (int b = 0; b < batch; ++b) {
                lanes[b] = LaneOrder[(b + 3) % 8];
                if (prefix != Prefix::Zero) valid[b] = valid[b] == 0 ? width : valid[b] - 1;
                lengths[b] = (b % 2 == 0 ? 17 : lengths[b] + 17) % (bound - width + 1);
            }
        if (cross_bucket) {
            lengths[0] = bound - valid[0];
            lengths[1] = 64;
            lengths[2] = 0;
        }
        for (int b = 0; b < batch; ++b)
            for (int t = 0; t < width; ++t)
                positions[b * width + t] = t < valid[b] ? lengths[b] + t : -1234567;
        auto q_bits = q_base, k_bits = k_base, v_bits = v_base;
        auto key = qk, value = qv;
        if (phase && perturb_future) {
            const int begin = (width / 2) * Hkv * D;
            std::fill_n(key.begin() + begin, Hkv * D, 0.5F);
            std::fill_n(value.begin() + begin, Hkv * D, 131072.F);
            k_bits = bf16_bits(key);
            v_bits = bf16_bits(value);
        } else if (phase) {
            for (auto& bits : v_bits) bits ^= 0x8000;
            for (auto& x : value) x = -x;
        }
        // Inert physical tails may contain arbitrary bits, including NaNs.
        for (int b = 0; b < batch; ++b)
            for (int t = valid[b]; t < width; ++t) {
                std::fill_n(q_bits.begin() + (static_cast<std::size_t>(b) * width + t) * Hq * D,
                            Hq * D, 0x7fc1);
                std::fill_n(k_bits.begin() + (static_cast<std::size_t>(b) * width + t) * Hkv * D,
                            Hkv * D, 0x7fc1);
                std::fill_n(v_bits.begin() + (static_cast<std::size_t>(b) * width + t) * Hkv * D,
                            Hkv * D, 0x7fc1);
            }
        dq.copy_from_host(q_bits.data(), q_bits.size() * 2);
        dk.copy_from_host(k_bits.data(), k_bits.size() * 2);
        dv.copy_from_host(v_bits.data(), v_bits.size() * 2);
        sequence = cache.block() ? lengths : positions;
        if (cache.block())
            for (int b = 0; b < batch; ++b)
                if (!valid[b]) sequence[b] = -1234567;
        dp.copy_from_host(sequence.data(), sequence.size() * 4);
        dvalid.copy_from_host(valid.data(), batch * 4);
        auto offsets = cache.key_state->record_offsets(lanes);
        for (int b = 0; b < batch; ++b)
            if (valid[b] == 0) offsets[b] = -1;
        dlane.copy_from_host(offsets.data(), batch * 8);
        output.fill(0xff);
        scratch.fill(0xa7);
        cuda_synchronize();
        if (!cross_bucket && replay && phase == 0) {
            definition.capture(device.stream(), [&] { launch(bucket, execution); });
            graph.instantiate(definition);
        }
        const auto expected     = oracle(cache, width, batch, q, key, value, lengths, valid, lanes);
        const std::string label = "SWA window=" + std::to_string(cache.window) +
                                  " W=" + std::to_string(width) + " B=" + std::to_string(batch) +
                                  " L=" + std::to_string(base_context) +
                                  " bucket=" + std::string(ops::context_bucket_name(bucket)) +
                                  " phase=" + std::to_string(phase);
        const auto verify = [&](const std::string& mode) {
            cuda_synchronize(device.stream());
            const auto check    = label + " " + mode;
            const auto out_bits = from_device<std::uint16_t>(output.data(), q_count);
            failures += verify_reduction(check, from_device_bf16(output.data(), q_count), expected,
                                         Criterion);
            if (cache.block() && cache.boundary && phase == 0) {
                // Zero logits give every key equal weight. Check the oldest key's
                // contribution at every query, including the anchor and the last column.
                const double sum = 512. + (base_context > cache.window ? 128. : 0.) + 64.;
                const auto expected_word =
                    bf16_bits({static_cast<float>(sum / (cache.window + width))}).front();
                for (int i = 0; i < batch * width; ++i)
                    if (out_bits[i * Hq * D] != expected_word) {
                        std::cerr << check << ": oldest-key sentinel mismatch at column " << i
                                  << '\n';
                        ++failures;
                    }
            }
            if (cache.causal() && cache.boundary) {
                // All logits are zero, and every column sees exactly 2048 keys.
                // Each pair of sentinel dimensions isolates the two sides of the boundary.
                const auto included_word = f32_to_bf16(512.F / 2048.F);
                for (int b = 0; b < batch; ++b)
                    for (int t = 0; t < width; ++t)
                        for (int h = 0; h < Hq; ++h) {
                            const int index = ((b * width + t) * Hq + h) * D + 2 * t;
                            if (out_bits[index] != included_word || out_bits[index + 1] != 0) {
                                std::cerr << check << ": causal boundary mismatch at row " << b
                                          << " column " << t << " head " << h << '\n';
                                ++failures;
                            }
                        }
            }
            if (perturb_future && phase == 0) original_output = out_bits;
            if (perturb_future && phase == 1) {
                const auto changed_column = (width / 2) * Hq * D;
                if (!std::equal(out_bits.begin(), out_bits.begin() + changed_column,
                                original_output.begin()) ||
                    std::equal(out_bits.begin() + changed_column,
                               out_bits.begin() + changed_column + Hq * D,
                               original_output.begin() + changed_column)) {
                    std::cerr << check << ": unexpected influence from changed query K/V column\n";
                    ++failures;
                }
            }
            for (int b = 0; b < batch; ++b) {
                const auto begin =
                    out_bits.begin() + (static_cast<std::ptrdiff_t>(b) * width + valid[b]) * Hq * D;
                const auto end = begin + (width - valid[b]) * Hq * D;
                if (std::any_of(begin, end, [](auto bits) { return bits != 0; })) {
                    std::cerr << check << ": inert tail is not exact zero\n";
                    ++failures;
                }
            }
            failures += output.verify_guards(check) + scratch.verify_guards(check + " scratch");
        };
        if (cross_bucket) {
            if (cache.causal()) {
                graph.launch(device.stream());
                verify("reused K2 capture");
                output.fill(0xff);
                scratch.fill(0xa7);
            }
            const auto& target = captures[static_cast<std::size_t>(bucket)];
            patched->patch_and_launch(target, execution);
            verify("node patch");
            output.fill(0xff);
            scratch.fill(0xa7);
            updated->update_whole_graph_and_launch(target, execution);
            verify("whole-graph update");
        } else if (replay) {
            graph.launch(device.stream());
            verify("graph");
        } else {
            launch(bucket, execution);
            verify("eager");
        }
        if (workspace.used() != 0 || workspace.peak_used() != capacity) {
            std::cerr << label << ": workspace query/scope mismatch\n";
            ++failures;
        }
        failures += verify_exact((label + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(dq.data(), q_count), q_bits);
        failures += verify_exact((label + " query K unchanged").c_str(),
                                 from_device<std::uint16_t>(dk.data(), kv_count), k_bits);
        failures += verify_exact((label + " query V unchanged").c_str(),
                                 from_device<std::uint16_t>(dv.data(), kv_count), v_bits);
        failures += verify_exact((label + " sequence metadata unchanged").c_str(),
                                 from_device<int>(dp.data(), sequence.size()), sequence);
        failures += verify_exact((label + " valid unchanged").c_str(),
                                 from_device<int>(dvalid.data(), batch), valid);
        failures += verify_exact((label + " lanes unchanged").c_str(),
                                 from_device<std::int64_t>(dlane.data(), batch), offsets);
    }
    failures += dq.verify_guards("Q guards") + dk.verify_guards("query K guards") +
                dv.verify_guards("query V guards") + dp.verify_guards("sequence metadata guards") +
                dvalid.verify_guards("valid guards") + dlane.verify_guards("lanes guards");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    OpSuite suite;

    struct Recipe {
        int window;
        bool boundary = false;
        int kv_heads  = 8;
    };

    struct Case {
        int width, batch, context;
        ContextBucket bucket;
        Prefix prefix;
        bool graph;
        bool operator==(const Case&) const = default;
    };

    std::map<std::tuple<int, bool, int>, std::vector<Case>> groups;
    const auto add = [&](Recipe recipe, int width, int batch, int context, Prefix prefix,
                         bool graph, std::optional<ContextBucket> bucket = std::nullopt) {
        auto& cases         = groups[{recipe.window, recipe.boundary, recipe.kv_heads}];
        const auto visible  = context < 0 || prefix == Prefix::Zero ? 0 : context + width;
        const auto selected = bucket ? *bucket : ops::select_context_bucket(visible);
        const Case c{width, batch, context, selected, prefix, graph};
        // Several boundary tables intersect at the same complete input recipe.
        if (std::find(cases.begin(), cases.end(), c) == cases.end()) cases.push_back(c);
    };
    const Recipe cache{2048};
    for (int batch = 1; batch <= 8; ++batch)
        for (int width = 1; width <= 16; ++width)
            add(cache, width, batch, -1, Prefix::Mixed, batch == 1 || batch == 8);
    for (int length : {64, 96, 97, 128})
        for (int batch : {1, 8}) add(cache, 3, batch, length, Prefix::Mixed, false);
    for (int width : {2, 8, 16})
        for (int batch : {1, 8}) {
            const int length = width == 16 ? 262144 - width : width == 8 ? 4103 : 2048;
            add(cache, width, batch, length, Prefix::Mixed, true, ContextBucket::K256);
        }
    for (int width : {1, 3, 16})
        for (int batch : {1, 8})
            add(cache, width, batch, 2048, Prefix::Zero, true, ContextBucket::K256);
    // Every width/CTA and batch dispatch boundary with full active split work.
    for (int width : {4, 5, 8, 9, 16})
        for (int batch = 1; batch <= 8; ++batch)
            add(cache, width, batch, 2048, Prefix::Mixed, false);
    for (int width : {8, 9, 16})
        for (int batch : {1, 5, 6, 8})
            for (int length : {96, 97, 128, 129})
                add(cache, width, batch, length, Prefix::Mixed, false);
    for (int width : {8, 9, 16})
        for (int batch : {2, 4, 6})
            for (int length : {511, 512, 513, 1024})
                add(cache, width, batch, length, Prefix::Mixed, false);
    const Recipe boundary{2048, true};
    for (int width : {2, 3, 16}) add(boundary, width, width == 3 ? 8 : 1, 2048, Prefix::Full, true);
    {
        const Recipe legacy{4096, false};
        add(legacy, 1, 1, 0, Prefix::Full, false);
        add(legacy, 16, 1, 1, Prefix::Full, false);
        add(legacy, 8, 1, 96, Prefix::Full, true, ContextBucket::K8);
        add(legacy, 16, 1, 4096, Prefix::Full, true);
        add(legacy, 2, 2, 8194, Prefix::Mixed, true);
        add(legacy, 8, 1, 65, Prefix::Zero, true);
        add(legacy, 8, 1, 4096, Prefix::Zero, true, ContextBucket::K8);
        const Recipe edge{4096, true};
        add(edge, 2, 1, 4096, Prefix::Full, true);
    }
    const Recipe glm{2048, false, 4};
    for (int batch = 1; batch <= 8; ++batch)
        for (int width = 1; width <= 16; ++width)
            add(glm, width, batch, -1, Prefix::Mixed, batch == 1 || batch == 8);
    for (int width : {1, 4, 8, 16})
        for (int batch : {1, 2, 4, 8}) {
            add(glm, width, batch, 1'048'576 - width, Prefix::Mixed, true);
            add(glm, width, batch, 2048, Prefix::Zero, true, ContextBucket::M1);
        }
    for (int width : {4, 8, 16})
        for (int batch : {1, 4, 8})
            for (int length : {96, 97, 128, 129, 2047, 2048, 2049})
                add(glm, width, batch, length, Prefix::Mixed, false);
    for (int width : {2, 8, 16})
        add({2048, true, 4}, width, width == 8 ? 8 : 1, 1'048'576 - 2048, Prefix::Full, true);
    for (const auto recipe : {cache, glm}) {
        add(recipe, 4, 17, 128, Prefix::Mixed, true);
        add(recipe, 1, 129, 2048, Prefix::Zero, false);
    }

    const Recipe group3{1024};
    for (int width = 1; width <= 16; ++width) add(group3, width, 4, -1, Prefix::Mixed, false);
    for (int width : {1, 2, 4, 8, 12, 16}) {
        add(group3, width, 1, 0, Prefix::Full, true);
        add(group3, width, 4, 1031, Prefix::Mixed, true);
    }
    for (int width : {2, 8, 16}) add({1024, true}, width, 1, 1024, Prefix::Full, true);
    for (int length : {1025, 1031}) add({1024, true}, 8, 1, length, Prefix::Full, true);
    add(group3, 8, 8, 1023, Prefix::Mixed, true);
    add(group3, 16, 16, 128, Prefix::Mixed, true);
    add(group3, 8, 1, 1031, Prefix::Zero, true);
    add(group3, 8, 128, 65, Prefix::Mixed, true);

    const Recipe causal{2048, false, 2};
    constexpr std::array causal_lengths{0, 1, 31, 32, 2047, 2048, 2049, 4095, 10000};
    for (int batch : {1, 2, 4, 8})
        for (int width : {1, 2, 4, 7, 8, 16})
            add(causal, width, batch, causal_lengths[(batch + width) % causal_lengths.size()],
                Prefix::Mixed, false);
    for (int width = 1; width <= 16; ++width) add(causal, width, 1, 4095, Prefix::Full, false);
    for (int length : causal_lengths) add(causal, 8, 1, length, Prefix::Full, false);
    for (int length : {2047, 2048, 2049})
        for (int batch : {1, 2}) add({2048, true, 2}, 8, batch, length, Prefix::Full, false);
    add({2048, true, 2}, 1, 1, 2047, Prefix::Full, false);
    add(causal, 8, 16, 4095, Prefix::Full, false);
    add(causal, 8, 2, 0, Prefix::Zero, false);
    add(causal, 16, 1, 0, Prefix::Zero, true);

    for (const auto& [recipe, cases] : groups) {
        const auto [window, boundary, heads] = recipe;
        std::vector<OpCase> catalogue;
        for (auto c : cases)
            catalogue.push_back(
                {"swa/window" + std::to_string(window) + (boundary ? "/boundary" : "/random") +
                     (heads == 2   ? "/causal"
                      : heads == 4 ? "/q16"
                                   : "") +
                     "/w" + std::to_string(c.width) + "/b" + std::to_string(c.batch) + "/context" +
                     std::to_string(c.context) + "/bucket" +
                     std::string(ops::context_bucket_name(c.bucket)) + "/prefix" +
                     std::to_string(int(c.prefix)) + (c.graph ? "/graph" : "/eager"),
                 {{"suite", c.batch > 8 ? "concurrency" : "swa"},
                  {"execution", c.graph ? "graph" : "eager"}}});
        suite.add(std::move(catalogue), [=](auto selected) {
            Cache cache(window, boundary, heads);
            int failures = 0;
            for (auto i : selected) {
                auto c = cases[i];
                if (cache.block() && boundary) cache.set_block_boundary(c.context);
                if (cache.causal() && boundary) cache.set_causal_boundary(c.context, c.width);
                failures +=
                    run_case(cache, c.width, c.batch, c.context, c.bucket, c.prefix, c.graph);
            }
            return failures + cache.verify();
        });
    }
    suite.add("swa/window1024/large-fp16-values", [] {
        Cache cache(1024);
        std::fill(cache.v.begin(), cache.v.end(), 65504.F);
        cache.v_bits = fp16_bits(cache.v);
        cache.device_v.copy_from_host(cache.v_bits.data(), cache.v_bits.size() * 2);
        const auto failures = run_case(cache, 8, 1, 1031, ContextBucket::K2, Prefix::Full, false);
        return failures + cache.verify();
    });
    suite.add("swa/causal/future-perturbation", [] {
        Cache cache(2048, false, 2);
        const auto failures =
            run_case(cache, 8, 1, 2049, ContextBucket::K8, Prefix::Full, true, false, true);
        return failures + cache.verify();
    });
    for (const auto& [window, heads] :
         {std::pair{1024, 8}, {2048, 2}, {2048, 4}, {2048, 8}, {4096, 8}})
        suite.add("swa/cross-bucket/window" + std::to_string(window) + "/h" + std::to_string(heads),
                  [=] {
                      Cache cache(window, false, heads);
                      const auto failures =
                          run_case(cache, 8, 4, 64, ContextBucket::K2, Prefix::Mixed, true, true);
                      return failures + cache.verify();
                  },
                  {{"execution", "graph"}});
    suite.add("swa/capacity", [] {
        int failures = 0;
        constexpr ContextBucketRange buckets{ContextBucket::K2, ContextBucket::M1};
        for (auto [query_heads, heads, window] :
             {std::tuple{16, 2, 2048}, {16, 4, 2048}, {32, 8, 2048}, {24, 8, 1024}})
            for (int batch = 1; batch <= 8; ++batch) {
                const ops::AttentionHeadGeometry geometry{D, query_heads, heads};
                const auto capacity =
                    window == 1024 ? ops::block_sliding_window_attention_workspace_capacity_bytes
                    : heads == 2   ? ops::causal_sliding_window_attention_workspace_capacity_bytes
                                   : ops::sliding_window_attention_workspace_capacity_bytes;
                for (auto [lo, hi] : {std::pair{1, 16}, {4, 5}, {8, 9}}) {
                    std::size_t peak = 0;
                    buckets.for_each([&](ContextBucket bucket) {
                        for (int width = lo; width <= hi; ++width)
                            peak = std::max(
                                peak, capacity(geometry, window, bucket, batch, width, width));
                    });
                    failures += peak != capacity(geometry, window, buckets, batch, lo, hi);
                }
            }
        const auto reject = [&](auto&& fn) {
            try {
                fn();
                ++failures;
            } catch (const std::invalid_argument&) {}
        };
        const ops::AttentionHeadGeometry geometry{D, 32, 8};
        for (ContextBucketRange invalid : {ContextBucketRange{ContextBucket::K8, ContextBucket::K2},
                                           ContextBucketRange{static_cast<ContextBucket>(255)}}) {
            reject([&] {
                (void)ops::sliding_window_attention_workspace_capacity_bytes(geometry, 2048,
                                                                             invalid, 1, 1, 16);
            });
        }
        reject([&] {
            (void)ops::sliding_window_attention_workspace_capacity_bytes({128, 16, 4}, 4096,
                                                                         buckets, 1, 1, 16);
        });
        reject([&] {
            (void)ops::sliding_window_attention_graph_profile(
                geometry, 2048, static_cast<ContextBucket>(255), 1, 8);
        });
        reject([&] {
            (void)ops::sliding_window_attention_graph_profile({D, 24, 8}, 1024, ContextBucket::K2,
                                                              1, 8);
        });
        reject([&] {
            (void)ops::block_sliding_window_attention_graph_profile(geometry, 2048,
                                                                    ContextBucket::K2, 1, 8);
        });
        reject([&] {
            (void)ops::sliding_window_attention_workspace_capacity_bytes({D, 24, 8}, 1024, buckets,
                                                                         1, 1, 16);
        });
        reject([&] {
            (void)ops::block_sliding_window_attention_workspace_capacity_bytes(geometry, 2048,
                                                                               buckets, 1, 1, 16);
        });
        const ops::AttentionHeadGeometry causal_geometry{D, 16, 2};
        const auto causal_profile  = ops::causal_sliding_window_attention_graph_profile;
        const auto causal_capacity = ops::causal_sliding_window_attention_workspace_capacity_bytes;
        reject([&] { (void)causal_profile(geometry, 2048, ContextBucket::K2, 1, 8); });
        reject([&] { (void)causal_profile(causal_geometry, 4096, ContextBucket::K2, 1, 8); });
        reject([&] { (void)causal_profile(causal_geometry, 2048, ContextBucket::K2, 0, 8); });
        reject([&] { (void)causal_profile(causal_geometry, 2048, ContextBucket::K2, 1, 17); });
        reject([&] { (void)causal_capacity(causal_geometry, 2048, buckets, 1, 8, 7); });
        reject([&] {
            (void)causal_profile(causal_geometry, 2048, static_cast<ContextBucket>(255), 1, 8);
        });
        if (failures) std::cerr << "SWA workspace or profile validation failed\n";
        return failures;
    });
    return suite.main(argc, argv);
}
