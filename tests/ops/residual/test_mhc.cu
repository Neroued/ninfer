#include "ninfer/ops/residual/mhc.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "common/testing/residual/mhc_reference.h"
#include "../common/poison_arena.cuh"
#include "../common/test_support.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::test_util;
using Word = std::uint16_t;

template <class T>
std::vector<T> download(const Tensor& t) {
    std::vector<T> result(t.numel());
    CUDA_CHECK(cudaMemcpy(result.data(), t.data, t.bytes(), cudaMemcpyDeviceToHost));
    return result;
}

struct Buffer {
    CanaryDeviceBuffer storage;
    Tensor t;

    Buffer(int id, DType type, std::initializer_list<int> shape)
        : storage(id, Tensor::metadata(type, shape).bytes()), t(storage.span(), type, shape) {}

    template <class T>
    void upload(const std::vector<T>& values) {
        REQUIRE(values.size() * sizeof(T) == t.bytes());
        h2d_sync(t.data, values.data(), t.bytes());
    }
};

struct Parameter {
    Buffer buf;
    std::vector<float> fp;
    std::vector<Word> bf;
    Tensor host;

    Parameter(int id, DType type, int n, int seed)
        : buf(id, type, {n}), fp(make_host_f32(n, seed, 1.25F)), bf(make_host_bf16(n, seed, 1.25F)),
          host(type == DType::FP32 ? static_cast<void*>(fp.data()) : static_cast<void*>(bf.data()),
               MemoryKind::Cpu, -1, type, {n}) {
        h2d_sync(buf.t.data, host.data, host.bytes());
    }
};

void check_normalized(const Tensor& t, const std::vector<double>& expected) {
    auto words = download<Word>(t);
    auto stats = compare_bf16_vs_f64(words, expected);
    CHECK(stats.rel_l2 < 0.0025);
    double excess = 0;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const double error = std::abs(common::bf16_bits_to_float(words[i]) - expected[i]);
        excess             = std::max(excess, error - std::abs(expected[i]) / 256.);
    }
    CHECK(excess < 0.0002);
}

void check_pre(const MhcPreOutputs& out, const common::MhcReferencePre& ref) {
    check_normalized(out.block_input, ref.block_input);
    auto q = compare_f32_vs_f64(download<float>(out.coefficients.post), ref.post);
    auto c = compare_f32_vs_f64(download<float>(out.coefficients.mix), ref.mix);
    if (out.coefficients.pre.data) {
        auto pre = compare_f32_vs_f64(download<float>(out.coefficients.pre), ref.pre);
        CHECK(pre.max_abs < 5e-5);
    }
    CHECK(q.max_abs < 5e-5);
    CHECK(c.max_abs < 5e-5);
}

enum class Mode { Standard, Interleaved, GatesOnly, RoundedMean, Unrounded };
enum class Data { Normal, Zero, Tiny, Large, ExtremeLogits };

struct Case {
    MhcGeometry g;
    int m;
    int iterations;
    bool fp32;
    bool alias;
    bool replay;
    Mode mode = Mode::Standard;
    Data data = Data::Normal;
};

void run_case(const DeviceContext& dev, Case test) {
    auto [g, m, it, fp, alias, replay, mode, data] = test;
    const bool extended                            = mode != Mode::Standard;
    const bool external      = mode == Mode::Interleaved || mode == Mode::Unrounded;
    const bool round         = mode == Mode::Interleaved || mode == Mode::RoundedMean;
    const bool export_hidden = extended && mode != Mode::GatesOnly && data != Data::Large;
    int h = g.hidden, s = g.streams, k = g.residual_width(), a = g.projection_rows(),
        id = dev.device_id();
    CAPTURE(h);
    CAPTURE(s);
    CAPTURE(m);
    CAPTURE(it);
    CAPTURE(alias);
    CAPTURE(fp);
    CAPTURE(static_cast<int>(mode));
    CAPTURE(static_cast<int>(data));
    auto exec         = dev.compute_view();
    auto stream       = cuda_stream_of(exec);
    constexpr auto bf = DType::BF16, f32 = DType::FP32;
    Buffer x(id, bf, {h, s, m}), y(id, bf, {h, m}), next(id, bf, {h, s, m}), u(id, bf, {h, m}),
        post(id, f32, {s, m}), mix(id, f32, {s, s, m}), nq(id, f32, {s, m}), nc(id, f32, {s, s, m}),
        proj(id, bf, {k, a}), np(id, f32, {s, m}), prior(id, f32, {s, m}),
        collapsed(id, bf, {h, m});
    auto weights = make_host_bf16(a * k, 111, 0.017F);
    proj.upload(weights);
    Parameter base(id, extended || fp ? f32 : bf, a, 123),
        scale(id, extended || (fp != replay) ? f32 : bf, 3, 124), gamma(id, fp ? f32 : bf, h, 125);
    if (data == Data::ExtremeLogits) {
        // One saturated column, a near-epsilon column, and underflowing tails.
        // Set the bias directly so the test isolates the Sinkhorn iterations.
        std::fill(scale.fp.begin(), scale.fp.end(), 0.F);
        for (int i = 0; i < 2 * s; ++i) base.fp[i] = i % 2 ? 120.F : -120.F;
        for (int i = 0; i < s; ++i)
            for (int j = 0; j < s; ++j)
                base.fp[(i + 2) * s + j] = j == 0 ? 0.F : j == 1 ? -45.F - i : -150.F - i;
        scale.buf.upload(scale.fp);
        base.buf.upload(base.fp);
    }
    MhcPreWeights w{{}, base.buf.t, scale.buf.t, gamma.buf.t};
    Weight& f     = w.projection;
    f.memory_kind = MemoryKind::Device;
    f.device_id   = id;
    f.ndim        = 2;
    f.layout      = QuantLayout::Contiguous;
    f.qtype       = QType::BF16;
    f.n = f.shape[0] = f.padded_shape[0] = a;
    f.k = f.shape[1] = f.padded_shape[1] = k;
    f.qdata = f.payload = proj.t.data;
    f.payload_bytes     = proj.t.bytes();
    MhcPreWeights host{f, base.host, scale.host, gamma.host};
    host.projection.qdata = host.projection.payload = weights.data();
    host.projection.memory_kind                     = MemoryKind::Cpu;
    host.projection.device_id                       = -1;
    MhcParams p{.coeff_epsilon    = 0.001F,
                .branch_epsilon   = 0.002F,
                .pre_epsilon      = 0.003F,
                .sinkhorn_epsilon = 0.0004F,
                .post_multiplier  = 1.6F,
                .sinkhorn_iters   = it};
    if (extended)
        p = {.coeff_epsilon              = 1.e-20F,
             .branch_epsilon             = 1.e-20F,
             .pre_epsilon                = 0.F,
             .sinkhorn_epsilon           = 1.e-20F,
             .sinkhorn_iters             = it,
             .round_pre_collapse_to_bf16 = round};
    const float final_eps    = extended ? 1.e-20F : 0.01F;
    const auto* external_pre = external ? &prior.t : nullptr;
    MhcCoefficients prev{post.t, mix.t};
    MhcPreOutputs out{u.t, {nq.t, nc.t}};
    if (extended) out.coefficients.pre = np.t;
    auto& updated = alias ? x.t : next.t;

    // Bounded dyadic inputs make the old-stream dot products exactly representable
    // in FP32. A missed BF16 boundary then shows up independently of FMA ordering.
    auto dyadic = [](int count, int seed) {
        auto v = make_host_f32(count, seed, 1.F);
        for (auto& val : v) val = std::round(val * 128) / 128;
        return v;
    };
    auto q = dyadic(s * m, 140), c = dyadic(s * s * m, 141);
    std::vector<float> gates;
    auto set_gates = [&](int seed) {
        if (!external) return;
        gates = dyadic(s * m, seed);
        for (float& value : gates) value = std::abs(value);
        prior.upload(gates);
    };
    set_gates(144);
    post.upload(q);
    mix.upload(c);
    auto inputs = [&](int count, int seed) {
        std::vector<Word> words;
        words.reserve(count);
        float amplitude = data == Data::Zero    ? 0.F
                          : data == Data::Tiny  ? 0x1p-36F
                          : data == Data::Large ? 0x1p+24F
                                                : 1.F;
        for (float val : dyadic(count, seed))
            words.push_back(common::float_to_bf16_bits_rn(amplitude * val));
        return words;
    };
    auto hx = inputs(k * m, 142), hy = inputs(h * m, 143);
    hy[0] = 0x8000; // The expansion copy preserves signed zero.
    x.upload(hx);
    y.upload(hy);
    int cols = m % 3 == 0 ? 3 : 1, batches = m / cols;
    int pitch = h + (cols == 1 ? 0 : 3), batch_stride = pitch * cols + (cols == 1 ? 0 : 7);
    Buffer tap(id, bf, {batch_stride * batches});
    Tensor view(tap.storage.span(), bf, {h, cols, batches});
    view.nb[1] = pitch * 2;
    view.nb[2] = batch_stride * 2;
    std::vector<Word> expected_tap(tap.t.numel(), 0xa5a5);
    Tensor host_view = view;
    host_view.data   = expected_tap.data();
    auto reference_post = [&] {
        return common::reference_mhc_post_f64(g, hx, hy, q, c, gamma.host, final_eps, &host_view,
                                              gates, round);
    };
    auto ref           = reference_post();
    auto check_rounded = [&](const Tensor& t, const std::vector<Word>& words) {
        auto values = download<Word>(t);
        // Compare the rounded post and tap numerically. The untouched padding
        // and expanded embedding have byte-copy contracts.
        REQUIRE(values.size() == words.size());
        std::size_t errors = 0;
        for (std::size_t i = 0; i < words.size(); ++i) {
            if (words[i] == 0xa5a5) {
                errors += values[i] != words[i];
            } else {
                auto actual   = common::bf16_bits_to_float(values[i]);
                auto expected = common::bf16_bits_to_float(words[i]);
                errors += !(std::abs(actual - expected) <= 2.e-6F + std::abs(expected) / 256.F);
            }
        }
        CHECK(errors == 0);
    };
    // When the gate itself is computed, tiny FP32 projection errors can place
    // a collapse on the other side of a BF16 midpoint. Check the complete chain
    // against FP64 and the rounding boundary separately with the emitted gates.
    std::vector<float> measured;
    auto check_branch = [&](const std::vector<Word>& input, const common::MhcReferencePre& golden) {
        if (mode != Mode::RoundedMean) {
            check_pre(out, golden);
            return;
        }
        auto full = compare_bf16_vs_f64(download<Word>(u.t), golden.block_input);
        CHECK(full.rel_l2 < 0.0025);
        if (out.coefficients.pre.data) measured = download<float>(np.t);
        auto rounded = golden;
        // One RN_BF16 after the FP32 inner product, then independent FP64 RMS.
        for (int col = 0; col < m; ++col) {
            auto* v       = rounded.block_input.data() + col * h;
            double square = 0;
            for (int d = 0; d < h; ++d) {
                float sum = 0;
                for (int i = 0; i < s; ++i) {
                    const auto x = common::bf16_bits_to_float(input[(col * s + i) * h + d]);
                    sum          = std::fma(measured[col * s + i], x, sum);
                }
                v[d] = common::bf16_bits_to_float(common::float_to_bf16_bits_rn(sum));
                square += v[d] * v[d];
            }
            for (int d = 0; d < h; ++d) {
                const float gain = fp ? gamma.fp[d] : common::bf16_bits_to_float(gamma.bf[d]);
                v[d] *= gain / std::sqrt(square / h + p.branch_epsilon);
            }
        }
        check_pre(out, rounded);
    };
    auto poison_output = [&] {
        test_poison::poison_bf16_qnan(u.storage.span(), stream);
        test_poison::poison_f32_qnan(nq.storage.span(), stream);
        test_poison::poison_f32_qnan(nc.storage.span(), stream);
        if (out.coefficients.pre.data) test_poison::poison_f32_qnan(np.storage.span(), stream);
        if (export_hidden) test_poison::poison_bf16_qnan(collapsed.storage.span(), stream);
    };
    auto run = [&](std::size_t bytes, auto fn, bool graph = false) {
        CanaryDeviceBuffer scratch(id, bytes);
        WorkspaceArena arena(scratch.span());
        auto reset = [&] {
            test_poison::poison_f32_qnan(scratch.span(), stream);
            poison_output();
        };
        reset();
        fn(arena);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (graph) {
            cudaGraph_t captured{};
            cudaGraphExec_t executable{};
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            fn(arena);
            CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
            for (int step = 0; step < 2; ++step) {
                hx = inputs(k * m, 155 + step);
                hy = inputs(h * m, 157 + step);
                set_gates(159 + step);
                x.upload(hx);
                y.upload(hy);
                reset();
                CUDA_CHECK(cudaGraphLaunch(executable, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                ref = reference_post();
                check_rounded(updated, ref.residual);
                check_rounded(tap.t, expected_tap);
                check_branch(ref.residual,
                             common::reference_mhc_pre_f64(g, ref.residual, host, p, gates));
            }
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            CUDA_CHECK(cudaGraphDestroy(captured));
        }
        CHECK(arena.used_bytes() == 0);
        CHECK(arena.peak_bytes() == bytes);
        CHECK(scratch.verify_guards());
    };

    mhc_post(x.t, y.t, prev, updated, exec);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    check_rounded(updated, ref.residual);
    if (alias) x.upload(hx);

    run(mhc_post_mean_norm_workspace_capacity_bytes(g, m, m), [&](auto& arena) {
        mhc_post_mean_norm(x.t, y.t, prev, gamma.buf.t, final_eps, u.t, arena, exec, external_pre,
                           round, export_hidden ? &collapsed.t : nullptr);
    });
    check_normalized(u.t, ref.hidden);
    if (export_hidden) check_rounded(collapsed.t, ref.collapsed_pre_norm);

    run(mhc_pre_workspace_capacity_bytes(g, m, m),
        [&](auto& arena) { mhc_pre(x.t, w, p, out, arena, exec, external_pre); });
    check_branch(hx, common::reference_mhc_pre_f64(g, hx, host, p, gates));

    run(mhc_expand_pre_workspace_capacity_bytes(g, m, m),
        [&](auto& arena) { mhc_expand_pre(y.t, w, p, next.t, out, arena, exec, external_pre); });
    auto expanded = common::reference_mhc_expand(g, hy);
    CHECK(download<Word>(next.t) == expanded);
    check_branch(expanded, common::reference_mhc_pre_f64(g, expanded, host, p, gates));

    const auto bytes = mhc_post_pre_workspace_capacity_bytes(g, m, m);
    auto fused_ref   = common::reference_mhc_pre_f64(g, ref.residual, host, p, gates);
    Tensor empty{};
    run(bytes, [&](auto& arena) {
        mhc_post_pre(x.t, y.t, prev, w, p, updated, out, arena, exec, fp ? &empty : nullptr,
                     external_pre);
    });
    check_rounded(updated, ref.residual);
    check_branch(ref.residual, fused_ref);
    if (alias) x.upload(hx);
    // Reuse the measured gates above as the reference for the same rounded
    // collapse with the optional coefficient output omitted.
    if (mode == Mode::RoundedMean) out.coefficients.pre = {};
    run(
        bytes,
        [&](auto& arena) {
            mhc_post_pre(x.t, y.t, prev, w, p, updated, out, arena, exec, &view, external_pre);
        },
        replay);
    check_rounded(updated, ref.residual);
    check_rounded(tap.t, expected_tap);
    if (!replay) check_branch(ref.residual, fused_ref);
    for (auto* b : {&x, &y, &next, &u, &post, &mix, &nq, &nc, &proj, &tap, &np, &prior, &collapsed,
                    &base.buf, &scale.buf, &gamma.buf})
        CHECK(b->storage.verify_guards());
}
} // namespace

TEST_CASE("mHC projection, Sinkhorn, in-place update, strided mean and mutated graph replay") {
    DeviceContext dev(0);
    for (Case test : std::vector<Case>{{{256, 2}, 6, 1, false, true, true},
                                       {{1024, 3}, 5, 7, true, false, false},
                                       {{1536, 4}, 3, 20, true, true, false},
                                       {{80, 7}, 9, 3, false, false, false}})
        run_case(dev, test);
    for (int h : {4096, 5120}) {
        const MhcGeometry g{h, 4};
        for (Case test : std::vector<Case>{{g, 1, 20, false, false, false},
                                           {g, 6, 3, true, true, true},
                                           {g, 15, 1, false, true, false},
                                           {g, 24, 20, false, true, false},
                                           {g, 32, 20, true, false, false},
                                           {g, 48, 20, true, false, false},
                                           {g, 57, 7, true, false, false},
                                           {g, 64, 20, false, true, true},
                                           {g, 97, 7, false, true, false},
                                           {g, 151, 20, true, true, false},
                                           {g, 384, 20, false, false, false},
                                           {g, 512, 20, true, true, false},
                                           {g, 1029, 20, true, true, false}})
            run_case(dev, test);
    }
}

TEST_CASE("mHC interleaved gates, BF16 collapse and optional pre-norm output") {
    DeviceContext dev(0);
    for (auto g :
         {MhcGeometry{256, 3}, MhcGeometry{5120, 2}, MhcGeometry{4096, 4}, MhcGeometry{5120, 4}}) {
        for (auto mode : {Mode::GatesOnly, Mode::RoundedMean, Mode::Unrounded, Mode::Interleaved})
            run_case(dev, {g, 6, 20, true, true, mode == Mode::Interleaved, mode});
        for (auto data : {Data::Zero, Data::Tiny, Data::Large, Data::ExtremeLogits})
            run_case(dev, {g, 1, 20, false, true, false, Mode::Interleaved, data});
    }
    for (int h : {4096, 5120}) {
        for (int m : {1, 4, 12, 48, 97, 151, 512, 613}) {
            run_case(dev, {{h, 4}, m, 20, m % 2 == 0, m % 2 != 0, m == 613, Mode::Interleaved});
        }
    }
    for (int m : {2, 8, 16, 24, 32, 41, 64, 112, 113, 128, 256, 513, 1024, 2048, 4096})
        run_case(dev, {{5120, 4}, m, 20, false, false, false, Mode::Interleaved});
    run_case(dev, {{5120, 4}, 17, 20, true, false, false, Mode::Interleaved, Data::ExtremeLogits});
}

TEST_CASE("mHC public capacity is the high water across the inclusive token interval") {
    for (auto query :
         {mhc_pre_workspace_capacity_bytes, mhc_post_pre_workspace_capacity_bytes,
          mhc_expand_pre_workspace_capacity_bytes, mhc_post_mean_norm_workspace_capacity_bytes}) {
        for (auto g : {MhcGeometry{4096, 4}, MhcGeometry{5120, 4}, MhcGeometry{1024, 3}}) {
            for (int first : {1, 5, 17, 211, 552}) {
                std::size_t high = 0;
                for (int m = first; m <= 4096; ++m) high = std::max(high, query(g, m, m, 0));
                CHECK(query(g, first, 4096, 0) == high);
            }
        }
    }
}
