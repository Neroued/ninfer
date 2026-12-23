#include "common/residual/mhc_operands.h"
#include "ninfer/core/execution_arena.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops::common::mhc {
namespace {
constexpr int Unlimited = std::numeric_limits<int>::max();

Plan projection(int width, int hidden, int threads, int vector, int last) {
    return {Method::Projection, hidden, width / hidden, threads, vector, last};
}

Plan post(int threads, int vector, int last, Method method = Method::Post) {
    return {method, threads * vector, 0, threads, vector, last};
}

Plan select(Form form, MhcGeometry g, int columns) {
    const int kHidden = g.hidden;
    if (g.streams != 4 || (kHidden != 4096 && kHidden != 5120))
        return {Method::Generic, 0, 0, 0, 0, Unlimited};
    // Each public form owns its cache-independent schedule and reduction crossovers.
    switch (form) {
    case Form::Pre: {
        if (columns == 1)
            return {Method::VectorProjection, 0, kHidden / 512, kHidden / 8 + 32, 8, 1};
        // One vector per worker overlaps the immutable X reload with projection.
        // Wider rows favor fewer finish warps as the number of columns grows.
        const int vector_end = kHidden == 4096 ? 96 : 8;
        if (columns <= vector_end) return projection(kHidden, 64, kHidden / 8 + 32, 8, vector_end);
        if (columns <= 64) return projection(kHidden, 64, kHidden / 16 + 32, 16, 64);
        if (columns <= 128) return projection(kHidden, 128, 512, 4, 128);
        if (columns <= 608) return projection(kHidden, 128, 128, 8, 608);
        return {Method::ClusterProjection, 0, 0, 0, 0, Unlimited};
    }
    case Form::ExpandPre:
        if (columns == 1)
            return {Method::VectorProjection, 0, kHidden / 512, kHidden / 8 + 32, 8, 1};
        if (columns <= 16) return projection(kHidden, 64, kHidden / 16 + 32, 16, 16);
        if (columns <= 96) return projection(kHidden, 64, kHidden / 8 + 32, 8, 96);
        if (columns <= 512) return projection(kHidden, 256, 128, 8, 512);
        return {Method::ClusterProjection, 0, 0, 0, 0, Unlimited};
    case Form::PostPre: {
        if (columns <= 16) return projection(kHidden, 64, kHidden / 16 + 32, 16, 16);
        // A dependent finish can start as the last eight-column partition is issued.
        const int dependent_end = kHidden == 4096 ? 128 : 96;
        if (columns <= dependent_end)
            return projection(kHidden, 64, kHidden / 8 + 32, 8, dependent_end);
        if (columns <= 128) return projection(kHidden, 128, 512, 4, 128);
        if (columns < 448) return projection(kHidden, 128, 128, 8, 447);
        return {Method::ClusterProjection, 0, 0, 0, 0, Unlimited};
    }
    case Form::Post:
        if (columns <= 32) return post(128, 8, 32);
        // Keep the four-value tile while the grid fits in one wave. Pairs
        // improve utilization as the second wave fills, without a barrier.
        if (columns <= 48) return post(128, 4, 48);
        if (columns <= 64) return post(128, 2, 64);
        if (columns <= 128) return post(128, 8, 128);
        if (columns <= 256) return post(256, 4, 256);
        if (kHidden == 4096 && columns <= 384) return post(128, 8, 384, Method::StreamingPost);
        if (kHidden == 4096 && columns <= 512) return post(256, 4, 512, Method::StreamingPost);
        if (kHidden == 4096 && columns <= 1024) return post(256, 4, 1024);
        return post(512, 1, Unlimited);
    case Form::PostMeanNorm:
        if (columns <= 4) return {Method::SplitMean, 128, kHidden / 128, 128, 4, 4};
        if (columns <= 8) return {Method::SplitMean, 256, kHidden / 256, 128, 4, 8};
        if (columns <= 16) return {Method::ClusterMean, kHidden / 4, 0, kHidden / 32, 4, 16};
        if (columns <= 512) return {Method::Mean, kHidden, 0, kHidden / 16, 8, 512};
        return {Method::Mean, kHidden, 0, kHidden == 4096 ? 1024 : 640, 4, Unlimited};
    }
    throw std::logic_error("mhc: invalid form");
}

constexpr const char* kOp = "mhc";

void require(bool value, const char* reason) {
    if (!value) throw std::invalid_argument(std::string(kOp) + ": " + reason);
}

struct Range {
    std::uintptr_t begin, end;
};

bool aligned(const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

Range range_of(const void* p, std::size_t bytes) {
    auto a = reinterpret_cast<std::uintptr_t>(p);
    require(bytes <= UINTPTR_MAX - a, "operand range overflow");
    return {a, a + bytes};
}

void disjoint(Range a, Range b) {
    require(a.end <= b.begin || b.end <= a.begin, "overlapping operands");
}

// Only actual live ranges are checked: unrelated arena storage may share backing.
struct Validation {
    int device;
    MhcGeometry g;

    void check_device(MemoryKind kind, int id) const {
        require(is_device_memory(kind) && id == device, "operand on wrong device");
    }

    std::array<Range, 16> inputs{}, outputs{};
    int input_count = 0, output_count = 0;

    Range tensor(const Tensor& t, DType type, std::initializer_list<int> dims, const char* name) {
        check_device(t.memory_kind, t.device_id);
        if (!aligned(t.data) || t.dtype != type || !t.is_contiguous())
            throw std::invalid_argument(std::string("mhc: expected aligned contiguous ") + name);
        int i = 0;
        for (int d : dims) require(t.ne[i++] == d, name);
        while (i < 4) require(t.ne[i++] == 1, name);
        return range_of(t.data, t.bytes());
    }

    void input(const Tensor& t, DType type, std::initializer_list<int> dims, const char* name) {
        inputs[input_count++] = tensor(t, type, dims, name);
    }

    void parameter(const Tensor& t, std::initializer_list<int> dims, const char* name) {
        if (t.dtype != DType::BF16 && t.dtype != DType::FP32)
            throw std::invalid_argument(std::string(kOp) + ": " + name +
                                        " requires BF16 or FP32 storage");
        input(t, t.dtype, dims, name);
    }

    void output(const Tensor& t, DType type, std::initializer_list<int> dims, const char* name,
                bool residual_alias = false) {
        output_range(tensor(t, type, dims, name), residual_alias);
    }

    void output_range(Range range, bool residual_alias = false) {
        for (int i = residual_alias ? 1 : 0; i < input_count; ++i) disjoint(range, inputs[i]);
        for (int i = 0; i < output_count; ++i) disjoint(range, outputs[i]);
        outputs[output_count++] = range;
    }

    void scratch(MemorySpan span) {
        check_device(span.kind, span.device_id);
        const auto range = range_of(span.data, span.bytes);
        for (int i = 0; i < input_count; ++i) disjoint(range, inputs[i]);
        for (int i = 0; i < output_count; ++i) disjoint(range, outputs[i]);
    }

    void weights(const MhcPreWeights& w) {
        const auto& f = w.projection;
        check_device(f.memory_kind, f.device_id);
        const int kRows = g.projection_rows(), kWidth = g.residual_width();
        require(f.qtype == QType::BF16 && f.layout == QuantLayout::Contiguous && f.ndim == 2 &&
                    f.n == kRows && f.k == kWidth && f.shape[0] == kRows && f.shape[1] == kWidth &&
                    f.shape[2] == 1 && f.shape[3] == 1 && f.padded_shape[0] == kRows &&
                    f.padded_shape[1] == kWidth && f.padded_shape[2] == 1 &&
                    f.padded_shape[3] == 1 && !f.qhigh && !f.scales && f.high_plane_bytes == 0 &&
                    f.group_size == 0 && f.group == 0 &&
                    f.payload_bytes >= std::size_t(kRows) * kWidth * 2 && aligned(f.qdata),
                "projection requires compact BF16 [S*(S+2), S*H]");
        inputs[input_count++] = range_of(f.qdata, std::size_t(kRows) * kWidth * 2);
        parameter(w.base, {kRows}, "base");
        parameter(w.scale, {3}, "scale");
        parameter(w.gamma, {g.hidden}, "gamma");
    }
};

void parameters(const MhcParams& p) {
    require(p.pre_epsilon == 0.F || (p.pre_epsilon > 0.F && std::isnormal(p.pre_epsilon)),
            "pre epsilon must be zero or a positive normal FP32 value");
    for (float value : {p.coeff_epsilon, p.branch_epsilon, p.sinkhorn_epsilon, p.post_multiplier})
        require(value > 0 && std::isnormal(value),
                "parameters must be positive normal FP32 values");
    require(p.sinkhorn_iters > 0, "Sinkhorn iterations must be positive");
}

void validate_geometry(MhcGeometry g) {
    require(g.valid() && std::int64_t(g.streams) * (g.streams + 2LL) <= INT32_MAX &&
                std::int64_t(g.hidden) * g.streams <= INT32_MAX,
            "invalid geometry");
}

std::size_t scratch_bytes(Form f, MhcGeometry g, Plan p, int m) {
    std::size_t n = m;
    switch (p.method) {
    case Method::Projection:
    case Method::VectorProjection:
        // The last record ends with its square sum.
        return ((n * p.partials - 1) * 32 + 25) * sizeof(float);
    case Method::SplitMean:
        return n * (g.hidden + p.partials) * sizeof(float);
    case Method::Generic:
        if (f == Form::Post) return 0;
        return n * (f == Form::PostMeanNorm ? g.hidden : g.streams) * sizeof(float);
    default:
        return 0;
    }
}
} // namespace

std::size_t capacity(Form form, MhcGeometry g, int first, int last, int sm, bool stage_packet) {
    validate_geometry(g);
    require(sm > 0 && first > 0 && last >= first, "invalid SM count or column interval");
    std::size_t maximum = 0;
    for (std::int64_t cursor = first; cursor <= last;) {
        const auto plan = select(form, g, static_cast<int>(cursor));
        const int end   = std::min(last, plan.interval_end);
        // Tap and untapped use the same scratch. Each region is monotone in M.
        auto bytes = scratch_bytes(form, g, plan, end);
        if (stage_packet && form != Form::Post && form != Form::PostMeanNorm) {
            // The staging matrix and the partials coexist. Maximize their
            // combined size within each schedule before taking the peak.
            SizingArena sizing;
            (void)sizing.alloc_bytes(bytes);
            (void)sizing.alloc_tensor(DType::BF16, {g.hidden, end});
            bytes = sizing.used_bytes();
        }
        maximum = std::max(maximum, bytes);
        cursor  = std::int64_t(end) + 1;
    }
    return maximum;
}

Dispatch validate(const Request& request, WorkspaceArena* arena, int device_id, bool stage_packet) {
    auto& [form, x, block, c, weights, p, updated, outputs, final_gamma, final_epsilon, hidden,
           mean_tap, aux, external_pre_mix, collapse_pre_mix, round_collapse_to_bf16,
           collapsed_pre_norm_out] = request;
    const bool expand    = form == Form::ExpandPre;
    const auto& geometry = expand ? *updated : x;
    const MhcGeometry g{geometry.ne[0], geometry.ne[1]};
    validate_geometry(g);
    const int kHidden = g.hidden, kStreams = g.streams;
    const int m = geometry.ne[2];
    require(m > 0, "columns must be positive");
    const auto plan = select(form, g, m);
    Validation v{device_id, g};
    if (expand)
        v.input(x, DType::BF16, {kHidden, m}, "embedding");
    else
        v.input(x, DType::BF16, {kHidden, kStreams, m}, "residual");
    BoundOperands o;
    o.geometry = g;
    o.residual = x.data;
    o.columns  = m;
    if (block) {
        v.input(*block, DType::BF16, {kHidden, m}, "block output");
        v.input(c->post, DType::FP32, {kStreams, m}, "post coefficients");
        v.input(c->mix, DType::FP32, {kStreams, kStreams, m}, "mix coefficients");
        if (aux && aux->data) {
            v.input(*aux, DType::BF16, {kHidden, m}, "auxiliary block output");
            o.aux = aux->data;
        }
        o.block = block->data;
        o.post  = static_cast<const float*>(c->post.data);
        o.mix   = static_cast<const float*>(c->mix.data);
    }
    if (weights) {
        parameters(*p);
        v.weights(*weights);
        o.projection = weights->projection.qdata;
        o.base       = weights->base.data;
        o.scale      = weights->scale.data;
        o.gamma      = weights->gamma.data;
        o.base_type  = weights->base.dtype;
        o.scale_type = weights->scale.dtype;
        o.gamma_type = weights->gamma.dtype;
        o.parameters = *p;
    }
    if (external_pre_mix && external_pre_mix->data) {
        require(weights != nullptr && outputs != nullptr,
                "external_pre_mix requires pre/expand_pre/post_pre form");
        v.input(*external_pre_mix, DType::FP32, {kStreams, m}, "external pre_mix");
        o.external_pre_mix = static_cast<const float*>(external_pre_mix->data);
    }
    if (collapse_pre_mix && collapse_pre_mix->data) {
        require(final_gamma != nullptr, "collapse_pre_mix requires post_mean_norm form");
        v.input(*collapse_pre_mix, DType::FP32, {kStreams, m}, "collapse pre_mix");
        o.collapse_pre_mix = static_cast<const float*>(collapse_pre_mix->data);
    }
    o.round_collapse_to_bf16 = round_collapse_to_bf16;
    if (updated) {
        // Shapes/strides are checked independently below, so pointer equality implies exact view.
        v.output(*updated, DType::BF16, {kHidden, kStreams, m}, "updated residual",
                 !expand && updated->data == x.data);
        o.updated = updated->data;
    }
    if (outputs) {
        const auto* packet      = outputs->packet;
        const auto* packet_plan = outputs->packet_plan;
        require(bool(packet) == bool(packet_plan), "packet and plan must be supplied together");
        if (packet && packet_plan->packet_bytes) {
            const auto storage = packet->opaque_storage;
            v.check_device(storage.kind, storage.device_id);
            require(aligned(storage.data) && storage.bytes >= packet_plan->packet_bytes,
                    "insufficient or misaligned packet storage");
            v.output_range(range_of(storage.data, packet_plan->packet_bytes));
        }
        if (outputs->block_input.data)
            v.output(outputs->block_input, DType::BF16, {kHidden, m}, "block input");
        else
            require(packet_plan && !packet_plan->requires_bf16 && packet_plan->packet_bytes,
                    "missing BF16 block input");
        v.output(outputs->coefficients.post, DType::FP32, {kStreams, m}, "next post coefficients");
        v.output(outputs->coefficients.mix, DType::FP32, {kStreams, kStreams, m},
                 "next mix coefficients");
        o.output    = outputs->block_input.data;
        o.next_post = static_cast<float*>(outputs->coefficients.post.data);
        o.next_mix  = static_cast<float*>(outputs->coefficients.mix.data);
        if (outputs->coefficients.pre.data) {
            v.output(outputs->coefficients.pre, DType::FP32, {kStreams, m},
                     "next pre coefficients");
            o.next_pre = static_cast<float*>(outputs->coefficients.pre.data);
        } else {
            require(o.external_pre_mix == nullptr,
                    "external_pre_mix requires non-empty out.coefficients.pre");
        }
    }
    if (final_gamma) {
        require(final_epsilon > 0 && std::isfinite(final_epsilon),
                "final epsilon must be positive and finite");
        v.parameter(*final_gamma, {kHidden}, "final gamma");
        v.output(*hidden, DType::BF16, {kHidden, m}, "hidden");
        o.gamma                     = final_gamma->data;
        o.gamma_type                = final_gamma->dtype;
        o.output                    = hidden->data;
        o.parameters.branch_epsilon = final_epsilon;
        if (collapsed_pre_norm_out && collapsed_pre_norm_out->data) {
            v.output(*collapsed_pre_norm_out, DType::BF16, {kHidden, m},
                     "collapsed pre-norm output");
            o.collapsed_pre_norm_out = collapsed_pre_norm_out->data;
        }
    }
    if (mean_tap && mean_tap->data) {
        const auto& tap = *mean_tap;

        v.check_device(tap.memory_kind, tap.device_id);
        require(aligned(tap.data) && tap.dtype == DType::BF16 && tap.ne[0] == kHidden &&
                    tap.ne[1] > 0 && tap.ne[2] > 0 && std::int64_t(tap.ne[1]) * tap.ne[2] == m &&
                    tap.ne[3] == 1 && tap.nb[0] == 2,
                "expected BF16 mean tap [H,C,B], C*B=M");
        std::int64_t bytes = 2LL * kHidden;
        // Allow either order of the two outer axes and padding after each feature vector.
        int inner = tap.nb[1] <= tap.nb[2] ? 1 : 2;
        for (int dim : {inner, 3 - inner}) {
            auto stride = tap.nb[dim];
            auto n      = tap.ne[dim] - 1;
            require(stride > 0 && stride % 2 == 0 &&
                        (!n || (stride >= bytes && stride <= (INT64_MAX - bytes) / n)),
                    "invalid mean tap stride");
            bytes += stride * n;
        }
        v.output_range(range_of(tap.data, bytes));
        o.mean_tap          = tap.data;
        o.tap_columns       = tap.ne[1];
        o.tap_column_stride = tap.nb[1] / 2;
        o.tap_batch_stride  = tap.ne[2] == 1 || tap.nb[2] / 2 == o.tap_column_stride * o.tap_columns
                                  ? 0
                                  : tap.nb[2] / 2;
    }
    const auto bytes = scratch_bytes(form, g, plan, m);
    MemorySpan scratch{};
    if (bytes) {
        scratch = arena->alloc_bytes(bytes);
        v.scratch(scratch);
    }
    if (stage_packet && outputs && !o.output) {
        auto staging = arena->alloc_tensor(DType::BF16, {kHidden, m});
        v.scratch(staging.memory_span());
        o.output = staging.data;
    }
    return {o, plan, reinterpret_cast<float*>(scratch.data)};
}
} // namespace ninfer::ops::common::mhc
