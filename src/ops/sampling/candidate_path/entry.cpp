#include "ops/common/host/operands.h"
#include "ninfer/ops/candidate_selector.h"
#include "ops/sampling/candidate_path/plan.h"

#include <array>
#include <climits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {
constexpr const char* kOp = "candidate_selector_path";

namespace operand = common::operand;
using candidate_path_detail::CodebookPlanes;
using candidate_path_detail::kCodebookGroup;
using candidate_path_detail::kCodebookGroups;
using candidate_path_detail::kCodebookRank;

struct ValidatedCodebook {
    CodebookPlanes planes;
    operand::Range data, scales;
    QType type;
    int rows;
};

ValidatedCodebook validate_codebook(const Tensor& codebook, const char* name, Device device) {
    const int rows = codebook.ne[1];
    if (rows < 1) throw std::invalid_argument("candidate_selector_path: empty codebook");
    operand::tensor(codebook, DType::BF16, {kCodebookRank, rows}, 16, kOp, name, device);
    return {{codebook.data, nullptr}, operand::range(codebook, kOp), {}, QType::BF16, rows};
}

ValidatedCodebook validate_codebook(const Weight& codebook, const char* name, Device device) {
    operand::device(codebook.device, device, kOp, name);
    const int rows  = codebook.n;
    const bool q8   = codebook.qtype == QType::Q8_G32_FP16;
    const bool bf16 = codebook.qtype == QType::BF16;
    const bool valid_layout =
        (bf16 && codebook.layout == QuantLayout::Contiguous) ||
        (q8 && codebook.layout == QuantLayout::RowSplit && codebook.group == kCodebookGroup &&
         codebook.group_size == kCodebookGroup && codebook.scale_dtype == DType::FP16 &&
         operand::aligned(codebook.scales, 4));
    if (!valid_layout || rows < 1 || codebook.k != kCodebookRank || codebook.ndim != 2 ||
        codebook.shape[0] != rows || codebook.shape[1] != kCodebookRank ||
        codebook.padded_shape[0] != rows || codebook.padded_shape[1] != kCodebookRank ||
        codebook.qhigh || !operand::aligned(codebook.qdata, 16)) {
        throw std::invalid_argument(std::string(kOp) + ": invalid " + name);
    }
    const auto data_bytes = operand::bytes(rows, kCodebookRank * (q8 ? 1 : 2), kOp);
    const auto scales =
        q8 ? operand::range(codebook.scales, operand::bytes(rows, kCodebookGroups * 2, kOp), kOp)
           : operand::Range{};
    return {{codebook.qdata, q8 ? codebook.scales : nullptr},
            operand::range(codebook.qdata, data_bytes, kOp),
            scales,
            codebook.qtype,
            rows};
}

template <class Codebook>
void execute(CandidateSelectorInput input, const Tensor& ids, const Tensor& unary,
             const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
             const Codebook& predecessor, const Codebook& successor, int token_domain,
             const Tensor& positions, const SamplingConfig* configs, Tensor& drafts, Tensor& q,
             const Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
             CudaExecutionView execution) {
    const int steps = ids.ne[1], batch = ids.ne[2];
    if (steps < 1 || steps > 15 || batch < 1 || std::int64_t(steps) * batch > INT_MAX)
        throw std::invalid_argument("candidate_selector_path: invalid K/B geometry");
    if (workspace.device() != execution.device())
        throw std::invalid_argument("candidate_selector_path: workspace belongs to another device");
    const auto pred = validate_codebook(predecessor, "predecessor codebook", execution.device());
    const auto succ = validate_codebook(successor, "successor codebook", execution.device());
    if (pred.type != succ.type || pred.rows != succ.rows)
        throw std::invalid_argument(
            "candidate_selector_path: codebook types and row counts must match");
    if (token_domain < 1 || token_domain > pred.rows)
        throw std::invalid_argument("candidate_selector_path: invalid token domain");

    const auto tensor = [&](const Tensor& t, DType type, std::initializer_list<int> shape,
                            const char* name, std::size_t alignment = 16) {
        operand::tensor(t, type, shape, alignment, kOp, name, execution.device());
    };
    tensor(hidden, DType::BF16, {kCodebookRank, steps, batch}, "projected hidden");
    tensor(anchors, DType::I32, {batch}, "anchors", alignof(std::int32_t));
    tensor(positions, DType::I32, {batch}, "positions", alignof(std::int32_t));
    tensor(drafts, DType::I32, {steps, batch}, "drafts", alignof(std::int32_t));
    tensor(q, DType::FP32, {16, steps, batch}, "proposal q");
    tensor(ids, DType::I32, {16, steps, batch}, "candidate IDs");
    if (input == CandidateSelectorInput::Candidates)
        tensor(unary, DType::FP32, {16, steps, batch}, "unary scores");
    else
        tensor(keys, DType::I64, {16, steps, batch, 2}, "gathered keys", 8);
    if (!operand::aligned(configs, alignof(SamplingConfig)))
        throw std::invalid_argument("candidate_selector_path: invalid configs");

    std::array<operand::Range, 14> ranges;
    auto next = ranges.begin();
    *next++   = operand::range(ids, kOp);
    *next++   = operand::range(input == CandidateSelectorInput::Candidates ? unary : keys, kOp);
    *next++   = operand::range(hidden, kOp);
    *next++   = operand::range(anchors, kOp);
    *next++   = pred.data;
    *next++   = succ.data;
    *next++   = operand::range(positions, kOp);
    *next++   = operand::range(drafts, kOp);
    *next++   = operand::range(q, kOp);
    *next++   = operand::range(configs, batch * sizeof(SamplingConfig), kOp);
    if (pred.type == QType::Q8_G32_FP16) {
        *next++ = pred.scales;
        *next++ = succ.scales;
    }
    if (confidence.data) {
        tensor(confidence, DType::FP32, {steps, batch}, "confidence", alignof(float));
        *next++ = operand::range(confidence, kOp);
    }
    if (live_rows.data) {
        tensor(live_rows, DType::I32, {batch}, "live rows", alignof(std::int32_t));
        *next++ = operand::range(live_rows, kOp);
    }
    const std::span<const operand::Range> operands(ranges.begin(), next);
    operand::disjoint(operands, kOp);
    candidate_path_detail::execute_candidate_path(
        input, ids, unary, keys, hidden, anchors, {pred.type, pred.planes, succ.planes}, positions,
        configs, drafts, q, confidence, live_rows, operands, workspace, execution.stream());
}
} // namespace

std::size_t candidate_selector_path_workspace_capacity_bytes(CandidateSelectorInput input,
                                                             int min_steps, int max_steps,
                                                             int min_batch, int max_batch) {
    if (min_steps < 1 || max_steps > 15 || max_steps < min_steps || min_batch < 1 ||
        max_batch < min_batch || std::int64_t(max_steps) * max_batch > INT_MAX)
        throw std::invalid_argument("selector workspace: invalid K/B interval");
    WorkspaceLayoutBuilder layout;
    // The Lattice allocation grows with B, then disappears at the Direct route boundary.
    for (int k = min_steps; k <= max_steps; ++k)
        for (int b :
             {max_batch,
              std::min(max_batch, candidate_path_detail::maximum_lattice_batch(input, k))}) {
            if (b < min_batch || b > max_batch) continue;
            auto scope = layout.scope();
            (void)candidate_path_detail::allocate_selector_workspace(
                layout, candidate_path_detail::select_candidate_path(input, k, b), k, b);
        }
    return layout.peak_bytes();
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Tensor& predecessor,
                             const Tensor& successor, int token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& q,
                             const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Tensor& predecessor, const Tensor& successor, int token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& ids,
                             Tensor& drafts, Tensor& q, const Tensor& live_rows,
                             MemoryArena& workspace, CudaExecutionView execution) {
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Tensor& predecessor,
                             const Tensor& successor, int token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& q,
                             Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    common::operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Tensor& predecessor, const Tensor& successor, int token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& ids,
                             Tensor& drafts, Tensor& q, Tensor& confidence, const Tensor& live_rows,
                             MemoryArena& workspace, CudaExecutionView execution) {
    common::operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Weight& predecessor,
                             const Weight& successor, int token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& q,
                             const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Weight& predecessor, const Weight& successor, int token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& ids,
                             Tensor& drafts, Tensor& q, const Tensor& live_rows,
                             MemoryArena& workspace, CudaExecutionView execution) {
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, {}, live_rows, workspace,
            execution);
}

void candidate_selector_path(const Tensor& ids, const Tensor& unary, const Tensor& hidden,
                             const Tensor& anchors, const Weight& predecessor,
                             const Weight& successor, int token_domain, const Tensor& positions,
                             const SamplingConfig* configs, Tensor& drafts, Tensor& q,
                             Tensor& confidence, const Tensor& live_rows, MemoryArena& workspace,
                             CudaExecutionView execution) {
    common::operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::Candidates, ids, unary, {}, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}

void candidate_selector_path(const Tensor& keys, const Tensor& hidden, const Tensor& anchors,
                             const Weight& predecessor, const Weight& successor, int token_domain,
                             const Tensor& positions, const SamplingConfig* configs, Tensor& ids,
                             Tensor& drafts, Tensor& q, Tensor& confidence, const Tensor& live_rows,
                             MemoryArena& workspace, CudaExecutionView execution) {
    common::operand::contiguous_nonnull(confidence, kOp, "confidence", execution.device());
    execute(CandidateSelectorInput::GatheredKeys, ids, {}, keys, hidden, anchors, predecessor,
            successor, token_domain, positions, configs, drafts, q, confidence, live_rows,
            workspace, execution);
}
} // namespace ninfer::ops
