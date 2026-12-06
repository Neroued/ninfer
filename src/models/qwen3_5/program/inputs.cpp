#include "models/qwen3_5/program/internal.h"
#include "core/transfer.h"
#include "models/qwen3_5/execution/text.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen3_5::detail {
namespace {

void bind_row(FrameIngressView& input, std::size_t index, const ExecutionRow& row) {
    input.live_rows[index]          = 1;
    input.frontiers[index]          = static_cast<std::int32_t>(row.main_frontier);
    input.sampling_positions[index] = static_cast<std::int32_t>(row.main_frontier);
    input.history_skip[index]       = row.main_frontier == 0;
    input.backend_frontiers[index]  = static_cast<std::int32_t>(row.backend_frontier);
    input.main_table_rows[index]    = static_cast<std::int32_t>(row.main_table.index);
    input.backend_table_rows[index] =
        row.backend_table ? static_cast<std::int32_t>(row.backend_table->index) : -1;
    input.state_source_offsets[index]      = row.state_offsets.source;
    input.state_destination_offsets[index] = row.state_offsets.destination;
    input.residency_slots[index] = static_cast<std::int32_t>(row.member.residency.lane.value);
    input.rope_deltas[index]     = row.rope_delta;
}

template <class T>
std::span<T> host_values(const Tensor& tensor) {
    return {static_cast<T*>(tensor.data), static_cast<std::size_t>(tensor.numel())};
}

ops::RaggedSequenceView bind_ragged(const RaggedPrefillMetadata<Tensor>& host,
                                    const RaggedPrefillMetadata<Tensor>& device, int segments) {
    if (!segments) return {};
    const auto cu      = host_values<std::int32_t>(host.cu_seqlens).first(segments + 1);
    const auto lengths = host_values<std::int32_t>(host.seq_lengths).first(segments);
    ops::populate_ragged_host_metadata(lengths, cu, lengths,
                                       host_values<std::int32_t>(host.token_to_seq));
    return {device.cu_seqlens.slice(0, 0, segments + 1), device.seq_lengths.slice(0, 0, segments),
            device.token_to_seq.slice(0, 0, cu.back()), cu};
}

void bind_mtp_segment(PackedMtpMetadata<Tensor>& meta, int index, int main_segment, int length,
                      const ExecutionRow& row) {
    const auto skip                                           = row.main_frontier == 0 ? 1 : 0;
    host_values<std::int32_t>(meta.ragged.seq_lengths)[index] = length - skip;
    host_values<std::int32_t>(meta.input_segments)[index]     = main_segment;
    host_values<std::int32_t>(meta.previous_rows)[index]      = index;
    host_values<std::int32_t>(meta.skip_first)[index]         = skip;
    host_values<std::int64_t>(meta.source_offsets)[index]     = row.state_offsets.source;
    host_values<std::int32_t>(meta.backend_tables)[index]     = row.backend_table->index;
    auto rope = host_values<std::int32_t>(meta.previous_rope);
    std::ranges::copy(row.tail_rope_position, rope.begin() + 3 * index);
}

} // namespace

ops::SamplingConfig RankProgramImpl::sampling_config(const ExecutionRow& row,
                                                     const SamplingInput& input,
                                                     std::size_t compact_row) const {
    const auto& values = input.parameters;
    ops::SamplingConfig result;
    result.temperature       = values.temperature;
    result.top_k             = values.top_k;
    result.top_p             = values.top_p;
    result.min_p             = values.min_p;
    result.presence_penalty  = values.presence_penalty;
    result.frequency_penalty = values.frequency_penalty;
    result.seed              = values.seed;
    if (values.presence_penalty != 0.0F || values.frequency_penalty != 0.0F) {
        result.token_counts = static_cast<std::int32_t*>(
            resources.token_counts
                .slice(1, static_cast<std::int32_t>(row.member.residency.lane.value), 1)
                .data);
    }
    if (input.constrained) {
        const auto mask = resources.frame.masks.slice(2, static_cast<std::int32_t>(compact_row), 1);
        result.mask     = {static_cast<const std::uint32_t*>(mask.data), mask.ne[0]};
    }
    return result;
}

void RankProgramImpl::upload_ingress() {
    CUDA_CHECK(
        cudaMemcpyAsync(resources.frame.ingress.data, resources.frame.host_ingress_bytes.data,
                        resources.frame.ingress.bytes, cudaMemcpyHostToDevice, device.stream()));
}

void RankProgramImpl::upload_input(std::uint32_t width, std::uint32_t batch) {
    auto host  = resources.frame.host_input_view(static_cast<int>(width), static_cast<int>(batch));
    auto input = resources.frame.input_view(static_cast<int>(width), static_cast<int>(batch));
    CUDA_CHECK(cudaMemcpyAsync(input.ids.data, host.ids.data, input.ids.bytes(),
                               cudaMemcpyHostToDevice, device.stream()));
    upload_positions(width, batch);
}

void RankProgramImpl::upload_positions(std::uint32_t width, std::uint32_t batch) {
    auto host  = resources.frame.host_input_view(static_cast<int>(width), static_cast<int>(batch));
    auto input = resources.frame.input_view(static_cast<int>(width), static_cast<int>(batch));
    for (const auto pair : {std::pair{host.cache_positions, input.cache_positions},
                            std::pair{host.rope_positions, input.rope_positions}}) {
        CUDA_CHECK(cudaMemcpyAsync(pair.second.data, pair.first.data, pair.second.bytes(),
                                   cudaMemcpyHostToDevice, device.stream()));
    }
}

void RankProgramImpl::initialize_forward(ComputeOperation& operation, const ForwardWork& work) {
    if (operation.rows.empty()) {
        operation.rows     = work.rows;
        operation.sampling = work.sampling;
        operation.batch    = static_cast<std::uint32_t>(work.rows.size());
        operation.shape    = work.shape;
        operation.dead_positions.resize(operation.batch);
        operation.result = Result{ForwardResult{}};
    }
    if (std::holds_alternative<ForwardWork>(operation.request.work.operation) &&
        work.purpose == ForwardPurpose::Prefill && !work.inputs.front().visual) {
        initialize_packed_prefill(operation, work);
        return;
    }
    const auto index   = operation.forward_row;
    const auto& window = work.inputs[index];
    const auto offset  = operation.forward_offset;
    const auto columns = static_cast<std::uint32_t>(window.tokens.size());
    const auto end     = std::min(columns, offset + prefill_chunk);
    auto& row          = operation.rows[index];
    row                = work.rows[index];
    if (offset) {
        row.source_state         = row.destination_state;
        row.state_offsets.source = row.state_offsets.destination;
        row.main_frontier += offset;
        row.backend_frontier = backend == SpeculativeBackend::Mtp ? row.main_frontier - 1
                               : resources.dflash                 ? row.main_frontier
                                                                  : 0;
        for (int axis = 0; axis < 3; ++axis)
            row.tail_rope_position[axis] = window.rope_positions[axis * columns + offset - 1];
    }
    operation.width        = end - offset;
    operation.row_finished = false;
    auto& frame            = resources.frame;
    frame.bind_rows(1);
    frame.clear_ingress();
    bind_row(frame.host_ingress, 0, row);
    frame.host_ingress.valid_columns[0] = static_cast<std::int32_t>(operation.width);
    if (work.sample != SamplePurpose::None)
        frame.host_ingress.sampling[0] = sampling_config(row, work.sampling[index], index);
    frame.host_ingress.sampling_positions[0] += operation.width;
    for (int axis = 0; axis < 3; ++axis)
        frame.host_ingress.previous_rope[axis] = row.tail_rope_position[axis];
    upload_ingress();
    operation.input_embeddings.reset();
    if (!operation.width) return;
    auto host = frame.host_input_view(static_cast<int>(operation.width), 1);
    std::copy_n(window.tokens.begin() + offset, operation.width,
                static_cast<TokenId*>(host.ids.data));
    auto* positions = static_cast<std::int32_t*>(host.cache_positions.data);
    for (std::uint32_t i = 0; i < operation.width; ++i)
        positions[i] = static_cast<std::int32_t>(row.main_frontier + i);
    auto* rope = static_cast<std::int32_t*>(host.rope_positions.data);
    for (int axis = 0; axis < 3; ++axis)
        std::copy_n(window.rope_positions.begin() + axis * columns + offset, operation.width,
                    rope + axis * operation.width);
    upload_input(operation.width, 1);
    const auto prompt_begin = window.prompt_begin + offset;
    if (window.visual) { install_visual_embeddings(operation, *window.visual, prompt_begin); }
}

void RankProgramImpl::install_visual_embeddings(ComputeOperation& operation,
                                                const qwen::VisionWork& visual,
                                                std::uint32_t prompt_begin) {
    auto& frame = resources.frame;
    if (!parameters.vision || !resources.vision)
        throw std::logic_error("Vision input has no prepared execution resources");
    auto& storage = *resources.vision;
    if (storage.begin(visual.window)) {
        if (!visual.input) throw std::logic_error("Vision production has no encoder batch");
        const auto& batch = visual.input->batches.at(0);
        auto output       = storage.output(0, batch.features);
        qwen::VisionContext encoder(device.execution_view(), *parameters.profile->config.vision,
                                    *parameters.vision);
        const auto offset = std::holds_alternative<BranchWork>(operation.request.work.operation)
                                ? workspace_plan.branches->ids.region.offset
                                : 0;
        const auto bytes  = encoder.encode(
            batch, output, resources.workspace_storage.span().subspan(offset), storage.staging());
        storage.produced(bytes);
        workspace_peak = std::max(workspace_peak, offset + bytes);
    }
    const auto slices =
        vision::embedding_slices(*visual.window.plan, prompt_begin, operation.width);
    if (!slices.empty()) {
        const auto input = frame.input_view(operation.width, 1);
        auto embeddings  = frame.input_embeddings.slice(1, 0, operation.width);
        ops::embedding(input.ids.view({static_cast<int>(operation.width)}),
                       parameters.text.token_embedding, embeddings, device.execution_view());
        std::size_t offset = 0;
        for (const auto& slice : slices) {
            const auto n = slice.destination_columns.size();
            auto host    = frame.host_visual_indices.slice(0, offset, n);
            auto indices = frame.visual_indices.slice(0, offset, n);
            std::copy(slice.destination_columns.begin(), slice.destination_columns.end(),
                      static_cast<std::int32_t*>(host.data));
            copy_bytes_async({indices.data, indices.bytes(), indices.device},
                             {host.data, host.bytes(), host.device, true}, device.execution_view());
            auto source = storage.output(slice.source_begin, n);
            ops::scatter(source, indices, embeddings, device.execution_view());
            offset += n;
        }
        operation.input_embeddings =
            embeddings.view({embeddings.ne[0], static_cast<int>(operation.width), 1});
    }
}

void RankProgramImpl::initialize_packed_prefill(ComputeOperation& operation,
                                                const ForwardWork& work) {
    auto& frame     = resources.frame;
    auto& storage   = *frame.packed_prefill;
    auto& meta      = storage.host;
    auto& packed    = operation.packed_prefill.emplace();
    auto& processed = std::get<ForwardResult>(operation.result->output).processed_tokens;
    processed.reserve(operation.batch);
    for (const auto& input : work.inputs) {
        processed.push_back(static_cast<std::uint32_t>(input.tokens.size()));
        operation.width += processed.back();
    }

    const int tokens = static_cast<int>(operation.width);
    FrameInputView host;
    if (tokens) host = frame.host_input_view(tokens, 1);
    const auto lengths            = host_values<std::int32_t>(meta.ragged.seq_lengths);
    const auto main_tables        = host_values<std::int32_t>(meta.main_tables);
    const auto backend_tables     = host_values<std::int32_t>(meta.backend_tables);
    const auto source             = host_values<std::int64_t>(meta.source_offsets);
    const auto destination        = host_values<std::int64_t>(meta.destination_offsets);
    const auto sampled_offsets    = host_values<std::int64_t>(meta.sampled_offsets);
    const auto sampling_positions = host_values<std::int32_t>(meta.sampling_positions);
    const auto sample_live        = host_values<std::int32_t>(meta.live_rows);
    const auto sample_residencies = host_values<std::int32_t>(meta.residency_slots);
    int col = 0, segments = 0, mtp_segments = 0, dflash_col = 0;
    const int dflash_window =
        meta.dflash ? execution::dimension(parameters.profile->config.draft->sliding_window.value_or(0))
                    : 0;
    frame.bind_rows(operation.batch);
    frame.clear_ingress();
    for (std::uint32_t b = 0; b < operation.batch; ++b) {
        const auto& row   = operation.rows[b];
        const auto& input = work.inputs[b];
        const auto len    = static_cast<int>(processed[b]);
        bind_row(frame.host_ingress, b, row);
        frame.host_ingress.valid_columns[b] = len;
        if (len) {
            lengths[segments]        = len;
            main_tables[segments]    = frame.host_ingress.main_table_rows[b];
            backend_tables[segments] = frame.host_ingress.backend_table_rows[b];
            source[segments]         = row.state_offsets.source;
            destination[segments]    = row.state_offsets.destination;
            auto* ids                = static_cast<TokenId*>(host.ids.data);
            auto* positions          = static_cast<std::int32_t*>(host.cache_positions.data);
            auto* rope               = static_cast<std::int32_t*>(host.rope_positions.data);
            std::ranges::copy(input.tokens, ids + col);
            for (int t = 0; t < len; ++t)
                positions[col + t] = static_cast<std::int32_t>(row.main_frontier) + t;
            for (int axis = 0; axis < 3; ++axis)
                std::copy_n(input.rope_positions.begin() + axis * len, len,
                            rope + axis * tokens + col);
            if (meta.mtp && (row.main_frontier || len > 1))
                bind_mtp_segment(*meta.mtp, mtp_segments++, segments, len, row);
            if (meta.dflash) {
                const int retained = std::min(len, dflash_window);
                host_values<std::int32_t>(meta.dflash->ragged.seq_lengths)[segments] = retained;
                auto indices = host_values<std::int32_t>(meta.dflash->source_indices);
                for (int t = 0; t < retained; ++t)
                    indices[dflash_col + t] = col + len - retained + t;
                dflash_col += retained;
            }
            ++segments;
            col += len;
        }
        storage.sample_slots[b] = -1;
        if (!operation.sampling.empty() && operation.sampling[b].sample) {
            const auto slot             = packed.sampled_count++;
            storage.sampled_rows[slot]  = static_cast<std::int32_t>(b);
            storage.sample_slots[b]     = slot;
            storage.host_sampling[slot] = sampling_config(row, operation.sampling[b], slot);
            sampled_offsets[slot] =
                len ? row.state_offsets.destination : row.state_offsets.source;
            sampling_positions[slot]    = static_cast<std::int32_t>(row.main_frontier) + len;
            sample_live[slot]           = 1;
            sample_residencies[slot]    = frame.host_ingress.residency_slots[b];
        }
    }
    packed.ragged = bind_ragged(meta.ragged, storage.device.ragged, segments);
    if (mtp_segments)
        packed.mtp_ragged = bind_ragged(meta.mtp->ragged, storage.device.mtp->ragged, mtp_segments);
    if (meta.dflash && segments)
        packed.dflash_local_ragged =
            bind_ragged(meta.dflash->ragged, storage.device.dflash->ragged, segments);
    if (resources.dflash) upload_ingress();
    if (tokens) upload_input(operation.width, 1);
    CUDA_CHECK(cudaMemcpyAsync(storage.device_storage.data, storage.host_storage.data,
                               storage.device_storage.bytes, cudaMemcpyHostToDevice,
                               device.stream()));
}

void RankProgramImpl::initialize_decode(ComputeOperation& operation, const DecodeWork& work) {
    auto& frame        = resources.frame;
    operation.batch    = static_cast<std::uint32_t>(work.rows.size());
    const auto& route  = work.plan->route();
    const auto extents = work.plan->verify_drafts();
    operation.shape    = route.shape;
    operation.width    = route.width;
    operation.dead_positions.resize(operation.batch);
    operation.rows.reserve(operation.batch);
    operation.sampling.reserve(operation.batch);
    frame.bind_rows(operation.shape.rows);
    frame.clear_ingress();
    for (std::size_t i = 0; i < work.rows.size(); ++i) {
        const auto& row = work.rows[i];
        operation.rows.push_back(row.binding);
        operation.sampling.push_back(row.sampling);
        operation.read_drafts_for_masks |= row.sampling.constrained && extents[i] != 0;
        bind_row(frame.host_ingress, i, row.binding);
        frame.host_ingress.anchors[i] = row.anchor;
        frame.host_ingress.proposal_valid_columns[i] =
            extents[i] ? static_cast<int>(draft_window + 1) : 0;
        frame.host_ingress.proposal_live_rows[i] = extents[i] != 0;
        frame.host_ingress.sampling[i]           = sampling_config(row.binding, row.sampling, i);
        for (int axis = 0; axis < 3; ++axis)
            frame.host_ingress.previous_rope[axis * operation.shape.rows + i] =
                row.binding.tail_rope_position[axis];
    }
    prepare_target_ingress(operation, extents);
    if (operation.verifies_drafts() && backend == SpeculativeBackend::Mtp)
        prepare_mtp_draft(operation);
    if (!graphs || resources.dflash) upload_ingress();
}

void RankProgramImpl::prepare_target_ingress(const ComputeOperation& operation,
                                             std::span<const std::uint32_t> extents) {
    auto& frame        = resources.frame;
    auto host          = frame.host_decode_view(static_cast<int>(operation.width),
                                                static_cast<int>(operation.shape.rows));
    auto* positions    = static_cast<std::int32_t*>(host.cache_positions.data);
    auto* rope         = static_cast<std::int32_t*>(host.rope_positions.data);
    const auto columns = operation.width * operation.shape.rows;
    for (std::size_t row = 0; row < operation.rows.size(); ++row) {
        const auto& binding                   = operation.rows[row];
        frame.host_ingress.extents[row]       = static_cast<int>(extents[row]);
        frame.host_ingress.valid_columns[row] = static_cast<int>(extents[row] + 1);
        frame.host_ingress.history_skip[row]  = binding.main_frontier == 0 || extents[row] > 0;
        for (std::uint32_t column = 0; column < operation.width; ++column) {
            const auto offset = row * operation.width + column;
            positions[offset] =
                static_cast<int>(binding.main_frontier + std::min(column, extents[row]));
            for (int axis = 0; axis < 3; ++axis)
                rope[axis * columns + offset] = positions[offset] + binding.rope_delta;
        }
    }
}

void RankProgramImpl::initialize_score(ComputeOperation& operation, const ScoreWork& work) {
    ForwardWork forward;
    forward.shape = work.shape;
    forward.rows.push_back(work.row);
    forward.inputs.push_back(work.input);
    operation.rows  = forward.rows;
    operation.batch = 1;
    operation.shape = work.shape;
    operation.dead_positions.resize(1);
    initialize_forward(operation, forward);
    operation.scores.resize(work.targets.size());
}

void RankProgramImpl::initialize_inputs(ComputeOperation& operation) {
    resources.work.reset();
    if (const auto* work = std::get_if<ForwardWork>(&operation.request.work.operation))
        initialize_forward(operation, *work);
    else if (const auto* work = std::get_if<DecodeWork>(&operation.request.work.operation))
        initialize_decode(operation, *work);
    else if (const auto* work = std::get_if<ScoreWork>(&operation.request.work.operation))
        initialize_score(operation, *work);
    else if (const auto* work = std::get_if<BranchWork>(&operation.request.work.operation))
        initialize_branch(operation, *work);
    else if (const auto* work = std::get_if<NormalizeWork>(&operation.request.work.operation)) {
        operation.rows  = work->rows;
        operation.batch = static_cast<std::uint32_t>(work->rows.size());
        operation.shape = work->shape;
        resources.frame.bind_rows(operation.shape.rows);
        resources.frame.clear_ingress();
        for (std::size_t i = 0; i < work->rows.size(); ++i)
            bind_row(resources.frame.host_ingress, i, work->rows[i]);
        upload_ingress();
    }
}

} // namespace ninfer::models::qwen3_5::detail
