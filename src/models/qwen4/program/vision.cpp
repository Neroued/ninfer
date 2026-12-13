#include "qwen4/program/vision.h"

#include "common/qwen/vision/media_cache.h"
#include "common/step_meta.h"
#include "ninfer/core/transfer.h"
#include "ninfer/error.h"
#include "ninfer/hash.h"
#include "ninfer/json/json.h"
#include "ninfer/ops/indexing.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::models::qwen4 {

std::shared_ptr<const text::Tokenizer> make_qwen4_tokenizer(const Qwen4Config& cfg,
                                                            const EmbeddedResources& resources) {
    static constexpr std::array<std::string_view, 3> visible{"</think>", "<tool_call>",
                                                             "</tool_call>"};
    const auto& config = resources.tokenizer_config_json;
    const bool qwen4 =
        !cfg.text.is_exp_family ||
        (!config.empty() &&
         json::Doc::parse(config).root().find("tokenizer_class").try_string() == "Qwen4Tokenizer");
    text::TokenizerResources input{resources.tokenizer_json, config};
    if (qwen4) input.visible_added_tokens = visible;
    return std::make_shared<const text::Tokenizer>(input);
}

struct VisionItemStore::State {
    std::mutex mutex;
    std::uint64_t next = 1;
    std::unordered_map<std::uint64_t, std::shared_ptr<const VisionHostEntry>> entries;
};

VisionItemStore::VisionItemStore() : state_(std::make_shared<State>()) {}

std::shared_ptr<void> VisionItemStore::insert_batch(std::vector<VisionHostEntry> entries,
                                                    std::vector<std::uint64_t>& handles) {
    struct Guard {
        std::shared_ptr<State> state;
        std::vector<std::uint64_t> ids;

        ~Guard() {
            std::lock_guard lock(state->mutex);
            for (const auto id : ids) state->entries.erase(id);
        }
    };

    auto guard   = std::make_shared<Guard>();
    guard->state = state_;
    guard->ids.reserve(entries.size());
    std::lock_guard lock(state_->mutex);
    for (auto& entry : entries) {
        const auto id = state_->next++;
        state_->entries.emplace(id, std::make_shared<const VisionHostEntry>(std::move(entry)));
        guard->ids.push_back(id);
    }
    handles = guard->ids;
    return guard;
}

std::shared_ptr<const VisionHostEntry> VisionItemStore::find(std::uint64_t handle) const {
    std::lock_guard lock(state_->mutex);
    const auto it = state_->entries.find(handle);
    return it == state_->entries.end() ? nullptr : it->second;
}

namespace {
constexpr std::string_view image_pad = "<|image_pad|>";
constexpr std::string_view video_pad = "<|video_pad|>";

std::vector<model::MediaPlaceholder> locate_media(const model::MultimodalExpandInput& input) {
    std::vector<model::MediaPlaceholder> pads;
    const auto text = input.rendered_prompt;
    if (input.placeholders.empty()) {
        std::size_t pos = 0;
        while (pos < text.size()) {
            const auto v = text.find(video_pad, pos);
            pos          = std::min(text.find(image_pad, pos), v);
            if (pos == std::string_view::npos) break;
            const auto end = pos + (pos == v ? video_pad : image_pad).size();
            if (!text::overlaps(input.literal_spans, pos, end))
                pads.push_back({pos, end, pads.size(), pos == v});
            pos = end;
        }
    } else {
        for (const auto& ph : input.placeholders)
            if (!text::overlaps(input.literal_spans, ph.byte_begin, ph.byte_end))
                pads.push_back(ph);
        std::ranges::sort(pads, {}, &model::MediaPlaceholder::byte_begin);
    }
    if (pads.size() != input.media.size())
        throw std::invalid_argument("Qwen4 media and placeholder counts differ");
    std::size_t cursor = 0;
    std::vector<bool> seen(pads.size());
    for (const auto& ph : pads) {
        if (ph.byte_begin < cursor || ph.byte_end > text.size() || ph.byte_end <= ph.byte_begin ||
            ph.media_index >= pads.size() || seen[ph.media_index] ||
            input.media[ph.media_index].kind != (ph.is_video ? "video" : "image") ||
            text.substr(ph.byte_begin, ph.byte_end - ph.byte_begin) !=
                (ph.is_video ? video_pad : image_pad))
            throw std::invalid_argument("Invalid Qwen4 media placeholder");
        seen[ph.media_index] = true;
        cursor               = ph.byte_end;
    }
    return pads;
}

class Qwen4MultimodalPreprocessor final : public model::MultimodalPreprocessor {
public:
    Qwen4MultimodalPreprocessor(const Qwen4Config& cfg, const Qwen4ContextLayout& layout,
                                std::shared_ptr<const text::Tokenizer> tok, VisionItemStore store,
                                std::size_t cache_bytes, std::uint32_t max_unit)
        : config_(cfg.vision.value()), options_(cfg.vision_preprocessor),
          block_tokens_(layout.compiled.block_tokens), tok_(std::move(tok)),
          store_(std::move(store)), cache_(cache_bytes),
          options_hash_(qwen::vision::hash_vision_options(config_, options_)), max_unit_(max_unit) {
        if (!tok_ || !block_tokens_)
            throw std::invalid_argument("Missing Qwen4 tokenizer or block size");
    }

    model::MultimodalExpandResult expand(const model::MultimodalExpandInput& input) override {
        if (input.media.empty()) return {};
        const auto pads = locate_media(input);
        // Byte markers and cuts are in the original prompt. Tokenize it once, then expand
        // each atomic pad and shift the semantic frontiers that follow it.
        std::vector<std::size_t> markers(input.semantic_byte_boundaries.begin(),
                                         input.semantic_byte_boundaries.end());
        std::vector<std::size_t> cuts(input.segment_boundaries.begin(),
                                      input.segment_boundaries.end());
        for (const auto& ph : pads) {
            markers.insert(markers.end(), {ph.byte_begin, ph.byte_end});
            cuts.insert(cuts.end(), {ph.byte_begin, ph.byte_end});
        }
        const auto encoded = tok_->encode_segmented_with_boundaries(input.rendered_prompt, markers,
                                                                    cuts, {}, input.literal_spans);
        model::MultimodalExpandResult result;
        auto& tokens = result.expanded_tokens;
        std::vector<VisionHostEntry> entries(pads.size() + 1);
        std::vector<qwen::vision::PreparedVisionItem> grids(pads.size());
        std::vector<qwen::vision::MediaTokenRun> runs;
        std::vector<std::size_t> frontiers;
        for (std::size_t i = 0; i < input.semantic_byte_boundaries.size(); ++i) {
            const auto& b = encoded.boundaries[i];
            frontiers.push_back(b.exact_frontier.value_or(b.stable_frontier));
        }
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < pads.size(); ++i) {
            const auto& ph   = pads[i];
            const auto begin = encoded.boundaries[frontiers.size() + 2 * i].exact_frontier;
            const auto end   = encoded.boundaries[frontiers.size() + 2 * i + 1].exact_frontier;
            if (!begin || !end || *end != *begin + 1)
                throw std::invalid_argument("Qwen4 media pad must encode as one token");
            tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor,
                          encoded.input_ids.begin() + *begin);
            cursor = *end;

            const auto& ref     = input.media[ph.media_index];
            const auto modality = ph.is_video ? qwen::vision::MediaModality::Video
                                              : qwen::vision::MediaModality::Image;
            auto content        = ref.content_hash;
            std::vector<std::uint8_t> bytes;
            if (content == Hash128{}) {
                bytes   = qwen::vision::decode_media_uri(ref.uri);
                content = hash128(std::as_bytes(std::span(bytes)));
            }
            const qwen::vision::MediaCacheKey key{content, modality, options_hash_};
            auto& item        = entries[ph.media_index].item;
            item              = cache_.get_or_build(key, [&] {
                if (bytes.empty()) bytes = qwen::vision::decode_media_uri(ref.uri);
                if (ph.is_video)
                    return qwen::vision::preprocess_video_bytes(bytes, config_, options_);
                return qwen::vision::preprocess_image_bytes(bytes, config_, options_);
            });
            const auto frames = static_cast<std::uint32_t>(item->grid.temporal);
            const auto count  = item->feature_count / frames;
            if (max_unit_ && count > max_unit_)
                throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                                   "Qwen4 vision unit needs " + std::to_string(count) +
                                       " tokens, limit " + std::to_string(max_unit_),
                                   {}, RequestErrorSource::Frontend);
            auto& grid         = grids[ph.media_index];
            grid.grid          = item->grid;
            grid.modality      = item->modality;
            grid.feature_count = item->feature_count;
            grid.patch_count   = item->patch_count;
            const auto start   = static_cast<std::uint32_t>(tokens.size());
            result.mm_tags.push_back({start / block_tokens_, content});
            tokens.insert(tokens.end(), item->feature_count, encoded.input_ids[*begin]);
            for (std::uint32_t t = 0; t < frames; ++t) {
                Hasher128 hash;
                hash.update("qwen4.vis.unit.v1");
                hash.update_value(content);
                hash.update_value(modality);
                hash.update_value(options_hash_);
                hash.update_value(t);
                const auto pos = start + t * count;
                runs.push_back({pos, count, static_cast<std::uint32_t>(ph.media_index), t});
                result.slices.push_back({0, hash.finish(), t, pos, count, 1,
                                         static_cast<std::uint32_t>(grid.grid.height),
                                         static_cast<std::uint32_t>(grid.grid.width)});
            }
        }
        tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor, encoded.input_ids.end());
        for (const auto frontier : frontiers) {
            auto expanded = frontier;
            for (std::size_t i = 0; i < pads.size(); ++i) {
                if (frontier < *encoded.boundaries[frontiers.size() + 2 * i + 1].exact_frontier)
                    break;
                expanded += grids[pads[i].media_index].feature_count - 1;
            }
            result.semantic_token_boundaries.push_back(static_cast<std::uint32_t>(expanded));
        }
        auto mrope = qwen::vision::compute_mrope_positions(
            static_cast<std::uint32_t>(tokens.size()), grids, runs, config_);
        entries.back().mrope_positions = std::move(mrope.positions);
        std::vector<std::uint64_t> handles;
        result.host_guard = store_.insert_batch(std::move(entries), handles);
        for (std::size_t i = 0; i < runs.size(); ++i)
            result.slices[i].media_handle = handles[runs[i].item_index];
        const auto delta = mrope.rope_delta;
        result.mrope     = {delta, delta, delta, true, handles.back()};
        return result;
    }

private:
    qwen::vision::VisionConfig config_;
    qwen::vision::VisionPreprocessorOptions options_;
    std::uint32_t block_tokens_;
    std::shared_ptr<const text::Tokenizer> tok_;
    VisionItemStore store_;
    qwen::vision::MediaPreprocessCache cache_;
    Hash128 options_hash_;
    std::uint32_t max_unit_;
};
} // namespace

std::shared_ptr<model::MultimodalPreprocessor>
make_qwen4_multimodal_preprocessor(const Qwen4Config& cfg, const Qwen4ContextLayout& layout,
                                   std::shared_ptr<const text::Tokenizer> tokenizer,
                                   VisionItemStore store, std::size_t media_cache_bytes,
                                   std::uint32_t max_vision_unit_tokens) {
    return std::make_shared<Qwen4MultimodalPreprocessor>(cfg, layout, std::move(tokenizer),
                                                         std::move(store), media_cache_bytes,
                                                         max_vision_unit_tokens);
}

void VisionEmbeddings::inject(Tensor& embedding, const ExecutionView& exec) const {
    if (features.data) ops::scatter(features, columns, embedding, exec);
}

Qwen4VisionRunner::Qwen4VisionRunner(const Qwen4Config& cfg, const Qwen4Weights& weights,
                                     VisionItemStore store, const model::RankIdentity& rank,
                                     vision::VisionOutputPool* pool, comm::CollectiveGroup* tp,
                                     comm::CollectiveGroup* pcp)
    : hidden_(static_cast<std::int32_t>(cfg.text.hidden_size)), store_(std::move(store)),
      pool_(pool), tp_(tp), pcp_(pcp) {
    if ((rank.tp.size > 1 && !tp_) || (rank.pcp.size > 1 && !pcp_))
        throw std::invalid_argument("Missing Qwen4 vision broadcast group");
    if (rank.tp.rank == 0 && rank.pcp.rank == 0) {
        if (!pool_ || pool_->bytes_per_feature() != cfg.text.hidden_size * sizeof(std::uint16_t) ||
            !weights.vision || !cfg.vision)
            throw std::invalid_argument("Missing Qwen4 vision encoder weights or output pool");
        encoder_.emplace(*cfg.vision, *weights.vision);
    }
}

std::size_t Qwen4VisionRunner::workspace_bytes(std::uint32_t max_unit_features,
                                               std::uint32_t max_tokens) const {
    SizingArena ws;
    const auto n = static_cast<std::int32_t>(max_tokens);
    (void)ws.alloc_tensor(DType::BF16, {hidden_, n});
    (void)ws.alloc_tensor(DType::I32, {2, n});
    if (encoder_) {
        auto scope = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {hidden_, static_cast<std::int32_t>(max_unit_features)});
        (void)ws.alloc_bytes(encoder_->workspace_bytes(max_unit_features));
    }
    (void)ws.alloc_tensor(DType::BF16, {hidden_, n});
    return ws.peak_bytes();
}

Qwen4VisionChunk Qwen4VisionRunner::prepare(std::span<const model::SequenceStepWork> rows,
                                            PinnedHostBuffer& staging, WorkspaceArena& ws,
                                            const ExecutionView& exec) {
    struct Slice {
        const model::MultimodalSliceRef* ref;
        std::uint32_t start, count, skip;
    };

    std::vector<Slice> slices;
    std::vector<std::int32_t> main_cols, hist_cols;
    std::size_t stage_bytes = 0;
    std::int32_t base = 0, history_base = 0;
    for (const auto& row : rows) {
        const auto n    = static_cast<std::uint32_t>(row.input_tokens.size());
        const auto skip = static_cast<std::uint32_t>(row.token_offset == 0 && n > 0);
        for (const auto& sl : row.multimodal_slices) {
            const auto begin = std::max(sl.token_position, row.token_offset);
            const auto end   = std::min(sl.token_position + sl.token_count, row.token_offset + n);
            if (begin >= end) continue;
            slices.push_back({&sl, begin - sl.token_position, end - begin, begin == 0 ? 1U : 0U});
            for (auto j = begin - row.token_offset; j < end - row.token_offset; ++j) {
                main_cols.push_back(base + j);
                if (j >= skip) hist_cols.push_back(history_base + j - skip);
            }
            if (encoder_) {
                const auto merge = encoder_->config().spatial_merge_size;
                stage_bytes += encoder_->staging_bytes(sl.token_count * merge * merge);
            }
        }
        base += n;
        history_base += n - skip;
    }
    if (slices.empty()) return {};
    const auto n  = static_cast<std::int32_t>(main_cols.size());
    const auto nh = static_cast<std::int32_t>(hist_cols.size());
    auto features = ws.alloc_tensor(DType::BF16, {hidden_, n});
    auto cols     = ws.alloc_tensor(DType::I32, {n + nh});
    if (staging.size() < stage_bytes + cols.bytes())
        staging = PinnedHostBuffer(stage_bytes + cols.bytes());
    auto indices = staging.span().subspan(stage_bytes, cols.bytes());
    auto* ptr    = reinterpret_cast<std::int32_t*>(indices.data);
    std::copy(main_cols.begin(), main_cols.end(), ptr);
    std::copy(hist_cols.begin(), hist_cols.end(), ptr + n);
    copy_bytes_async(cols.memory_span(), indices, exec);

    if (encoder_) {
        const auto block   = pool_->block_features();
        const auto bytes   = pool_->bytes_per_feature();
        std::size_t offset = 0, dest = 0;
        for (const auto& slice : slices) {
            const auto& sl = *slice.ref;
            const auto key = sl.cache_key == Hash128{} ? Hash128{sl.media_handle, sl.temporal_index}
                                                       : sl.cache_key;
            auto unit      = pool_->acquire_or_lookup(key, sl.token_count);
            try {
                if (!unit.cache_hit) {
                    const auto entry = store_.find(sl.media_handle);
                    if (!entry || !entry->item)
                        throw std::runtime_error("Expired Qwen4 media handle");
                    const auto batch = qwen::vision::build_unit_encoder_batch(
                        *entry->item, sl.temporal_index, encoder_->config());
                    if (batch.features != sl.token_count)
                        throw std::invalid_argument("Qwen4 feature count differs from media slice");
                    auto scope = ws.scope();
                    auto output =
                        ws.alloc_tensor(DType::BF16, {hidden_, static_cast<int>(batch.features)});
                    const auto size = encoder_->staging_bytes(batch.patches);
                    encoder_->encode(batch, output, ws, staging.span().subspan(offset, size), exec);
                    offset += size;
                    for (std::uint32_t i = 0; i < batch.features; i += block) {
                        const auto len = bytes * std::min(block, batch.features - i);
                        copy_bytes_async(pool_->block_span(unit.blocks[i / block]).subspan(0, len),
                                         output.const_memory_span().subspan(i * bytes, len), exec);
                    }
                }
                // Gather now so later units in the same chunk can evict this one.
                for (auto i = slice.start; i < slice.start + slice.count;) {
                    const auto len = std::min(block - i % block, slice.start + slice.count - i);
                    copy_bytes_async(features.memory_span().subspan(dest * bytes, len * bytes),
                                     pool_->const_block_span(unit.blocks[i / block])
                                         .subspan((i % block) * bytes, len * bytes),
                                     exec);
                    i += len;
                    dest += len;
                }
                pool_->release_pin(key);
            } catch (...) {
                // A miss is published on acquisition. Never retain partially encoded features.
                pool_->reset_all();
                throw;
            }
        }
    }
    for (auto* group : {tp_, pcp_}) {
        if (group)
            group->enqueue({comm::Collective::Broadcast, features.dtype,
                            static_cast<std::size_t>(features.numel()), comm::Reduction::Sum, 0},
                           features.const_memory_span(), features.memory_span(), &exec);
    }
    Qwen4VisionChunk out;
    out.main = {features, cols.slice(0, 0, n)};
    if (nh == 0) return out;
    out.history = {features, cols.slice(0, n, nh)};
    if (nh != n) {
        // A prompt can start directly with a pad. That first embedding has no causal pair.
        out.history.features = ws.alloc_tensor(DType::BF16, {hidden_, nh});
        int src = 0, dst = 0;
        for (const auto& slice : slices) {
            const auto len = static_cast<int>(slice.count - slice.skip);
            if (len > 0)
                copy_bytes_async(out.history.features.slice(1, dst, len).memory_span(),
                                 features.slice(1, src + slice.skip, len).const_memory_span(),
                                 exec);
            src += slice.count;
            dst += len;
        }
    }
    return out;
}
} // namespace ninfer::models::qwen4
