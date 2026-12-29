#include "ninfer/engine/control_bus.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::engine {

// ---------- Binary Wire Codec for CollectiveEnvelope & StepOutcome ----------

namespace {

constexpr std::uint32_t kCtrlWireMagic   = 0x4E43544CU; // "NCTL"
constexpr std::uint8_t kResetPenalties  = 1U;
constexpr std::uint8_t kHasPromptBitmap = 2U;

struct WireWriter {
    std::vector<std::byte> buf;

    void u8(std::uint8_t v) { buf.push_back(static_cast<std::byte>(v)); }
    void u16(std::uint16_t v) {
        u8(static_cast<std::uint8_t>(v));
        u8(static_cast<std::uint8_t>(v >> 8));
    }
    void count(std::size_t size) {
        if (size > UINT32_MAX) throw std::length_error("ControlBus EPLB vector too large");
        u32(static_cast<std::uint32_t>(size));
    }
    void u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
    }
    void i32(std::int32_t v) { u32(static_cast<std::uint32_t>(v)); }
    void u64(std::uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
    }
    void f32(float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(std::string_view s) {
        u32(static_cast<std::uint32_t>(s.size()));
        const auto* p = reinterpret_cast<const std::byte*>(s.data());
        buf.insert(buf.end(), p, p + s.size());
    }
};

struct WireReader {
    std::span<const std::byte> data;
    std::size_t off = 0;

    void require(std::size_t n) const {
        if (n > data.size() || off > data.size() - n) {
            throw std::runtime_error("ControlBus wire decode truncated");
        }
    }
    std::uint8_t u8() {
        require(1);
        return static_cast<std::uint8_t>(data[off++]);
    }
    bool flag() {
        const auto value = u8();
        if (value > 1) throw std::runtime_error("ControlBus invalid flag");
        return value != 0;
    }
    std::uint16_t u16() {
        const auto lo = u8();
        return lo | (u8() << 8);
    }
    std::size_t count(std::size_t min_bytes) {
        const auto size = u32();
        if (size > (data.size() - off) / min_bytes) {
            throw std::runtime_error("ControlBus truncated EPLB vector");
        }
        return size;
    }
    std::uint32_t u32() {
        require(4);
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(data[off++])) << (i * 8);
        }
        return v;
    }
    std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
    std::uint64_t u64() {
        require(8);
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(data[off++])) << (i * 8);
        }
        return v;
    }
    float f32() {
        const std::uint32_t bits = u32();
        float v                  = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    std::string str() {
        const std::uint32_t n = u32();
        require(n);
        std::string s(reinterpret_cast<const char*>(data.data() + off), n);
        off += n;
        return s;
    }
};

void write_plan(WireWriter& w, const eplb::EplbMigrationPlan& p) {
    w.u64(p.plan_id);
    w.u32(p.ep_group_id);
    w.u32(p.layer_id);
    w.u64(p.target_epoch);
    w.u32(p.transfer_slots);
    w.u64(std::bit_cast<std::uint64_t>(p.expected_gain_us));
    w.count(p.moves.size());
    for (const auto& m : p.moves) {
        w.u8(static_cast<std::uint8_t>(m.kind));
        w.u32(m.logical_expert_a);
        w.u16(m.rank_a);
        w.u32(m.slot_a);
        w.u32(m.logical_expert_b);
        w.u16(m.rank_b);
        w.u32(m.slot_b);
    }
    w.count(p.next_expert_owners.size());
    for (const auto& owners : p.next_expert_owners) {
        w.count(owners.size());
        for (auto rank : owners) w.u16(rank);
    }
    w.count(p.next_expert_t_wake.size());
    for (auto wake : p.next_expert_t_wake) w.u32(wake);
    w.count(p.next_rank_slot_to_expert.size());
    for (const auto& slots : p.next_rank_slot_to_expert) {
        w.count(slots.size());
        for (auto e : slots) w.u32(e);
    }
}

void read_plan(WireReader& r, eplb::EplbMigrationPlan& p) {
    p.plan_id = r.u64();
    p.ep_group_id = r.u32();
    p.layer_id = r.u32();
    p.target_epoch = r.u64();
    p.transfer_slots = r.u32();
    p.expected_gain_us = std::bit_cast<double>(r.u64());
    p.moves.resize(r.count(21));
    for (auto& m : p.moves) {
        m.kind = static_cast<eplb::EplbMoveKind>(r.u8());
        if (m.kind > eplb::EplbMoveKind::EvictReplica) {
            throw std::runtime_error("ControlBus invalid EPLB move");
        }
        m.logical_expert_a = r.u32();
        m.rank_a = r.u16();
        m.slot_a = r.u32();
        m.logical_expert_b = r.u32();
        m.rank_b = r.u16();
        m.slot_b = r.u32();
    }
    p.next_expert_owners.resize(r.count(4));
    for (auto& owners : p.next_expert_owners) {
        owners.resize(r.count(2));
        for (auto& rank : owners) rank = r.u16();
    }
    p.next_expert_t_wake.resize(r.count(4));
    for (auto& wake : p.next_expert_t_wake) wake = r.u32();
    p.next_rank_slot_to_expert.resize(r.count(4));
    for (auto& slots : p.next_rank_slot_to_expert) {
        slots.resize(r.count(4));
        for (auto& e : slots) e = r.u32();
    }
}

} // namespace

std::vector<std::byte> encode_collective_envelope(const model::CollectiveEnvelope& env) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(env.step_id);
    w.u32(env.flight_slot);
    w.u8(env.is_hybrid_step ? 1U : 0U);
    w.u32(env.global_active_tokens);
    w.count(env.eplb_directives.size());
    for (const auto& d : env.eplb_directives) {
        w.u32(d.ep_group_id);
        w.u64(d.launch_plan_id);
        w.u64(d.commit_plan_id);
        w.u64(d.abort_plan_id);
        w.u8(d.has_launch_plan);
        if (d.has_launch_plan) write_plan(w, d.launch_plan);
    }
    w.u32(static_cast<std::uint32_t>(env.replica_commands.size()));
    for (const auto& cmd : env.replica_commands) {
        w.u64(cmd.step_id);
        w.u32(cmd.flight_slot);
        w.u32(cmd.replica_id);
        w.u32(cmd.microbatch_id);
        w.u32(cmd.pp_stage);
        w.u8(static_cast<std::uint8_t>(cmd.mode));
        w.u8(cmd.is_decode_step ? 1U : 0U);
        w.u8(cmd.use_graph ? 1U : 0U);
        w.u32(cmd.graph_bucket_rows);
        w.u8(cmd.split_head_decision ? 1U : 0U);
        w.u32(cmd.verify_width);
        w.u32(cmd.collective.domain_max_tokens);
        w.u32(cmd.collective.encoder_domain_max_tokens);
        w.u32(cmd.collective.decoder_domain_max_tokens);
        w.u32(cmd.collective.verify_width);
        w.u32(cmd.collective.vocab_slot_cols);
        w.u8(static_cast<std::uint8_t>(cmd.collective.vocab_mode));
        w.u64(cmd.weight_epoch);
        w.u32(static_cast<std::uint32_t>(cmd.work.size()));
        for (const auto& sw : cmd.work) {
            w.u64(sw.request_id);
            w.u64(sw.seq_id);
            w.u8(static_cast<std::uint8_t>(sw.kind));
            w.u32(sw.token_offset);
            w.u32(sw.token_count);
            w.u32(sw.start_layer);
            w.u32(sw.decoder_start_pos);
            w.u32(sw.encoder_swa_valid_floor);
            w.u32(sw.decoder_swa_valid_floor);
            w.u32(sw.dspark_swa_valid_floor);
            w.u8(sw.require_exact_swa);
            w.u8(sw.is_kv_readonly_replay);
            for (auto bits : sw.tail_image_mask) w.u8(bits);
            w.u64(sw.bridge_arena_offset);
            w.u32(sw.draft_budget);
            w.u32(sw.table_row);
            w.u64(sw.src_state_offset);
            w.u64(sw.dst_state_offset);
            w.u8(sw.zero_init_state ? 1U : 0U);
            w.u8(sw.sample ? 1U : 0U);
            w.u8(sw.use_gpu_prev_token ? 1U : 0U);
            w.u8(sw.has_grammar_mask ? 1U : 0U);
            w.u8((sw.reset_penalties ? kResetPenalties : 0U) |
                 (sw.prompt_bitmap.empty() ? 0U : kHasPromptBitmap));
            w.u32(sw.min_tokens_remaining);
            w.f32(sw.sampling.temperature);
            w.i32(sw.sampling.top_k);
            w.f32(sw.sampling.top_p);
            w.f32(sw.sampling.min_p);
            w.f32(sw.sampling.presence_penalty);
            w.f32(sw.sampling.frequency_penalty);
            w.f32(sw.sampling.repetition_penalty);
            w.u64(sw.sampling.seed);
            w.u32(sw.sampling.sampling_position);
            w.u8(sw.sampling.ignore_eos ? 1U : 0U);
            w.u32(sw.sampling.min_tokens);
            w.u8(sw.sampling.return_logprobs ? 1U : 0U);
            w.u32(sw.sampling.top_logprobs);
            w.u64(sw.lora_id);
            w.u32(static_cast<std::uint32_t>(sw.input_tokens.size()));
            for (TokenId t : sw.input_tokens) w.i32(t);
            w.u32(static_cast<std::uint32_t>(sw.draft_tokens.size()));
            for (TokenId t : sw.draft_tokens) w.i32(t);
            w.u32(sw.grammar_mask_word_begin);
            w.u32(static_cast<std::uint32_t>(sw.grammar_mask.size()));
            for (std::uint32_t m : sw.grammar_mask) w.u32(m);
            if (!sw.prompt_bitmap.empty()) {
                w.u32(sw.prompt_bitmap_word_begin);
                w.count(sw.prompt_bitmap.size());
                for (std::uint32_t m : sw.prompt_bitmap) w.u32(m);
            }
            w.u32(static_cast<std::uint32_t>(sw.sampling.stop_token_ids.size()));
            for (TokenId st : sw.sampling.stop_token_ids) w.i32(st);
            w.u32(static_cast<std::uint32_t>(sw.multimodal_slices.size()));
            for (const auto& mm : sw.multimodal_slices) {
                w.u64(mm.media_handle);
                w.u64(mm.cache_key.lo);
                w.u64(mm.cache_key.hi);
                w.u32(mm.temporal_index);
                w.u32(mm.token_position);
                w.u32(mm.token_count);
                w.u32(mm.grid_t);
                w.u32(mm.grid_h);
                w.u32(mm.grid_w);
            }
            w.u8(sw.mrope.enabled ? 1U : 0U);
            w.i32(sw.mrope.t_delta);
            w.i32(sw.mrope.h_delta);
            w.i32(sw.mrope.w_delta);
            w.u64(sw.mrope.host_positions_handle);
            w.u32(static_cast<std::uint32_t>(sw.ngram_history_ids.size()));
            for (TokenId pt : sw.ngram_history_ids) w.i32(pt);
            w.u32(sw.ngram_lookahead.token_offset);
            w.u32(sw.ngram_lookahead.token_count);
            w.u32(static_cast<std::uint32_t>(sw.ngram_lookahead.token_ids.size()));
            for (TokenId pt : sw.ngram_lookahead.token_ids) w.i32(pt);
            w.u32(static_cast<std::uint32_t>(sw.generated_tokens.size()));
            for (TokenId t : sw.generated_tokens) w.i32(t);
        }
        const auto write_patch = [&](const context::ContextStepPatch& cp) {
            w.u32(static_cast<std::uint32_t>(cp.device_page_writes.size()));
            for (const auto& pw : cp.device_page_writes) {
                w.u32(pw.track_id);
                w.u32(pw.table_row);
                w.u32(pw.logical_page);
                w.u32(pw.offset.raw);
            }
            w.u32(static_cast<std::uint32_t>(cp.host_page_writes.size()));
            for (const auto& hw : cp.host_page_writes) {
                w.u32(hw.track_id);
                w.u32(hw.table_row);
                w.u32(hw.logical_page);
                w.u64(hw.host_byte_offset);
            }
            w.u32(static_cast<std::uint32_t>(cp.state_bindings.size()));
            for (const auto& sb : cp.state_bindings) {
                w.u64(sb.seq_id);
                w.u32(sb.table_row);
                w.u64(sb.src_byte_offset);
                w.u64(sb.dst_byte_offset);
                w.u8(sb.zero_init_src ? 1U : 0U);
            }
            w.u32(static_cast<std::uint32_t>(cp.record_ops.size()));
            for (const auto& op : cp.record_ops) {
                w.u8(static_cast<std::uint8_t>(op.kind));
                w.u8(static_cast<std::uint8_t>(op.src_tier));
                w.u8(static_cast<std::uint8_t>(op.dst_tier));
                w.u32(op.track_id);
                w.u64(op.src_byte_offset);
                w.u64(op.dst_byte_offset);
                w.u64(static_cast<std::uint64_t>(op.bytes));
            }
        };
        write_patch(cmd.context_patch);
        w.u32(static_cast<std::uint32_t>(cmd.spec_capture_targets.size()));
        for (const auto& sc : cmd.spec_capture_targets) {
            w.u32(sc.work_index);
            w.u32(sc.cap_cols);
            w.u64(sc.src_state_offset);
            w.u64(sc.live_state_offset);
            w.u64(sc.dst_state_offset);
            w.u32(sc.target_block_index);
            w.u8(static_cast<std::uint8_t>(sc.tier));
        }
        w.u32(static_cast<std::uint32_t>(cmd.cp_context_patches.size()));
        for (const auto& ccp : cmd.cp_context_patches) write_patch(ccp);
    }
    return std::move(w.buf);
}

model::CollectiveEnvelope decode_collective_envelope(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_collective_envelope invalid header");
    }
    model::CollectiveEnvelope env;
    env.step_id        = r.u64();
    env.flight_slot    = r.u32();
    env.is_hybrid_step = r.u8() != 0;
    env.global_active_tokens = r.u32();
    env.eplb_directives.resize(r.count(29));
    for (auto& d : env.eplb_directives) {
        d.ep_group_id = r.u32();
        d.launch_plan_id = r.u64();
        d.commit_plan_id = r.u64();
        d.abort_plan_id = r.u64();
        d.has_launch_plan = r.flag();
        if (d.has_launch_plan) read_plan(r, d.launch_plan);
    }
    const std::uint32_t n_cmds = r.u32();
    r.require(n_cmds); // Lower bound sanity before reserve
    env.replica_commands.reserve(n_cmds);
    for (std::uint32_t i = 0; i < n_cmds; ++i) {
        model::StepCommand cmd;
        cmd.step_id                      = r.u64();
        cmd.flight_slot                  = r.u32();
        cmd.replica_id                   = r.u32();
        cmd.microbatch_id                = r.u32();
        cmd.pp_stage                     = r.u32();
        cmd.mode                         = static_cast<model::StepMode>(r.u8());
        cmd.is_decode_step               = r.u8() != 0;
        cmd.use_graph                    = r.u8() != 0;
        cmd.graph_bucket_rows            = r.u32();
        cmd.split_head_decision          = r.u8() != 0;
        cmd.verify_width                 = r.u32();
        cmd.collective.domain_max_tokens = r.u32();
        cmd.collective.encoder_domain_max_tokens = r.u32();
        cmd.collective.decoder_domain_max_tokens = r.u32();
        cmd.collective.verify_width      = r.u32();
        cmd.collective.vocab_slot_cols   = r.u32();
        cmd.collective.vocab_mode        = static_cast<model::VocabMode>(r.u8());
        cmd.weight_epoch                 = r.u64();
        const std::uint32_t n_work       = r.u32();
        r.require(n_work);
        cmd.work.reserve(n_work);
        for (std::uint32_t wi = 0; wi < n_work; ++wi) {
            model::SequenceStepWork sw;
            sw.request_id                  = r.u64();
            sw.seq_id                      = r.u64();
            sw.kind                        = static_cast<model::SequenceWorkKind>(r.u8());
            sw.token_offset                = r.u32();
            sw.token_count                 = r.u32();
            sw.start_layer                 = r.u32();
            sw.decoder_start_pos           = r.u32();
            sw.encoder_swa_valid_floor     = r.u32();
            sw.decoder_swa_valid_floor     = r.u32();
            sw.dspark_swa_valid_floor      = r.u32();
            sw.require_exact_swa           = r.u8() != 0;
            sw.is_kv_readonly_replay       = r.u8() != 0;
            for (auto& bits : sw.tail_image_mask) bits = r.u8();
            sw.bridge_arena_offset         = r.u64();
            sw.draft_budget                = r.u32();
            sw.table_row                   = r.u32();
            sw.src_state_offset            = r.u64();
            sw.dst_state_offset            = r.u64();
            sw.zero_init_state             = r.u8() != 0;
            sw.sample                      = r.u8() != 0;
            sw.use_gpu_prev_token          = r.u8() != 0;
            sw.has_grammar_mask            = r.u8() != 0;
            const auto penalty_flags       = r.u8();
            sw.reset_penalties             = (penalty_flags & kResetPenalties) != 0;
            sw.min_tokens_remaining        = r.u32();
            sw.sampling.temperature        = r.f32();
            sw.sampling.top_k              = r.i32();
            sw.sampling.top_p              = r.f32();
            sw.sampling.min_p              = r.f32();
            sw.sampling.presence_penalty   = r.f32();
            sw.sampling.frequency_penalty  = r.f32();
            sw.sampling.repetition_penalty = r.f32();
            sw.sampling.seed               = r.u64();
            sw.sampling.sampling_position  = r.u32();
            sw.sampling.ignore_eos         = r.u8() != 0;
            sw.sampling.min_tokens         = r.u32();
            sw.sampling.return_logprobs    = r.u8() != 0;
            sw.sampling.top_logprobs       = r.u32();
            sw.lora_id                     = r.u64();
            const std::uint32_t nin        = r.u32();
            r.require(static_cast<std::size_t>(nin) * 4U);
            sw.input_tokens.resize(nin);
            for (std::uint32_t k = 0; k < nin; ++k) sw.input_tokens[k] = r.i32();
            const std::uint32_t ndraft = r.u32();
            r.require(static_cast<std::size_t>(ndraft) * 4U);
            sw.draft_tokens.resize(ndraft);
            for (std::uint32_t k = 0; k < ndraft; ++k) sw.draft_tokens[k] = r.i32();
            sw.grammar_mask_word_begin = r.u32();
            const std::uint32_t nmask  = r.u32();
            r.require(static_cast<std::size_t>(nmask) * 4U);
            sw.grammar_mask.resize(nmask);
            for (std::uint32_t k = 0; k < nmask; ++k) sw.grammar_mask[k] = r.u32();
            if (penalty_flags & kHasPromptBitmap) {
                sw.prompt_bitmap_word_begin = r.u32();
                const auto words = r.u32();
                r.require(static_cast<std::size_t>(words) * sizeof(std::uint32_t));
                sw.prompt_bitmap.resize(words);
                for (auto& word : sw.prompt_bitmap) word = r.u32();
            }
            const std::uint32_t nstop = r.u32();
            r.require(static_cast<std::size_t>(nstop) * 4U);
            sw.sampling.stop_token_ids.resize(nstop);
            for (std::uint32_t k = 0; k < nstop; ++k) sw.sampling.stop_token_ids[k] = r.i32();
            const std::uint32_t nmm = r.u32();
            r.require(static_cast<std::size_t>(nmm) * 48U);
            sw.multimodal_slices.resize(nmm);
            for (std::uint32_t k = 0; k < nmm; ++k) {
                auto& mm          = sw.multimodal_slices[k];
                mm.media_handle   = r.u64();
                mm.cache_key.lo   = r.u64();
                mm.cache_key.hi   = r.u64();
                mm.temporal_index = r.u32();
                mm.token_position = r.u32();
                mm.token_count    = r.u32();
                mm.grid_t         = r.u32();
                mm.grid_h         = r.u32();
                mm.grid_w         = r.u32();
            }
            sw.mrope.enabled               = r.u8() != 0;
            sw.mrope.t_delta               = r.i32();
            sw.mrope.h_delta               = r.i32();
            sw.mrope.w_delta               = r.i32();
            sw.mrope.host_positions_handle = r.u64();
            const std::uint32_t nhistory = r.u32();
            r.require(static_cast<std::size_t>(nhistory) * 4U);
            sw.ngram_history_ids.resize(nhistory);
            for (std::uint32_t k = 0; k < nhistory; ++k) sw.ngram_history_ids[k] = r.i32();
            sw.ngram_lookahead.token_offset = r.u32();
            sw.ngram_lookahead.token_count  = r.u32();
            const std::uint32_t nlook     = r.u32();
            r.require(static_cast<std::size_t>(nlook) * 4U);
            sw.ngram_lookahead.token_ids.resize(nlook);
            for (std::uint32_t k = 0; k < nlook; ++k) sw.ngram_lookahead.token_ids[k] = r.i32();
            if (const auto n = r.u32(); n != 0) {
                r.require(std::size_t{n} * sizeof(TokenId));
                std::vector<TokenId> history(n);
                for (auto& t : history) t = r.i32();
                sw.own_generated_tokens(std::move(history));
            }
            cmd.work.push_back(std::move(sw));
        }
        const auto read_patch = [&](context::ContextStepPatch& cp) {
            const std::uint32_t ndpw = r.u32();
            r.require(static_cast<std::size_t>(ndpw) * 16U);
            cp.device_page_writes.resize(ndpw);
            for (std::uint32_t k = 0; k < ndpw; ++k) {
                cp.device_page_writes[k].track_id     = r.u32();
                cp.device_page_writes[k].table_row    = r.u32();
                cp.device_page_writes[k].logical_page = r.u32();
                cp.device_page_writes[k].offset.raw   = r.u32();
            }
            const std::uint32_t nhpw = r.u32();
            r.require(static_cast<std::size_t>(nhpw) * 20U);
            cp.host_page_writes.resize(nhpw);
            for (std::uint32_t k = 0; k < nhpw; ++k) {
                cp.host_page_writes[k].track_id         = r.u32();
                cp.host_page_writes[k].table_row        = r.u32();
                cp.host_page_writes[k].logical_page     = r.u32();
                cp.host_page_writes[k].host_byte_offset = r.u64();
            }
            const std::uint32_t nsb = r.u32();
            r.require(static_cast<std::size_t>(nsb) * 29U);
            cp.state_bindings.resize(nsb);
            for (std::uint32_t k = 0; k < nsb; ++k) {
                cp.state_bindings[k].seq_id          = r.u64();
                cp.state_bindings[k].table_row       = r.u32();
                cp.state_bindings[k].src_byte_offset = r.u64();
                cp.state_bindings[k].dst_byte_offset = r.u64();
                cp.state_bindings[k].zero_init_src   = r.u8() != 0;
            }
            const std::uint32_t nop = r.u32();
            r.require(static_cast<std::size_t>(nop) * 31U);
            cp.record_ops.resize(nop);
            for (std::uint32_t k = 0; k < nop; ++k) {
                cp.record_ops[k].kind            = static_cast<context::RecordOp::Kind>(r.u8());
                cp.record_ops[k].src_tier        = static_cast<context::StorageTier>(r.u8());
                cp.record_ops[k].dst_tier        = static_cast<context::StorageTier>(r.u8());
                cp.record_ops[k].track_id        = r.u32();
                cp.record_ops[k].src_byte_offset = r.u64();
                cp.record_ops[k].dst_byte_offset = r.u64();
                cp.record_ops[k].bytes           = static_cast<std::size_t>(r.u64());
            }
        };
        read_patch(cmd.context_patch);
        const std::uint32_t n_sc = r.u32();
        constexpr std::size_t capture_bytes =
            3 * sizeof(std::uint32_t) + 3 * sizeof(std::uint64_t) + 1;
        if (n_sc > (r.data.size() - r.off) / capture_bytes) {
            throw std::runtime_error("ControlBus truncated spec capture targets");
        }
        cmd.spec_capture_targets.reserve(n_sc);
        for (std::uint32_t si = 0; si < n_sc; ++si) {
            model::SpecCaptureTarget sc;
            sc.work_index         = r.u32();
            sc.cap_cols           = r.u32();
            sc.src_state_offset   = r.u64();
            sc.live_state_offset  = r.u64();
            sc.dst_state_offset   = r.u64();
            sc.target_block_index = r.u32();
            sc.tier               = static_cast<context::CheckpointTier>(r.u8());
            cmd.spec_capture_targets.push_back(sc);
        }
        const std::uint32_t nccp = r.u32();
        r.require(static_cast<std::size_t>(nccp) * 16U);
        cmd.cp_context_patches.resize(nccp);
        for (std::uint32_t k = 0; k < nccp; ++k) read_patch(cmd.cp_context_patches[k]);
        env.replica_commands.push_back(std::move(cmd));
    }
    return env;
}

std::vector<std::byte> encode_step_outcome(const model::StepOutcome& outcome) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(outcome.step_id);
    w.u32(outcome.flight_slot);
    w.u32(outcome.replica_id);
    w.u64(outcome.completed_ns);
    w.u8(outcome.tokens_ready ? 1U : 0U);
    w.u8(outcome.device_retired ? 1U : 0U);
    w.u64(outcome.completed_epochs.compute_epoch);
    w.u64(outcome.completed_epochs.pipeline_epoch);
    w.u64(outcome.completed_epochs.transfer_epoch);
    w.str(outcome.error);
    w.u32(static_cast<std::uint32_t>(outcome.outputs.size()));
    for (const auto& so : outcome.outputs) {
        w.u64(so.request_id);
        w.u64(so.seq_id);
        w.u32(so.proposed_drafts);
        w.u32(so.accepted_drafts);
        w.u8(so.hit_eos ? 1U : 0U);
        w.u8(so.target_top1_prob.has_value() ? 1U : 0U);
        if (so.target_top1_prob) w.f32(*so.target_top1_prob);
        w.u32(static_cast<std::uint32_t>(so.generated_tokens.size()));
        for (TokenId t : so.generated_tokens) w.i32(t);
        w.u32(static_cast<std::uint32_t>(so.token_logprobs.size()));
        for (const auto& tl : so.token_logprobs) {
            w.i32(tl.token_id);
            w.f32(tl.logprob);
            w.u32(static_cast<std::uint32_t>(tl.top_logprobs.size()));
            for (const auto& [tid, lp] : tl.top_logprobs) {
                w.i32(tid);
                w.f32(lp);
            }
        }
    }
    w.u8(outcome.timing.present ? 1U : 0U);
    if (outcome.timing.present) {
        w.u64(outcome.timing.poll_commit_ns);
        w.u64(outcome.timing.schedule_prep_ns);
        w.u64(outcome.timing.control_wire_ns);
        w.u64(outcome.timing.stage_launch_ns);
        // This frame always represents one rank. The receiver reduces the extrema.
        w.u64(outcome.timing.gpu_active_ns);
    }
    const auto& ack = outcome.eplb_ack;
    w.u8(ack.active);
    if (ack.active) {
        w.u32(ack.ep_group_id);
        w.u64(ack.ready_plan_id);
        w.u64(ack.failed_plan_id);
        w.u8(ack.has_proposed_plan);
        if (ack.has_proposed_plan) write_plan(w, ack.proposed_plan);
    }
    return std::move(w.buf);
}

model::StepOutcome decode_step_outcome(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_step_outcome invalid header");
    }
    model::StepOutcome out;
    out.step_id                         = r.u64();
    out.flight_slot                     = r.u32();
    out.replica_id                      = r.u32();
    out.completed_ns                    = r.u64();
    out.tokens_ready                    = r.u8() != 0;
    out.device_retired                  = r.u8() != 0;
    out.completed_epochs.compute_epoch  = r.u64();
    out.completed_epochs.pipeline_epoch = r.u64();
    out.completed_epochs.transfer_epoch = r.u64();
    out.error                           = r.str();
    const std::uint32_t n_out           = r.u32();
    r.require(n_out);
    out.outputs.reserve(n_out);
    for (std::uint32_t i = 0; i < n_out; ++i) {
        model::SequenceStepOutput so;
        so.request_id      = r.u64();
        so.seq_id          = r.u64();
        so.proposed_drafts = r.u32();
        so.accepted_drafts = r.u32();
        so.hit_eos         = r.u8() != 0;
        if (r.u8() != 0) so.target_top1_prob = r.f32();
        const std::uint32_t ntok = r.u32();
        r.require(static_cast<std::size_t>(ntok) * 4U);
        so.generated_tokens.resize(ntok);
        for (std::uint32_t k = 0; k < ntok; ++k) so.generated_tokens[k] = r.i32();
        const std::uint32_t ntl = r.u32();
        r.require(static_cast<std::size_t>(ntl) * 12U);
        so.token_logprobs.resize(ntl);
        for (std::uint32_t j = 0; j < ntl; ++j) {
            auto& tl     = so.token_logprobs[j];
            tl.token_id  = r.i32();
            tl.logprob   = r.f32();
            const std::uint32_t ntop = r.u32();
            r.require(static_cast<std::size_t>(ntop) * 8U);
            tl.top_logprobs.resize(ntop);
            for (std::uint32_t k = 0; k < ntop; ++k) {
                const TokenId tid  = r.i32();
                const float lp     = r.f32();
                tl.top_logprobs[k] = {tid, lp};
            }
        }
        out.outputs.push_back(std::move(so));
    }
    if (r.flag()) {
        out.timing.present          = true;
        out.timing.poll_commit_ns   = r.u64();
        out.timing.schedule_prep_ns = r.u64();
        out.timing.control_wire_ns  = r.u64();
        out.timing.stage_launch_ns  = r.u64();
        out.timing.gpu_active_ns    = r.u64();
    }
    auto& ack = out.eplb_ack;
    ack.active = r.flag();
    if (ack.active) {
        ack.ep_group_id = r.u32();
        ack.ready_plan_id = r.u64();
        ack.failed_plan_id = r.u64();
        ack.has_proposed_plan = r.flag();
        if (ack.has_proposed_plan) read_plan(r, ack.proposed_plan);
    }
    return out;
}

std::vector<std::byte> encode_decision_needed(const model::DecisionNeeded& dn) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(dn.step_id);
    w.u32(dn.flight_slot);
    w.u32(dn.replica_id);
    w.u8(static_cast<std::uint8_t>(dn.stage));
    w.u32(static_cast<std::uint32_t>(dn.requests.size()));
    for (const auto& req : dn.requests) {
        w.u64(req.request_id);
        w.u64(req.seq_id);
        w.u32(static_cast<std::uint32_t>(req.proposed_drafts.size()));
        for (TokenId t : req.proposed_drafts) w.i32(t);
    }
    return std::move(w.buf);
}

model::DecisionNeeded decode_decision_needed(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_decision_needed invalid header");
    }
    model::DecisionNeeded dn{};
    dn.step_id     = r.u64();
    dn.flight_slot = r.u32();
    dn.replica_id  = r.u32();
    dn.stage       = static_cast<model::DecisionStage>(r.u8());
    const std::uint32_t n_req = r.u32();
    r.require(static_cast<std::size_t>(n_req) * 20U);
    dn.requests.reserve(n_req);
    for (std::uint32_t i = 0; i < n_req; ++i) {
        model::SequenceDecisionRequest req{};
        req.request_id = r.u64();
        req.seq_id     = r.u64();
        const std::uint32_t n_d = r.u32();
        r.require(static_cast<std::size_t>(n_d) * 4U);
        req.proposed_drafts.resize(n_d);
        for (std::uint32_t k = 0; k < n_d; ++k) req.proposed_drafts[k] = r.i32();
        dn.requests.push_back(std::move(req));
    }
    return dn;
}

std::vector<std::byte> encode_decision_batch(const model::DecisionBatch& batch) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(batch.step_id);
    w.u32(batch.flight_slot);
    w.u32(batch.replica_id);
    w.u8(static_cast<std::uint8_t>(batch.stage));
    w.u8(batch.abort_discard ? 1U : 0U);
    w.u32(static_cast<std::uint32_t>(batch.inputs.size()));
    for (const auto& inp : batch.inputs) {
        w.u64(inp.request_id);
        w.u64(inp.seq_id);
        w.u8(inp.mask_active ? 1U : 0U);
        w.u8(inp.dead_end ? 1U : 0U);
        w.u8(inp.grammar_rejected_proposal ? 1U : 0U);
        w.u32(static_cast<std::uint32_t>(inp.approved_drafts.size()));
        for (TokenId t : inp.approved_drafts) w.i32(t);
        w.u32(inp.grammar_mask_word_begin);
        w.u32(static_cast<std::uint32_t>(inp.grammar_mask.size()));
        for (std::uint32_t m : inp.grammar_mask) w.u32(m);
    }
    return std::move(w.buf);
}

model::DecisionBatch decode_decision_batch(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_decision_batch invalid header");
    }
    model::DecisionBatch batch{};
    batch.step_id     = r.u64();
    batch.flight_slot = r.u32();
    batch.replica_id  = r.u32();
    batch.stage         = static_cast<model::DecisionStage>(r.u8());
    batch.abort_discard = r.u8() != 0;
    const std::uint32_t n_inp = r.u32();
    r.require(static_cast<std::size_t>(n_inp) * 27U);
    batch.inputs.reserve(n_inp);
    for (std::uint32_t i = 0; i < n_inp; ++i) {
        model::SequenceDecisionInput inp{};
        inp.request_id                = r.u64();
        inp.seq_id                    = r.u64();
        inp.mask_active               = r.u8() != 0;
        inp.dead_end                  = r.u8() != 0;
        inp.grammar_rejected_proposal = r.u8() != 0;
        const std::uint32_t n_ad = r.u32();
        r.require(static_cast<std::size_t>(n_ad) * 4U);
        inp.approved_drafts.resize(n_ad);
        for (std::uint32_t k = 0; k < n_ad; ++k) inp.approved_drafts[k] = r.i32();
        inp.grammar_mask_word_begin = r.u32();
        const std::uint32_t n_gm    = r.u32();
        r.require(static_cast<std::size_t>(n_gm) * 4U);
        inp.grammar_mask.resize(n_gm);
        for (std::uint32_t k = 0; k < n_gm; ++k) inp.grammar_mask[k] = r.u32();
        batch.inputs.push_back(std::move(inp));
    }
    return batch;
}

} // namespace ninfer::engine
