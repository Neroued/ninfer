#include <doctest.h>

#include "ninfer/comm/transfer.h"
#include "ninfer/context/schema.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/engine/local_transfer_submitter.h"
#include "ninfer/engine/runtime.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/json/json.h"
#include "ninfer/protocol/codec.h"
#include "ninfer/serve/server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;

constexpr std::uint64_t kPageMagic   = 0x4e494e4645525047ULL;
constexpr std::uint64_t kStateMagic  = 0x4e494e4645525354ULL;
constexpr std::uint64_t kInitHash    = 0xcbf29ce484222325ULL;
constexpr std::uint32_t kBlockTokens = 16;
constexpr TokenId kEosToken          = 256;

__host__ __device__ inline std::uint64_t mix_token_state(std::uint64_t h, TokenId tok,
                                                         std::uint32_t pos) {
    h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok)) +
         (static_cast<std::uint64_t>(pos) << 32);
    h *= 0x100000001b3ULL;
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

__host__ __device__ inline TokenId sample_next_token(std::uint64_t rolling, std::uint32_t pos) {
    // Deterministic uppercase ASCII letter 'A'..'Z' derived strictly from rolling state.
    const std::uint32_t letter = static_cast<std::uint32_t>((rolling ^ (pos * 0x9e3779b9u)) % 26u);
    return static_cast<TokenId>('A' + letter);
}

// Pure-CPU reference oracle predicting the exact sequence of output tokens for any prompt.
std::string cpu_oracle_generate(std::span<const TokenId> prompt_tokens, std::uint32_t gen_tokens) {
    std::uint64_t h   = kInitHash;
    std::uint32_t pos = 0;
    for (TokenId t : prompt_tokens) {
        h = mix_token_state(h, t, pos);
        ++pos;
    }
    std::string out;
    out.reserve(gen_tokens);
    for (std::uint32_t g = 0; g < gen_tokens; ++g) {
        const TokenId tok = sample_next_token(h, pos);
        out.push_back(static_cast<char>(tok));
        h = mix_token_state(h, tok, pos);
        ++pos;
    }
    return out;
}

struct SyntheticKvPage {
    std::uint64_t magic;
    std::uint64_t slot_hashes[kBlockTokens];
};

struct SyntheticState {
    std::uint64_t magic;
    std::uint64_t rolling_hash;
    std::uint32_t token_pos;
    std::uint32_t integrity_errors;
};

struct SyntheticSeqDesc {
    std::uint32_t active;
    std::uint32_t table_row;
    std::uint32_t token_offset;
    std::uint32_t token_count;
    std::uint32_t input_begin;
    std::uint32_t zero_init_state;
    std::uint32_t use_gpu_prev_token;
    std::uint32_t sample;
    std::uint64_t src_state_offset;
    std::uint64_t dst_state_offset;
};

struct SyntheticSeqOut {
    TokenId sampled_token;
    std::uint32_t integrity_errors;
    std::uint32_t cow_performed;
    std::uint32_t used_gpu_prev;
};

__global__ void synthetic_kv_state_step_kernel(const SyntheticSeqDesc* seqs, std::uint32_t num_seqs,
                                               const TokenId* flat_tokens, std::byte* device_arena,
                                               const std::uint32_t* dev_page_table,
                                               std::uint32_t max_logical_pages,
                                               TokenId* last_sampled_by_row,
                                               SyntheticSeqOut* outputs) {
    const std::uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= num_seqs) { return; }

    const SyntheticSeqDesc d = seqs[s];
    if (!d.active) {
        outputs[s] = {0, 0u, 0u, 0u};
        return;
    }

    std::uint64_t rolling = kInitHash;
    std::uint32_t pos     = 0;
    std::uint32_t errors  = 0;
    std::uint32_t cow     = 0;

    if (!d.zero_init_state && d.token_offset > 0 &&
        d.src_state_offset != context::kInvalidByteOffset) {
        const auto* src_state =
            reinterpret_cast<const SyntheticState*>(device_arena + d.src_state_offset);
        if (src_state->magic != kStateMagic || src_state->token_pos != d.token_offset) {
            ++errors;
        }
        rolling = src_state->rolling_hash;
        pos     = src_state->token_pos;
        errors += src_state->integrity_errors;
        if (d.src_state_offset != d.dst_state_offset) { cow = 1u; }

        // Verify previous full KV block in Device Arena via DevicePageTable!
        const std::uint32_t prev_pos   = d.token_offset - 1;
        const std::uint32_t prev_block = prev_pos / kBlockTokens;
        const std::uint32_t raw_off =
            dev_page_table[d.table_row * max_logical_pages + prev_block];
        if (raw_off == context::PageOffset256::kInvalidRaw) {
            ++errors;
        } else {
            const std::uint64_t byte_off = static_cast<std::uint64_t>(raw_off) << 8;
            const auto* page = reinterpret_cast<const SyntheticKvPage*>(device_arena + byte_off);
            if (page->magic != kPageMagic ||
                page->slot_hashes[prev_pos % kBlockTokens] != rolling) {
                ++errors;
            }
        }
    }

    for (std::uint32_t j = 0; j < d.token_count; ++j) {
        const TokenId tok =
            d.use_gpu_prev_token ? last_sampled_by_row[d.table_row] : flat_tokens[d.input_begin + j];
        rolling = mix_token_state(rolling, tok, pos);

        const std::uint32_t blk     = pos / kBlockTokens;
        const std::uint32_t slot_in = pos % kBlockTokens;
        const std::uint32_t raw_off = dev_page_table[d.table_row * max_logical_pages + blk];
        if (raw_off == context::PageOffset256::kInvalidRaw) {
            ++errors;
        } else {
            const std::uint64_t byte_off = static_cast<std::uint64_t>(raw_off) << 8;
            auto* page = reinterpret_cast<SyntheticKvPage*>(device_arena + byte_off);
            page->magic               = kPageMagic;
            page->slot_hashes[slot_in] = rolling;
        }
        ++pos;
    }

    if (d.dst_state_offset != context::kInvalidByteOffset) {
        auto* dst_state             = reinterpret_cast<SyntheticState*>(device_arena + d.dst_state_offset);
        dst_state->magic            = kStateMagic;
        dst_state->rolling_hash     = rolling;
        dst_state->token_pos        = pos;
        dst_state->integrity_errors = errors;
    }

    TokenId sampled = 0;
    if (d.sample) {
        sampled                         = sample_next_token(rolling, pos);
        last_sampled_by_row[d.table_row] = sampled;
    }
    outputs[s] = {sampled, errors, cow, d.use_gpu_prev_token};
}

__global__ void graph_section_ping_kernel(std::uint32_t* counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) { atomicAdd(counter, 1u); }
}

// Test-only synthetic GPU Model driving real DevicePageTable, StateImage CoW, Overlap=1 GPU prev-token,
// and DecodeGraph capture + replay + DecodeGraphSection toggling.
class SyntheticGpuModel final : public GpuStepExecutor {
public:
    SyntheticGpuModel(const DeviceContext& ctx, std::uint32_t max_flight_slots,
                      std::uint32_t max_batch_rows, std::uint32_t max_tokens_per_step)
        : device_id_(ctx.device_id()),
          max_batch_rows_(max_batch_rows),
          max_tokens_per_step_(max_tokens_per_step),
          graph_ping_dev_(ctx.device_id(), sizeof(std::uint32_t)) {
        graph_ping_dev_.fill(0);
        slots_.reserve(max_flight_slots);
        for (std::uint32_t i = 0; i < max_flight_slots; ++i) {
            slots_.emplace_back(device_id_, max_batch_rows, max_tokens_per_step);
        }
    }

    StepSubmitStatus execute_step(const GpuStepContext& ctx) override {
        auto& slot             = slots_.at(ctx.flight_slot);
        const auto& cmd        = ctx.command;
        const std::uint32_t n  = static_cast<std::uint32_t>(cmd.work.size());
        const bool graph_mode  = cmd.use_graph && cmd.graph_bucket_rows > 0 &&
                                 cmd.mode == model::StepMode::Decode && n <= cmd.graph_bucket_rows;
        const std::uint32_t launch_rows = graph_mode ? cmd.graph_bucket_rows : n;
        if (launch_rows > max_batch_rows_) {
            throw std::runtime_error("SyntheticGpuModel batch exceeds max_batch_rows");
        }

        // Pack sequence descriptors and flat input tokens into per-flight pinned staging.
        auto* host_descs  = reinterpret_cast<SyntheticSeqDesc*>(slot.host_descs.data());
        auto* host_tokens = reinterpret_cast<TokenId*>(slot.host_tokens.data());
        std::uint32_t tok_cursor = 0;

        for (std::uint32_t i = 0; i < launch_rows; ++i) {
            if (i >= n) {
                host_descs[i] = {};
                continue;
            }
            const auto& w = cmd.work[i];
            if (tok_cursor + w.input_tokens.size() > max_tokens_per_step_) {
                throw std::runtime_error("SyntheticGpuModel token count exceeds staging");
            }
            const std::uint32_t begin = tok_cursor;
            for (TokenId t : w.input_tokens) { host_tokens[tok_cursor++] = t; }
            host_descs[i] = SyntheticSeqDesc{
                1u,
                w.table_row,
                w.token_offset,
                w.token_count,
                begin,
                w.zero_init_state ? 1u : 0u,
                w.use_gpu_prev_token ? 1u : 0u,
                w.sample ? 1u : 0u,
                w.src_state_offset,
                w.dst_state_offset,
            };
        }

        const std::size_t desc_bytes = launch_rows * sizeof(SyntheticSeqDesc);
        copy_bytes_async(slot.dev_descs.span().subspan(0, desc_bytes),
                         slot.host_descs.span().subspan(0, desc_bytes), ctx.compute_stream);
        if (tok_cursor > 0) {
            const std::size_t tok_bytes = tok_cursor * sizeof(TokenId);
            copy_bytes_async(slot.dev_tokens.span().subspan(0, tok_bytes),
                             slot.host_tokens.span().subspan(0, tok_bytes), ctx.compute_stream);
        }

        auto dev_pt     = ctx.aux_pool.device_page_table_span(0);
        auto last_tok   = ctx.aux_pool.row_aux_span("last_sampled_token");
        const auto out_bytes = launch_rows * sizeof(SyntheticSeqOut);

        if (graph_mode) {
            const std::uint64_t key =
                (static_cast<std::uint64_t>(ctx.flight_slot) << 32) | cmd.graph_bucket_rows;
            auto it = graphs_.find(key);
            if (it == graphs_.end()) {
                auto entry = std::make_unique<CapturedGraph>();
                const unsigned threads = 64;
                const unsigned blocks  = (launch_rows + threads - 1) / threads;
                entry->def.capture(cuda_stream_of(ctx.compute_stream), [&] {
                    synthetic_kv_state_step_kernel<<<blocks, threads, 0, cuda_stream_of(ctx.compute_stream)>>>(
                        reinterpret_cast<const SyntheticSeqDesc*>(slot.dev_descs.data()), launch_rows,
                        reinterpret_cast<const TokenId*>(slot.dev_tokens.data()),
                        const_cast<ArenaBacking&>(ctx.device_arena).data(),
                        reinterpret_cast<const std::uint32_t*>(dev_pt.data),
                        ctx.aux_pool.max_logical_pages(),
                        reinterpret_cast<TokenId*>(last_tok.data),
                        reinterpret_cast<SyntheticSeqOut*>(slot.dev_outputs.data()));
                    entry->toggle_section.capture(cuda_stream_of(ctx.compute_stream), [&] {
                        graph_section_ping_kernel<<<1, 1, 0, cuda_stream_of(ctx.compute_stream)>>>(
                            reinterpret_cast<std::uint32_t*>(graph_ping_dev_.data()));
                    });
                    copy_bytes_async(ctx.output_staging.subspan(0, out_bytes),
                                     slot.dev_outputs.span().subspan(0, out_bytes),
                                     ctx.compute_stream);
                });
                entry->exec.instantiate(entry->def);
                entry->exec.upload(cuda_stream_of(ctx.compute_stream));
                it = graphs_.emplace(key, std::move(entry)).first;
                ++graph_captures_;
            }
            const bool enable_ping = ((graph_replays_.load(std::memory_order_relaxed) % 2) == 0);
            it->second->toggle_section.set_enabled(it->second->exec, enable_ping);
            it->second->exec.launch(cuda_stream_of(ctx.compute_stream));
            ++graph_replays_;
        } else {
            const unsigned threads = 64;
            const unsigned blocks  = (launch_rows + threads - 1) / threads;
            synthetic_kv_state_step_kernel<<<blocks, threads, 0, cuda_stream_of(ctx.compute_stream)>>>(
                reinterpret_cast<const SyntheticSeqDesc*>(slot.dev_descs.data()), launch_rows,
                reinterpret_cast<const TokenId*>(slot.dev_tokens.data()),
                const_cast<ArenaBacking&>(ctx.device_arena).data(),
                reinterpret_cast<const std::uint32_t*>(dev_pt.data),
                ctx.aux_pool.max_logical_pages(), reinterpret_cast<TokenId*>(last_tok.data),
                reinterpret_cast<SyntheticSeqOut*>(slot.dev_outputs.data()));
            CUDA_CHECK(cudaGetLastError());
            copy_bytes_async(ctx.output_staging.subspan(0, out_bytes),
                             slot.dev_outputs.span().subspan(0, out_bytes), ctx.compute_stream);
            ++eager_steps_;
        }
        return StepSubmitStatus::Completed; // Let GpuExecutionBackend record tokens_event and retire_event.
    }

    std::vector<model::SequenceStepOutput> decode_outputs(const model::StepCommand& command,
                                                          ConstMemorySpan output_staging) override {
        const auto* outs = reinterpret_cast<const SyntheticSeqOut*>(output_staging.data);
        std::vector<model::SequenceStepOutput> res;
        res.reserve(command.work.size());
        for (std::size_t i = 0; i < command.work.size(); ++i) {
            const auto& w = command.work[i];
            if (outs[i].integrity_errors != 0) {
                integrity_errors_.fetch_add(outs[i].integrity_errors, std::memory_order_relaxed);
            }
            if (outs[i].cow_performed != 0) {
                state_cow_steps_.fetch_add(1, std::memory_order_relaxed);
            }
            if (outs[i].used_gpu_prev != 0) {
                overlap_gpu_prev_steps_.fetch_add(1, std::memory_order_relaxed);
            }
            if (!w.sample) { continue; }
            model::SequenceStepOutput so;
            so.request_id = w.request_id;
            so.seq_id     = w.seq_id;
            so.generated_tokens.push_back(outs[i].sampled_token);
            so.hit_eos = (outs[i].sampled_token == kEosToken);
            res.push_back(std::move(so));
        }
        return res;
    }

    std::uint64_t integrity_errors() const noexcept { return integrity_errors_.load(); }
    std::uint64_t graph_captures() const noexcept { return graph_captures_.load(); }
    std::uint64_t graph_replays() const noexcept { return graph_replays_.load(); }
    std::uint64_t eager_steps() const noexcept { return eager_steps_.load(); }
    std::uint64_t state_cow_steps() const noexcept { return state_cow_steps_.load(); }
    std::uint64_t overlap_gpu_prev_steps() const noexcept { return overlap_gpu_prev_steps_.load(); }

private:
    struct SlotBuffers {
        PinnedHostBuffer host_descs;
        PinnedHostBuffer host_tokens;
        DeviceBuffer dev_descs;
        DeviceBuffer dev_tokens;
        DeviceBuffer dev_outputs;

        SlotBuffers(std::int32_t dev_id, std::uint32_t max_rows, std::uint32_t max_toks)
            : host_descs(max_rows * sizeof(SyntheticSeqDesc)),
              host_tokens(max_toks * sizeof(TokenId)),
              dev_descs(dev_id, max_rows * sizeof(SyntheticSeqDesc)),
              dev_tokens(dev_id, max_toks * sizeof(TokenId)),
              dev_outputs(dev_id, max_rows * sizeof(SyntheticSeqOut)) {}
    };

    struct CapturedGraph {
        DecodeGraphDefinition def;
        DecodeGraphSection toggle_section;
        DecodeGraphExecutable exec;
    };

    std::int32_t device_id_ = 0;
    std::uint32_t max_batch_rows_ = 0;
    std::uint32_t max_tokens_per_step_ = 0;
    DeviceBuffer graph_ping_dev_;
    std::vector<SlotBuffers> slots_;
    std::map<std::uint64_t, std::unique_ptr<CapturedGraph>> graphs_;
    std::atomic<std::uint64_t> integrity_errors_{0};
    std::atomic<std::uint64_t> graph_captures_{0};
    std::atomic<std::uint64_t> graph_replays_{0};
    std::atomic<std::uint64_t> eager_steps_{0};
    std::atomic<std::uint64_t> state_cow_steps_{0};
    std::atomic<std::uint64_t> overlap_gpu_prev_steps_{0};
};

// Minimal HTTP/1.1 client helper for real socket SSE & cancel tests.
int connect_tcp(std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { return -1; }
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

bool send_all(int fd, std::string_view data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n <= 0) { return false; }
        off += static_cast<std::size_t>(n);
    }
    return true;
}

struct HttpResp {
    int status = 0;
    std::string headers;
    std::string body;
};

HttpResp http_post(std::uint16_t port, std::string_view path, std::string_view body,
                   bool slow_reader = false) {
    HttpResp out;
    const int fd = connect_tcp(port);
    if (fd < 0) { return out; }
    std::string req = "POST " + std::string(path) +
                      " HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Connection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + std::string(body);
    if (!send_all(fd, req)) {
        ::close(fd);
        return out;
    }
    std::string raw;
    char buf[4096];
    for (;;) {
        if (slow_reader) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        const ssize_t n = ::recv(fd, buf, slow_reader ? 64 : sizeof(buf), 0);
        if (n <= 0) { break; }
        raw.append(buf, static_cast<std::size_t>(n));
    }
    ::close(fd);
    const auto sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) { return out; }
    out.headers = raw.substr(0, sep);
    out.body    = raw.substr(sep + 4);
    const auto sp = out.headers.find(' ');
    if (sp != std::string::npos && sp + 4 <= out.headers.size()) {
        out.status = std::atoi(out.headers.c_str() + sp + 1);
    }
    // Decode chunked transfer encoding if present.
    if (out.headers.find("Transfer-Encoding: chunked") != std::string::npos ||
        out.headers.find("transfer-encoding: chunked") != std::string::npos) {
        std::string decoded;
        std::size_t pos = 0;
        while (pos < out.body.size()) {
            const auto crlf = out.body.find("\r\n", pos);
            if (crlf == std::string::npos) { break; }
            const std::size_t len = std::strtoull(out.body.substr(pos, crlf - pos).c_str(), nullptr, 16);
            pos = crlf + 2;
            if (len == 0) { break; }
            if (pos + len > out.body.size()) { break; }
            decoded.append(out.body, pos, len);
            pos += len + 2;
        }
        out.body = std::move(decoded);
    }
    return out;
}

std::string parse_sse_content(std::string_view sse, bool& saw_done) {
    saw_done = false;
    std::string out;
    std::size_t pos = 0;
    while (pos < sse.size()) {
        const auto nl    = sse.find('\n', pos);
        const auto line  = sse.substr(pos, nl == std::string_view::npos ? sse.size() - pos : nl - pos);
        pos              = (nl == std::string_view::npos) ? sse.size() : nl + 1;
        if (!line.starts_with("data: ")) { continue; }
        auto payload = line.substr(6);
        while (!payload.empty() && (payload.back() == '\r' || payload.back() == ' ')) {
            payload.remove_suffix(1);
        }
        if (payload == "[DONE]") {
            saw_done = true;
            continue;
        }
        const auto doc     = json::Doc::parse(payload);
        const auto choices = doc.root().find("choices");
        if (!choices.valid() || choices.size() == 0) { continue; }
        const auto delta = choices.at(0).find("delta");
        if (const auto cc = delta.find("content").try_string()) { out.append(*cc); }
    }
    return out;
}

struct GpuExecutionHarness {
    DeviceContext ctx;
    context::CompiledContextSchema schema;
    ArenaBacking device_arena;
    ArenaBacking host_arena;
    ArenaBacking aux_device_backing;
    HostBuffer aux_host_backing;
    ArenaBacking workspace_backing;
    FixedAuxPool aux_pool;
    WorkspaceArena workspace;
    comm::LocalDmaTransferEngine dma_engine;
    engine::LocalCopyTransferSubmitter transfer_submitter;
    SyntheticGpuModel model;
    GpuExecutionBackend backend;

    static context::CompiledContextSchema make_schema(std::size_t kv_page_bytes,
                                                      std::size_t state_bytes,
                                                      bool with_host_direct) {
        context::ContextSchema raw;
        raw.model_id = "synthetic_gpu_e2e";
        raw.paged_tracks.push_back(
            {"kv_dev", context::TrackResidency::DeviceResident, kBlockTokens, 0, 256, {},
             kv_page_bytes});
        if (with_host_direct) {
            raw.paged_tracks.push_back(
                {"kv_host", context::TrackResidency::HostDirect, kBlockTokens, 0, 256, {}, 4096});
        }
        context::StateImageSpec st;
        st.name                 = "rolling_state";
        st.persistence          = context::StatePersistence::Durable;
        st.alignment            = 256;
        st.explicit_image_bytes = state_bytes;
        raw.state_image         = st;
        return context::compile_schema(raw);
    }

    static FixedAuxPoolPlan make_aux_plan(const context::CompiledContextSchema& sc,
                                          std::uint32_t max_seqs, std::uint32_t max_pages) {
        FixedAuxPoolSpec spec;
        spec.schema            = sc;
        spec.max_active_seqs   = max_seqs;
        spec.max_logical_pages = max_pages;
        spec.row_slots.push_back({"last_sampled_token", sizeof(TokenId), 4, false});
        return plan_fixed_aux_pool(spec);
    }

    GpuExecutionHarness(std::size_t dev_arena_bytes, std::size_t host_arena_bytes,
                 std::size_t kv_page_bytes, std::size_t state_bytes, std::uint32_t max_seqs,
                 std::uint32_t max_pages, bool with_host_direct)
        : ctx(0),
          schema(make_schema(kv_page_bytes, state_bytes, with_host_direct)),
          device_arena(MemoryKind::Device, 0, dev_arena_bytes),
          host_arena(MemoryKind::HostPinned, -1, host_arena_bytes),
          aux_device_backing(MemoryKind::Device, 0,
                             std::max<std::size_t>(256, make_aux_plan(schema, max_seqs, max_pages).device_bytes)),
          aux_host_backing(make_aux_plan(schema, max_seqs, max_pages).host_bytes, 256),
          workspace_backing(MemoryKind::Device, 0, std::size_t{2} * 1024 * 1024),
          aux_pool(make_aux_plan(schema, max_seqs, max_pages),
                   aux_device_backing.span().subspan(
                       0, make_aux_plan(schema, max_seqs, max_pages).device_bytes),
                   aux_host_backing.span()),
          workspace(workspace_backing.span()),
          dma_engine(ctx, device_arena.span(), host_arena.span()),
          transfer_submitter(dma_engine),
          model(ctx, 4, max_seqs, 4096),
          backend(ctx, device_arena, &host_arena, aux_pool, workspace, model,
                  GpuExecutionBackendConfig{4, std::size_t{64} * 1024, 8192, state_bytes}) {
        device_arena.zero_fill();
        host_arena.zero_fill();
        aux_device_backing.zero_fill();
        initialize_fixed_aux_page_tables(aux_pool, ctx.compute_view());
        ctx.synchronize();
    }
};

} // namespace

TEST_CASE("GPU Execution E2E: 32 concurrent HTTP/1.1 SSE requests, Prefix Cache + CoW, Overlap=1, DecodeGraph, cancel & slow reader") {
    constexpr std::uint32_t kMaxSeqs  = 64;
    constexpr std::uint32_t kMaxPages = 64;
    GpuExecutionHarness h(std::size_t{64} * 1024 * 1024, std::size_t{16} * 1024 * 1024,
                   65536, 65536, kMaxSeqs, kMaxPages, true);

    serve::ServingConfig scfg;
    scfg.instance_id                           = "synth-gpu-0";
    scfg.numeric_instance_id                   = 1;
    scfg.incarnation_epoch                     = 1;
    scfg.model_id                              = "synth-gpu";
    scfg.frontend_threads                      = 4;
    scfg.http.bind_host                        = "127.0.0.1";
    scfg.http.port                             = 0;
    scfg.http.io_threads                       = 2;
    scfg.engine.initial_role                   = ServingRole::Unified;
    scfg.engine.topology                       = model::build_topology({});
    scfg.engine.enable_prefix_cache            = true;
    scfg.engine.checkpoint_interval_blocks     = 1;
    scfg.engine.model_spec.context_schema      = h.schema;
    scfg.engine.model_spec.vocab_size          = 257;
    scfg.engine.model_spec.eos_token_ids       = {kEosToken};
    scfg.engine.model_spec.max_context_tokens  = kMaxPages * kBlockTokens;
    scfg.engine.model_spec.max_batch_size      = kMaxSeqs;
    scfg.engine.enable_decode_overlap = true;
    scfg.engine.model_spec.graph_buckets       = {1, 2, 4, 8, 16, 32, 64};
    scfg.engine.context_config.device_arena_bytes = h.device_arena.size();
    scfg.engine.context_config.host_arena_bytes   = h.host_arena.size();
    scfg.engine.context_config.max_active_seqs    = kMaxSeqs;

    frontend::TextFrontendConfig fcfg;
    fcfg.model_id = "synth-gpu";
    fcfg.default_chat_template_kwargs_json = R"({"enable_thinking":false})";

    // Build an independent frontend instance for CPU oracle prompt tokenization.
    auto oracle_fe = frontend::FrontendRegistry::instance().get("qwen").create(fcfg);

    serve::ServingRuntime server(scfg, h.backend, frontend::FrontendRegistry::instance().get("qwen").create(fcfg), nullptr,
                                 &h.transfer_submitter);
    server.start();
    const std::uint16_t port = server.port();
    REQUIRE(port > 0);
    REQUIRE(server.ready());

    // Long shared system prompt (>= 64 bytes -> >= 4 full 16-token blocks for Prefix Cache + StateImage CoW!).
    const std::string shared_prefix =
        "You are a deterministic GPU verification oracle. "
        "Every single KV cache page and recurrent state checkpoint must match bit-for-bit across "
        "prefix sharing, copy-on-write, overlap decode, and CUDA Graph replay. ";

    // 1. Prime prefix cache with 1 warm request first (ending on block boundary when tokenized + decoded).
    auto make_chat_body = [&](const std::string& suffix, int max_tokens, bool stream) {
        return std::string(R"({"model":"synth-gpu","stream":)") + (stream ? "true" : "false") +
               R"(,"temperature":0,"presence_penalty":0,"max_tokens":)" +
               std::to_string(max_tokens) + R"(,"messages":[{"role":"user","content":")" +
               shared_prefix + suffix + R"("}]})";
    };

    auto oracle_for = [&](const std::string& suffix, int max_tokens) {
        const auto canonical = protocol::parse_openai_chat_request(make_chat_body(suffix, max_tokens, true));
        const auto prep      = oracle_fe->prepare_prompt(canonical);
        return cpu_oracle_generate(prep.token_ids, static_cast<std::uint32_t>(max_tokens));
    };

    // Warm prefix cache.
    {
        const auto r = http_post(port, "/v1/chat/completions", make_chat_body("warm-0", 24, true));
        REQUIRE(r.status == 200);
        bool done = false;
        const auto text = parse_sse_content(r.body, done);
        CHECK(done);
        CHECK(text == oracle_for("warm-0", 24));
    }

    // 2. Fire 32 concurrent HTTP/1.1 SSE clients (28 normal + 2 slow readers + 2 early cancels/SHUT_WR).
    constexpr int kClients = 32;
    std::vector<std::thread> threads;
    std::vector<std::uint8_t> ok(kClients, 0);
    std::vector<std::string> errors(kClients);

    for (int i = 0; i < kClients; ++i) {
        threads.emplace_back([&, i]() {
            if (i >= 30) {
                // Mid-stream cancel / SHUT_WR client: read first chunk then close socket abruptly!
                const int fd = connect_tcp(port);
                if (fd < 0) {
                    errors[i] = "connect failed";
                    return;
                }
                const auto body = make_chat_body("cancel-" + std::to_string(i), 64, true);
                const std::string req =
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    "Content-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
                (void)send_all(fd, req);
                char tmp[256];
                (void)::recv(fd, tmp, sizeof(tmp), 0);
                ::shutdown(fd, SHUT_WR);
                ::close(fd);
                ok[i] = 1;
                return;
            }
            const bool slow     = (i >= 28);
            const std::string s = "client-" + std::to_string(i) + "-seed-" + std::to_string(i * 7);
            const int max_tok   = slow ? 16 : 24;
            const auto r        = http_post(port, "/v1/chat/completions",
                                            make_chat_body(s, max_tok, true), slow);
            if (r.status != 200) {
                errors[i] = "HTTP status " + std::to_string(r.status);
                return;
            }
            bool done       = false;
            const auto got  = parse_sse_content(r.body, done);
            const auto want = oracle_for(s, max_tok);
            if (!done || got != want) {
                errors[i] = "mismatch done=" + std::to_string(done) + " got=" + got +
                            " want=" + want;
                return;
            }
            ok[i] = 1;
        });
    }
    for (auto& t : threads) { t.join(); }
    for (int i = 0; i < kClients; ++i) {
        INFO("client ", i, ": ", errors[i]);
        CHECK(ok[i] != 0);
    }

    // Verify real GPU invariants fired cleanly!
    CHECK(h.model.integrity_errors() == 0);
    CHECK(h.model.eager_steps() >= 1);
    CHECK(h.model.graph_captures() >= 1);
    CHECK(h.model.graph_replays() >= 10);
    CHECK(h.model.overlap_gpu_prev_steps() >= 1);
    CHECK(h.model.state_cow_steps() >= 1);
    CHECK(h.backend.patch_stats().device_page_writes > 0);
    CHECK(h.backend.patch_stats().host_page_writes > 0);
    CHECK(h.backend.stats().token_outcomes_sent == h.backend.stats().retire_outcomes_sent);

    server.begin_drain();
    CHECK(server.wait_drained(std::chrono::seconds(5)));
    server.stop();
}

TEST_CASE("GPU Execution Tight 32 MiB Arena: RelocatePage D2D, async DemoteD2H/PromoteH2D, and Recompute preemption") {
    // Deliberately tight 32 MiB Device Arena + 32 MiB Host Arena with 256 KiB KV pages and
    // one whole chunk per StateImage so concurrent long sequences force waterline pressure,
    // RelocatePage, async Host demotion/promotion, and Recompute preemption!
    constexpr std::uint32_t kMaxSeqs     = 32;
    constexpr std::uint32_t kMaxPages    = 48;
    constexpr std::size_t kDevArenaBytes = std::size_t{32} * 1024 * 1024;
    constexpr std::size_t kHostBytes     = std::size_t{32} * 1024 * 1024;
    constexpr std::size_t kKvPageBytes   = std::size_t{256} * 1024;
    constexpr std::size_t kStateBytes    = context::kChunkBytes;

    GpuExecutionHarness h(kDevArenaBytes, kHostBytes, kKvPageBytes, kStateBytes, kMaxSeqs, kMaxPages,
                   false);

    engine::EngineRuntimeConfig rcfg;
    rcfg.engine.topology                              = model::build_topology({});
    rcfg.engine.initial_role                          = ServingRole::Unified;
    rcfg.engine.enable_prefix_cache                   = true;
    rcfg.engine.checkpoint_interval_blocks            = 1;
    rcfg.engine.model_spec.context_schema             = h.schema;
    rcfg.engine.model_spec.vocab_size                 = 257;
    rcfg.engine.model_spec.eos_token_ids              = {kEosToken};
    rcfg.engine.model_spec.max_context_tokens         = kMaxPages * kBlockTokens;
    rcfg.engine.model_spec.max_batch_size             = kMaxSeqs;
    rcfg.engine.enable_decode_overlap   = true;
    rcfg.engine.model_spec.graph_buckets              = {1, 2, 4, 8, 16, 32};
    rcfg.engine.context_config.device_arena_bytes     = kDevArenaBytes;
    rcfg.engine.context_config.host_arena_bytes       = kHostBytes;
    rcfg.engine.context_config.max_active_seqs        = kMaxSeqs;
    rcfg.engine.scheduler.max_prefill_tokens_per_step = 256;
    rcfg.pacer.enabled                                = true;
    rcfg.pacer.max_bytes_per_tick                     = std::size_t{2} * 1024 * 1024;
    rcfg.pacer.max_in_flight_bytes                    = std::size_t{4} * 1024 * 1024;

    std::mutex ev_mu;
    std::map<model::RequestId, std::string> outputs;
    std::map<model::RequestId, engine::FinishReason> finished;
    std::vector<context::PrefixDelta> seen_deltas;

    engine::EngineRuntime rt(rcfg, h.backend, nullptr, &h.transfer_submitter);
    rt.set_event_callback([&](std::vector<engine::RequestDeltaEvent> evs) {
        std::lock_guard lk(ev_mu);
        for (const auto& ev : evs) {
            for (TokenId t : ev.new_tokens) {
                outputs[ev.request_id].push_back(static_cast<char>(t));
            }
            if (ev.finished) { finished[ev.request_id] = ev.finish_reason; }
        }
    });
    rt.set_prefix_delta_callback([&](std::vector<context::PrefixDelta> deltas, bool) {
        std::lock_guard lk(ev_mu);
        seen_deltas.insert(seen_deltas.end(), deltas.begin(), deltas.end());
    });

    auto wait_all = [&](const std::vector<model::RequestId>& ids, int timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            std::size_t done = 0;
            {
                std::lock_guard lk(ev_mu);
                for (auto id : ids) {
                    if (finished.contains(id)) { ++done; }
                }
            }
            if (done == ids.size()) { return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };

    // Sixteen 192-token prompts need 80 MiB in total (3 MiB of KV and 2 MiB of state
    // per sequence), forcing preemption and page relocation in the 32 MiB arena.
    constexpr std::uint32_t kGenLen = 20;
    std::vector<model::RequestId> batch_ids;
    std::map<model::RequestId, std::string> expected;
    for (int r = 0; r < 16; ++r) {
        engine::RequestSpec spec;
        spec.max_output_tokens = kGenLen;
        spec.prompt_tokens.resize(192);
        for (std::size_t j = 0; j < spec.prompt_tokens.size(); ++j) {
            // First 48 tokens shared across groups of 4, remainder unique.
            spec.prompt_tokens[j] =
                (j < 48) ? static_cast<TokenId>('a' + ((r / 4 + j) % 26))
                         : static_cast<TokenId>('A' + ((r * 13 + j * 5) % 26));
        }
        const auto exp = cpu_oracle_generate(spec.prompt_tokens, kGenLen);
        const auto id  = rt.submit(std::move(spec));
        batch_ids.push_back(id);
        expected[id] = exp;
    }

    // Admit the entire pressure burst together, independent of host scheduling.
    rt.start();
    REQUIRE(wait_all(batch_ids, 30000));
    {
        std::lock_guard lk(ev_mu);
        for (auto id : batch_ids) {
            CHECK(finished[id] == engine::FinishReason::Length);
            CHECK(outputs[id] == expected[id]);
        }
    }
    {
        // Confirm tight 32 MiB arena genuinely exercised Recompute preemption AND waterline RelocatePage D2D!
        const auto snap_a = rt.snapshot();
        CHECK(snap_a.engine_stats.preemptions >= 1);
        CHECK(h.backend.patch_stats().relocate_ops >= 1);
        CHECK(h.backend.stats().zero_source_steps >= 1);
    }

    // Verify zero GPU integrity errors, real GPU retirement, and real refit hook for Phase A.
    auto refit_fut = rt.request_refit(9);
    refit_fut.get();
    CHECK(h.backend.stats().refit_calls == 1);
    CHECK(h.model.integrity_errors() == 0);
    CHECK(h.backend.stats().token_outcomes_sent == h.backend.stats().retire_outcomes_sent);
    rt.stop();

    // Phase B: Dedicated clean Host DemoteD2H + PromoteH2D round-trip verifying exact async DMA
    // for all 4 KV blocks + the durable StateCheckpoint (drop_device=true -> Host-only -> PromoteH2D).
    GpuExecutionHarness hb(kDevArenaBytes, kHostBytes, kKvPageBytes, kStateBytes, 8, kMaxPages, false);
    std::mutex b_mu;
    std::map<model::RequestId, std::string> b_out;
    std::map<model::RequestId, engine::FinishReason> b_done;
    auto rcfg_b = rcfg;
    rcfg_b.engine.checkpoint_interval_blocks           = 4;  // Single durable checkpoint on leaf node 4
    rcfg_b.engine.cache_policy.min_host_promote_tokens = 16; // Exercise H2D promote on 64-tok synthetic prompt
    engine::EngineRuntime rtb(rcfg_b, hb.backend, nullptr, &hb.transfer_submitter);
    rtb.set_event_callback([&](std::vector<engine::RequestDeltaEvent> evs) {
        std::lock_guard lk(b_mu);
        for (const auto& ev : evs) {
            for (TokenId t : ev.new_tokens) b_out[ev.request_id].push_back(static_cast<char>(t));
            if (ev.finished) b_done[ev.request_id] = ev.finish_reason;
        }
    });
    rtb.start();

    auto wait_b = [&](model::RequestId id, int timeout_ms) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            {
                std::lock_guard lk(b_mu);
                if (b_done.contains(id)) return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return false;
    };

    std::vector<TokenId> demote_prompt(64);
    for (std::size_t j = 0; j < demote_prompt.size(); ++j) {
        demote_prompt[j] = static_cast<TokenId>('0' + (j % 10));
    }
    engine::RequestSpec s1;
    s1.prompt_tokens     = demote_prompt;
    s1.max_output_tokens = 4;
    const auto id1       = rtb.submit(std::move(s1));
    REQUIRE(wait_b(id1, 30000));

    // Nodes 1..4 are the 4 published prefix blocks (node 4 is the leaf with the durable checkpoint).
    // Demote StateCheckpoint on node 4, then demote PagedBlocks leaf-to-root (4 -> 3 -> 2 -> 1),
    // waiting for each leaf drop so parent tier_kv_children[0] drops to 0 before demoting parent!
    const auto wait_dev_live = [&](std::size_t max_live_bytes) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(15000);
        while (std::chrono::steady_clock::now() < deadline) {
            if (rtb.snapshot().kv_pressure.total_live_bytes <= max_live_bytes) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        return rtb.snapshot().kv_pressure.total_live_bytes <= max_live_bytes;
    };
    rtb.request_demote_to_host(0, 4, context::MigrationTarget::StateCheckpoint);
    REQUIRE(wait_dev_live(4 * kKvPageBytes));
    for (context::NodeId nid = 4; nid >= 1; --nid) {
        rtb.request_demote_to_host(0, nid, context::MigrationTarget::PagedBlock);
        REQUIRE(wait_dev_live(static_cast<std::size_t>(nid - 1) * kKvPageBytes));
    }
    CHECK(hb.dma_engine.completed_jobs() == 5);
    CHECK(hb.dma_engine.completed_bytes() == 4 * kKvPageBytes + kStateBytes);

    // Submit a continuation extending demote_prompt (now 100% Host-only -> triggers real PromoteH2D
    // H2D DMA for ALL 4 KV blocks + the durable StateCheckpoint!) and verify 0 GPU integrity errors!
    std::vector<TokenId> extended_prompt = demote_prompt;
    for (int j = 0; j < 16; ++j) {
        extended_prompt.push_back(static_cast<TokenId>('a' + j));
    }
    engine::RequestSpec s2;
    s2.prompt_tokens     = extended_prompt;
    s2.max_output_tokens = 12;
    const auto id2       = rtb.submit(std::move(s2));
    REQUIRE(wait_b(id2, 30000));
    // Stage 4 executes Host->Device promotions asynchronously on the background DMA engine
    // (zero synchronous PromoteH2D stalls on the compute stream!).
    CHECK(hb.dma_engine.completed_jobs() >= 6);
    CHECK(hb.dma_engine.completed_bytes() == 2 * (4 * kKvPageBytes + kStateBytes));
    const auto snap_b = rtb.snapshot();
    CHECK(snap_b.engine_stats.host_promotions_completed >= 1);
    CHECK(snap_b.engine_stats.reused_prompt_tokens >= 64);
    CHECK(hb.model.integrity_errors() == 0);
    {
        std::lock_guard lk(b_mu);
        CHECK(b_out[id1] == cpu_oracle_generate(demote_prompt, 4));
        CHECK(b_out[id2] == cpu_oracle_generate(extended_prompt, 12));
    }
    CHECK(hb.backend.stats().token_outcomes_sent == hb.backend.stats().retire_outcomes_sent);
    rtb.stop();
}

TEST_CASE("Page table scatter preserves last writes across full batches") {
    constexpr std::uint32_t rows = 8, pages = 16;
    GpuExecutionHarness h(4U << 20, 2U << 20, 4096, 4096, rows, pages, true);
    ContextPatchApplier applier(h.ctx, 1, 16);
    std::vector<ResolvedStateBinding> states;
    std::vector<std::uint32_t> expected(rows * pages, context::PageOffset256::kInvalidRaw);
    for (const auto distinct : {16U, 233U}) {
        CAPTURE(distinct);
        context::ContextStepPatch patch;
        for (std::uint32_t i = 0; i < distinct; ++i) {
            const auto index = (i * 17U) % (rows * pages);
            for (std::uint32_t j = 0; j < 2; ++j) {
                const auto offset = context::PageOffset256::from_bytes_checked((i * 2U + j) * 4096U);
                patch.device_page_writes.push_back({0, index / pages, index % pages, offset});
                expected[index] = offset.raw;
            }
        }
        applier.apply(patch, 0, h.ctx.compute_view(), h.device_arena, &h.host_arena, h.aux_pool,
                      4096, states);
        std::vector<std::uint32_t> actual(rows * pages);
        const auto bytes = actual.size() * sizeof(std::uint32_t);
        copy_bytes({reinterpret_cast<std::byte*>(actual.data()), bytes},
                   h.aux_pool.device_page_table_span(0).subspan(0, bytes), h.ctx.compute_view());
        CHECK(actual == expected);
        CHECK(applier.scatter_capacity() == 16);
    }
}

TEST_CASE("Host tier DMA accepts bursts beyond the event pool and retires in FIFO order") {
    GpuExecutionHarness h(4U << 20, 2U << 20, 4096, 4096, 8, 16, true);
    constexpr std::size_t jobs = 100, bytes = 4096;
    for (bool local : {false, true}) {
        CAPTURE(local);
        std::vector<std::uint64_t> expected;
        auto* host = h.host_arena.span().data;
        std::memset(host + jobs * bytes, 0, jobs * bytes);
        for (std::size_t i = 0; i < jobs; ++i) {
            std::memset(host + i * bytes, static_cast<int>(i + 1), bytes);
            const context::TransferCopy copies[] = {
                {context::StorageTier::Host, context::StorageTier::Device, 0, i * bytes, i * bytes, bytes},
                {context::StorageTier::Device, context::StorageTier::Host, 0, i * bytes,
                 (jobs + i) * bytes, bytes},
            };
            const auto id = 500U - i;
            const bool accepted = local ? h.dma_engine.submit_copies(id, copies)
                                        : h.backend.submit_arena_transfer(id, copies);
            REQUIRE(accepted);
            expected.push_back(id);
        }
        if (local) { CHECK(h.dma_engine.in_flight_count() <= 64); }
        h.ctx.synchronize(StreamDomain::Transfer);
        auto poll = [&] { return local ? h.dma_engine.poll_completed() : h.backend.poll_arena_transfers(); };
        CHECK(poll() == expected);
        CHECK(poll().empty());
        CHECK(std::memcmp(host, host + jobs * bytes, jobs * bytes) == 0);
        if (local) {
            CHECK(h.dma_engine.in_flight_count() == 0);
            CHECK(h.dma_engine.completed_jobs() == jobs);
            CHECK(h.dma_engine.completed_bytes() == 2 * jobs * bytes);
        }
    }
}

TEST_CASE("ContextPatchApplier executes RelocatePage D2D, ClearState zero kernel, CopyState, and ZeroSource") {
    constexpr std::uint32_t kMaxSeqs  = 8;
    constexpr std::uint32_t kMaxPages = 16;
    constexpr std::size_t kPageBytes  = 4096;
    constexpr std::size_t kStateBytes = 4096;
    GpuExecutionHarness h(std::size_t{4} * 1024 * 1024, std::size_t{2} * 1024 * 1024,
                   kPageBytes, kStateBytes, kMaxSeqs, kMaxPages, true);

    // Seed source KV page at offset 4096 and source state at offset 65536 with known bytes.
    std::vector<std::byte> src_kv(kPageBytes, std::byte{0x3c});
    std::vector<std::byte> src_st(kStateBytes, std::byte{0x7e});
    std::vector<std::byte> dirty_st(kStateBytes, std::byte{0xff});
    copy_bytes(h.device_arena.span().subspan(4096, kPageBytes),
               ConstMemorySpan{src_kv.data(), kPageBytes, MemoryKind::Cpu, -1},
               h.ctx.compute_view());
    copy_bytes(h.device_arena.span().subspan(65536, kStateBytes),
               ConstMemorySpan{src_st.data(), kStateBytes, MemoryKind::Cpu, -1},
               h.ctx.compute_view());
    copy_bytes(h.device_arena.span().subspan(131072, kStateBytes),
               ConstMemorySpan{dirty_st.data(), kStateBytes, MemoryKind::Cpu, -1},
               h.ctx.compute_view());

    // Build a ZeroSource envelope carrying RelocatePage + PageTableWrite + HostPageTableWrite + ClearState + CopyState.
    model::CollectiveEnvelope env;
    env.step_id     = 1;
    env.flight_slot = 0;
    model::StepCommand cmd;
    cmd.step_id     = 1;
    cmd.flight_slot = 0;
    cmd.replica_id  = 0;
    cmd.mode        = model::StepMode::ZeroSource;

    context::RecordOp reloc;
    reloc.kind            = context::RecordOp::Kind::RelocatePage;
    reloc.src_tier        = context::StorageTier::Device;
    reloc.dst_tier        = context::StorageTier::Device;
    reloc.track_id        = 0;
    reloc.src_byte_offset = 4096;
    reloc.dst_byte_offset = 16384;
    reloc.bytes           = kPageBytes;
    cmd.context_patch.record_ops.push_back(reloc);

    context::RecordOp clr;
    clr.kind            = context::RecordOp::Kind::ClearState;
    clr.dst_tier        = context::StorageTier::Device;
    clr.dst_byte_offset = 131072;
    clr.bytes           = kStateBytes;
    cmd.context_patch.record_ops.push_back(clr);

    context::RecordOp cpy;
    cpy.kind            = context::RecordOp::Kind::CopyState;
    cpy.src_tier        = context::StorageTier::Device;
    cpy.dst_tier        = context::StorageTier::Device;
    cpy.src_byte_offset = 65536;
    cpy.dst_byte_offset = 196608;
    cpy.bytes           = kStateBytes;
    cmd.context_patch.record_ops.push_back(cpy);

    // Push a stale write followed by the authoritative write to the exact same slot (last-write-wins!).
    cmd.context_patch.device_page_writes.push_back(
        {0, 2, 5, context::PageOffset256::from_bytes_checked(4096)});
    cmd.context_patch.device_page_writes.push_back(
        {0, 2, 5, context::PageOffset256::from_bytes_checked(16384)});
    cmd.context_patch.host_page_writes.push_back({1, 2, 5, 8192});

    env.replica_commands.push_back(std::move(cmd));
    h.backend.submit_envelope(env);

    // Poll until both tokens_ready and device_retired arrive.
    bool saw_tokens  = false;
    bool saw_retired = false;
    for (int i = 0; i < 500 && !(saw_tokens && saw_retired); ++i) {
        for (const auto& o : h.backend.poll_outcomes(static_cast<std::uint64_t>(i + 1))) {
            if (o.tokens_ready) { saw_tokens = true; }
            if (o.device_retired) {
                saw_retired = true;
                CHECK(o.completed_epochs.compute_epoch == 1);
            }
        }
        if (!(saw_tokens && saw_retired)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    CHECK(saw_tokens);
    CHECK(saw_retired);
    CHECK(h.backend.stats().zero_source_steps == 1);
    CHECK(h.backend.patch_stats().relocate_ops == 1);
    CHECK(h.backend.patch_stats().clear_state_ops == 1);
    CHECK(h.backend.patch_stats().copy_state_ops == 1);
    CHECK(h.backend.patch_stats().device_page_writes == 2);
    CHECK(h.backend.patch_stats().host_page_writes == 1);

    // Verify RelocatePage copied bytes, ClearState zeroed bytes, CopyState copied bytes,
    // DevicePageTable updated, and HostPageTable updated!
    std::vector<std::byte> rb(kPageBytes);
    copy_bytes(MemorySpan{rb.data(), kPageBytes, MemoryKind::Cpu, -1},
               h.device_arena.span().subspan(16384, kPageBytes), h.ctx.compute_view());
    CHECK(rb == src_kv);

    copy_bytes(MemorySpan{rb.data(), kStateBytes, MemoryKind::Cpu, -1},
               h.device_arena.span().subspan(131072, kStateBytes), h.ctx.compute_view());
    CHECK(std::all_of(rb.begin(), rb.end(), [](std::byte b) { return b == std::byte{0}; }));

    copy_bytes(MemorySpan{rb.data(), kStateBytes, MemoryKind::Cpu, -1},
               h.device_arena.span().subspan(196608, kStateBytes), h.ctx.compute_view());
    CHECK(rb == src_st);

    std::uint32_t raw_pt = 0;
    auto pt_row          = h.aux_pool.device_page_table_row(0, 2);
    copy_bytes(MemorySpan{reinterpret_cast<std::byte*>(&raw_pt), sizeof(raw_pt), MemoryKind::Cpu, -1},
               pt_row.subspan(5 * sizeof(std::uint32_t), sizeof(std::uint32_t)),
               h.ctx.compute_view());
    CHECK(raw_pt == context::PageOffset256::from_bytes_checked(16384).raw);
    CHECK(h.aux_pool.host_page_table_row(1, 2)[5] == 8192);
}

namespace {

model::CollectiveEnvelope decode_envelope(model::StepId id, std::uint32_t slot) {
    model::CollectiveEnvelope env;
    env.step_id     = id;
    env.flight_slot = slot;
    auto& cmd       = env.replica_commands.emplace_back();
    cmd.step_id     = id;
    cmd.flight_slot = slot;
    cmd.mode        = model::StepMode::Decode;
    auto& w         = cmd.work.emplace_back();
    w.kind          = model::SequenceWorkKind::Decode;
    w.token_count   = 1;
    return env;
}

// The first flight pauses before copying one token from the arena. Followers read the
// same location after their patches, so the returned values expose stream ordering.
struct AsyncStepExecutor final : GpuStepExecutor {
    StepSubmitStatus progress = StepSubmitStatus::InProgress;
    StepSubmitStatus decision = StepSubmitStatus::InProgress;
    const model::CollectiveEnvelope* first_envelope = nullptr;
    std::vector<model::StepId> dispatched;
    std::vector<std::uint32_t> cancelled;
    unsigned decision_polls       = 0;
    std::vector<std::uint32_t> replies;
    bool hold_first_reader        = false;
    bool throw_on_progress        = false;
    mutable std::atomic<bool> hold_cancel_reader{false};
    mutable std::atomic<unsigned> cancel_polls{0};
    mutable std::atomic<bool> saw_cancel{false};

    static void copy_token(const GpuStepContext& ctx) {
        copy_bytes_async(ctx.output_staging.subspan(0, sizeof(TokenId)),
                         ctx.device_arena.span().subspan(0, sizeof(TokenId)), ctx.compute_stream);
    }

    StepSubmitStatus execute_step(const GpuStepContext& ctx) override {
        REQUIRE(ctx.envelope != nullptr);
        CHECK(ctx.envelope->step_id == ctx.command.step_id);
        dispatched.push_back(ctx.command.step_id);
        if (dispatched.size() == 1) {
            first_envelope = ctx.envelope;
            (void)ctx.workspace.alloc_bytes(256);
            return StepSubmitStatus::InProgress;
        }
        copy_token(ctx);
        return StepSubmitStatus::Completed;
    }

    StepSubmitStatus poll_step_progress(const GpuStepContext& ctx) override {
        REQUIRE(ctx.envelope == first_envelope);
        CHECK(ctx.envelope->step_id == ctx.command.step_id);
        CHECK(ctx.workspace.used_bytes() == 0);
        (void)ctx.workspace.alloc_bytes(256);
        if (throw_on_progress) { throw std::runtime_error("simulated async PLE IO error"); }
        if (progress == StepSubmitStatus::Completed ||
            progress == StepSubmitStatus::TokensRecordedEarly) {
            copy_token(ctx);
            if (progress == StepSubmitStatus::TokensRecordedEarly) {
                ctx.tokens_event->record(ctx.compute_stream);
            }
        }
        return progress;
    }

    std::optional<model::DecisionNeeded> poll_decision(const model::StepCommand& command,
                                                        std::uint64_t) override {
        ++decision_polls;
        model::DecisionNeeded needed;
        needed.step_id     = command.step_id;
        needed.flight_slot = command.flight_slot;
        return needed;
    }

    StepSubmitStatus on_decision_batch(const GpuDecisionContext& ctx) override {
        replies.push_back(ctx.batch.replica_id);
        CHECK(ctx.envelope == first_envelope);
        CHECK(ctx.workspace.used_bytes() == 0);
        (void)ctx.workspace.alloc_bytes(256);
        return decision;
    }

    void on_cancel_step(std::uint32_t slot) noexcept override {
        cancelled.push_back(slot);
        saw_cancel.store(true, std::memory_order_release);
    }

    bool is_step_retired(std::uint32_t slot) const noexcept override {
        if (saw_cancel.load(std::memory_order_acquire)) {
            const auto polls = cancel_polls.fetch_add(1, std::memory_order_acq_rel) + 1;
            return !hold_cancel_reader.load(std::memory_order_acquire) && polls >= 3;
        }
        return !hold_first_reader || slot != first_envelope->flight_slot;
    }

    std::vector<model::SequenceStepOutput> decode_outputs(const model::StepCommand&,
                                                          ConstMemorySpan staging) override {
        TokenId token;
        std::memcpy(&token, staging.data, sizeof(token));
        model::SequenceStepOutput out;
        out.generated_tokens.push_back(token);
        return {out};
    }
};

} // namespace

TEST_CASE("GpuExecutionBackend orders continuations, decisions, patches and reader retirement") {
    GpuExecutionHarness h(1U << 20, 1U << 20, 4096, 4096, 4, 8, false);
    const TokenId initial = 73;
    copy_bytes(h.device_arena.span().subspan(0, sizeof(initial)),
               ConstMemorySpan{reinterpret_cast<const std::byte*>(&initial), sizeof(initial),
                               MemoryKind::Cpu, -1},
               h.ctx.compute_view());

    AsyncStepExecutor executor;
    GpuExecutionBackendConfig config;
    config.vtp_served_replicas = {0, 1};
    GpuExecutionBackend backend(h.ctx, h.device_arena, &h.host_arena, h.aux_pool, h.workspace,
                                executor, config);
    auto first = decode_envelope(10, 2);
    first.replica_commands.front().split_head_decision = true;
    backend.submit_envelope(first);
    CHECK(executor.first_envelope != &first);
    first.step_id = 99;
    CHECK(backend.poll_outcomes(1).empty());
    CHECK(backend.poll_decisions(1).empty());
    CHECK(executor.decision_polls == 0);

    auto second = decode_envelope(11, 0);
    auto& cmd   = second.replica_commands.front();
    auto& clear           = cmd.context_patch.record_ops.emplace_back();
    clear.kind            = context::RecordOp::Kind::ClearState;
    clear.dst_tier        = context::StorageTier::Device;
    clear.dst_byte_offset = 0;
    clear.bytes           = sizeof(TokenId);

    StepSubmitStatus terminal = StepSubmitStatus::Completed;
    SUBCASE("InProgress holds the next flight until its suffix is submitted") {
        backend.submit_envelope(second);
    }
    SUBCASE("Executor records the token event before handing back retirement") {
        backend.submit_envelope(second);
        terminal = StepSubmitStatus::TokensRecordedEarly;
    }
    SUBCASE("A partial reply keeps the local decision closed while awaiting a peer") {
        executor.progress = StepSubmitStatus::AwaitingDecision;
        CHECK(backend.poll_outcomes(2).empty());
        backend.submit_envelope(second);
        CHECK(backend.poll_outcomes(3).empty());
        const auto needed = backend.poll_decisions(4);
        REQUIRE(needed.size() == 1);
        CHECK(needed.front().step_id == 10);
        model::DecisionBatch batch;
        batch.step_id     = needed.front().step_id;
        batch.flight_slot = needed.front().flight_slot;
        executor.decision = StepSubmitStatus::AwaitingDecision;
        backend.submit_decisions(batch);
        CHECK(backend.poll_decisions(4).empty());
        CHECK(executor.decision_polls == 1);
        executor.decision = StepSubmitStatus::InProgress;
        batch.replica_id  = 2;
        backend.submit_decisions(batch);
        batch.replica_id = 1;
        backend.submit_decisions(batch);
        CHECK(executor.replies == std::vector<std::uint32_t>{0, 1});
        executor.progress = StepSubmitStatus::InProgress;
    }

    const auto polls = executor.decision_polls;
    CHECK(backend.poll_decisions(5).empty());
    CHECK(executor.decision_polls == polls);
    CHECK(backend.poll_outcomes(5).empty());
    CHECK(executor.dispatched == std::vector<model::StepId>{10});
    CHECK(backend.patch_stats().clear_state_ops == 0);

    executor.hold_first_reader = true;
    executor.progress          = terminal;
    auto tokens                = backend.poll_outcomes(6);
    CHECK(executor.dispatched == std::vector<model::StepId>{10, 11});
    CHECK(backend.patch_stats().clear_state_ops == 1);
    h.ctx.synchronize();
    for (auto& out : backend.poll_outcomes(7)) { tokens.push_back(std::move(out)); }
    REQUIRE(tokens.size() == 2);
    for (const auto& out : tokens) {
        CHECK((out.step_id == 10 || out.step_id == 11));
        CHECK(out.tokens_ready);
        CHECK_FALSE(out.device_retired);
        REQUIRE(out.outputs.size() == 1);
        REQUIRE(out.outputs.front().generated_tokens.size() == 1);
        CHECK(out.outputs.front().generated_tokens.front() == (out.step_id == 10 ? initial : 0));
    }
    CHECK(tokens[0].step_id != tokens[1].step_id);
    // Completed flights awaiting reader retirement must never be polled for decisions.
    const auto polls_after_complete = executor.decision_polls;
    CHECK(backend.poll_decisions(8).empty());
    CHECK(executor.decision_polls == polls_after_complete);
    CHECK(backend.poll_outcomes(8).empty());
    CHECK_THROWS_AS(backend.submit_envelope(second), std::logic_error);

    executor.hold_first_reader = false;
    const auto retired = backend.poll_outcomes(9);
    REQUIRE(retired.size() == 2);
    CHECK(retired[0].step_id == 10);
    CHECK(retired[1].step_id == 11);
    for (const auto& out : retired) {
        CHECK_FALSE(out.tokens_ready);
        CHECK(out.device_retired);
        CHECK(out.completed_epochs.compute_epoch == out.step_id);
    }
    CHECK(backend.poll_outcomes(10).empty());
}

TEST_CASE("GpuExecutionBackend cancels only dispatched steps and drains their readers") {
    GpuExecutionHarness h(1U << 20, 1U << 20, 4096, 4096, 4, 8, false);
    AsyncStepExecutor executor;
    executor.hold_cancel_reader.store(true, std::memory_order_release);
    std::atomic<model::StepId> observed_step{0};
    std::thread reader_thread;
    {
        GpuExecutionBackend backend(h.ctx, h.device_arena, &h.host_arena, h.aux_pool, h.workspace,
                                    executor);
        backend.submit_envelope(decode_envelope(10, 2));
        backend.submit_envelope(decode_envelope(11, 0));
        // Background reader keeps dereferencing flight-owned envelope until after cancel fires.
        reader_thread = std::thread([&]() {
            while (!executor.saw_cancel.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            observed_step.store(executor.first_envelope->step_id, std::memory_order_release);
            executor.hold_cancel_reader.store(false, std::memory_order_release);
        });
    }
    reader_thread.join();
    CHECK(observed_step.load(std::memory_order_acquire) == 10);
    CHECK(executor.dispatched == std::vector<model::StepId>{10});
    CHECK(executor.cancelled == std::vector<std::uint32_t>{2});
    CHECK(executor.cancel_polls.load(std::memory_order_acquire) >= 3);
}

TEST_CASE("GpuExecutionBackend queues early distributed decisions and reports continuation errors") {
    GpuExecutionHarness h(1U << 20, 1U << 20, 4096, 4096, 4, 8, false);
    const TokenId initial = 55;
    copy_bytes(h.device_arena.span().subspan(0, sizeof(initial)),
               ConstMemorySpan{reinterpret_cast<const std::byte*>(&initial), sizeof(initial),
                               MemoryKind::Cpu, -1},
               h.ctx.compute_view());

    SUBCASE("Early decision arriving while InProgress is queued and applied upon AwaitingDecision") {
        AsyncStepExecutor executor;
        GpuExecutionBackendConfig config;
        config.vtp_served_replicas = {0, 1, 2};
        GpuExecutionBackend backend(h.ctx, h.device_arena, &h.host_arena, h.aux_pool, h.workspace,
                                    executor, config);
        auto env = decode_envelope(20, 1);
        auto& cmd = env.replica_commands.front();
        cmd.mode = model::StepMode::SpeculativeVerify;
        cmd.work.front().kind = model::SequenceWorkKind::SpecVerify;
        unsigned first_reply = 0;
        SUBCASE("Only peer replicas require grammar decisions") { first_reply = 2; }
        SUBCASE("The token authority supplied our local decision before polling") {
            cmd.work.front().has_grammar_mask = true;
        }
        for (unsigned i : {1U, 2U}) {
            auto peer = env.replica_commands.front();
            peer.replica_id = i;
            peer.work.front().has_grammar_mask = i == 1 || i == first_reply;
            env.replica_commands.push_back(std::move(peer));
        }
        backend.submit_envelope(env);
        model::DecisionBatch early;
        early.step_id     = 20;
        early.flight_slot = 1;
        early.replica_id  = first_reply;
        early.stage       = model::DecisionStage::DraftProposal;
        // Arrives from authority rank BEFORE this rank transitions to AwaitingDecision.
        executor.decision = StepSubmitStatus::AwaitingDecision;
        backend.submit_decisions(early);

        // Consume the early reply, then wait without requesting local grammar work.
        executor.progress = StepSubmitStatus::AwaitingDecision;
        CHECK(backend.poll_outcomes(1).empty());
        CHECK(executor.replies == std::vector<std::uint32_t>{first_reply});
        CHECK(backend.poll_decisions(1).empty());
        CHECK(executor.decision_polls == 0);
        executor.decision = StepSubmitStatus::InProgress;
        early.replica_id  = 1;
        backend.submit_decisions(early);
        CHECK(executor.replies == std::vector<std::uint32_t>{first_reply, 1});

        // Final progress completes and emits the token.
        executor.progress = StepSubmitStatus::Completed;
        (void)backend.poll_outcomes(2);
        h.ctx.synchronize();
        const auto done = backend.poll_outcomes(3);
        REQUIRE_FALSE(done.empty());
        CHECK(done.front().tokens_ready);
        CHECK(done.front().outputs.front().generated_tokens.front() == initial);
    }

    SUBCASE("Throwing continuation cancels dispatched flights and reports fatal StepOutcome") {
        AsyncStepExecutor executor;
        executor.throw_on_progress = true;
        GpuExecutionBackend backend(h.ctx, h.device_arena, &h.host_arena, h.aux_pool, h.workspace,
                                    executor);
        backend.submit_envelope(decode_envelope(30, 0));
        backend.submit_envelope(decode_envelope(31, 1));
        const auto errs = backend.poll_outcomes(1);
        REQUIRE(errs.size() == 1);
        CHECK_FALSE(errs.front().ok());
        CHECK(errs.front().error.find("simulated async PLE IO error") != std::string::npos);
        CHECK(executor.cancelled == std::vector<std::uint32_t>{0});
        // Subsequent poll is quiescent; submit rejects new envelopes once fatal.
        CHECK(backend.poll_outcomes(2).empty());
        CHECK_THROWS_AS(backend.submit_envelope(decode_envelope(32, 2)), std::runtime_error);
    }
}
