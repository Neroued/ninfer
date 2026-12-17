// One warp per query. Each 32- or 64-key stage is read once by the CTA. The two
// buffers overlap the next page fetch with MMA and selection on this stage.
template <int Width, bool Fp8>
struct WeightedStorage {
    static constexpr int stride = Fp8 ? 128 : 256;
    static constexpr int cols   = Fp8 && Width >= 4 ? 64 : 32;
    alignas(16) unsigned char keys[2][cols][stride];
    alignas(16) unsigned char scale[2][cols];
    Key candidates[Width][pitch_qsa];
    int hist[Width][128];
};

template <int Width, bool Fp8>
__global__ __launch_bounds__(Width * 32) void indexer_weighted_kernel(
    const __grid_constant__ IndexerLaunchArgs a, int groups, int workers, int capacity) {
    using Storage = WeightedStorage<Width, Fp8>;
    extern __shared__ __align__(16) unsigned char storage[];
    auto& sm            = *reinterpret_cast<Storage*>(storage);
    constexpr int bytes = Storage::stride, steps = bytes / 32;
    constexpr int threads = Width * 32;
    constexpr int cols = Storage::cols, pages_per_stage = cols / 16,
                  address_stages = 32 / pages_per_stage;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (!threadIdx.x) pdl::trigger_dependents();
    for (int slot = blockIdx.x; slot < (a.is_ragged ? a.plan->slots : groups * workers);
         slot += gridDim.x) {
        Tile tile{};
        int worker;
        bool direct = false;
        if (a.is_ragged) {
            tile   = planned_tile(a, slot);
            worker = slot - tile.base;
        } else {
            const int group   = slot / workers;
            worker            = slot % workers;
            const int per_seq = idiv_up(a.tokens, Width);
            const int seq     = group / per_seq;
            tile.first        = seq * a.tokens + (group % per_seq) * Width;
            tile.count        = min(Width, (seq + 1) * a.tokens - tile.first);
            const int length  = lane < tile.count ? visibility(a, tile.first + lane) : 0;
            tile.visible      = __reduce_max_sync(full, length);
            if (tile.visible <= 512) continue;
            tile.row = a.table_rows[seq];
            // Small grids distribute a single packed leaf across several CTAs.
            // A larger grid prunes candidates within each resident warp.
            direct      = tile.visible <= capacity * 512;
            tile.splits = direct ? idiv_up(tile.visible, 512) : workers;
            tile.base   = group * capacity;
            if (worker == 0 && !lane && warp < tile.count) a.tiles[tile.first + warp] = tile;
        }
        const int q     = tile.first + warp;
        const int limit = warp < tile.count ? visibility(a, q) : 0;
        const int pages = idiv_up(tile.visible, cols);
        const int begin = direct ? worker * cols : (pages * worker / tile.splits) * cols;
        const int end   = direct ? tile.splits * 512
                                 : min(tile.visible, (pages * (worker + 1) / tile.splits) * cols);
        const int step  = direct ? workers * cols : cols;
        if (begin >= end) continue;
        // Prefetch 32 page addresses per warp across successive stages.
        // The hot stage consumes them with shuffles, hiding table latency.
        unsigned long long address = 0;
        const auto stage           = [&](int g, int buf, int iteration) {
            if (!(iteration % address_stages)) {
                const int page =
                    g + (lane / pages_per_stage) * step + (lane % pages_per_stage) * 16;
                const auto* p = page < tile.visible ? resolve_page_ptr(a.track, tile.row, page >> 4)
                                                              : a.track.arena_base;
                address       = reinterpret_cast<unsigned long long>(p);
            }
#pragma unroll
            for (int j = 0; j < cols * bytes / 16; j += threads) {
                const int x   = j + threadIdx.x;
                const int row = x / (bytes / 16), col = x % (bytes / 16) * 16;
                const int page = g + (row & ~15);
                const auto* p  = reinterpret_cast<const unsigned char*>(__shfl_sync(
                    full, address, (iteration % address_stages) * pages_per_stage + (row >> 4)));
                common::cp_async_zfill<16, Cache::cg>(&sm.keys[buf][row][col ^ ((row & 7) << 4)],
                                                      p + a.track.key_data_off +
                                                          (row & 15) * bytes + col,
                                                      g + row < tile.visible ? 16 : 0);
                if constexpr (Fp8) {
                    if (x % 128 == 0)
                        common::cp_async_zfill<16, Cache::cg>(&sm.scale[buf][row],
                                                              p + a.track.key_scale_off,
                                                              min(16, max(0, tile.visible - page)));
                }
            }
            cp_async_commit();
        };
        stage(begin, 0, 0);
        unsigned query[4][steps][2]{};
        float weight[4][2]{};
        if (limit > 512) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int head = n * 8 + (lane >> 2);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int h  = n * 8 + 2 * (lane & 3) + r;
                    weight[n][r] = Fp8 ? a.coefficients[q * 32 + h] : load_head_weight(a, q, h);
#pragma unroll
                    for (int k = 0; k < steps; ++k) {
                        const auto* src = Fp8 ? a.prepared_query
                                              : static_cast<const std::uint8_t*>(a.index_query);
                        const auto offset =
                            (std::size_t(q) * 32 + head) * bytes + k * 32 + r * 16 + (lane & 3) * 4;
                        query[n][k][r] = __ldg(reinterpret_cast<const unsigned*>(src + offset));
                    }
                }
            }
        }
        Key* keys  = sm.candidates[warp];
        int count  = 0;
        Key cutoff = 0;
        cp_async_wait<0>();
        __syncthreads();
        for (int g = begin, iteration = 0; g < end; g += step, ++iteration) {
            const int buf = iteration & 1;
            if (g + step < end) stage(g + step, buf ^ 1, iteration + 1);
            float acc[pages_per_stage][4][4]{};
#pragma unroll
            for (int k = 0; k < steps; ++k) {
#pragma unroll
                for (int m = 0; m < pages_per_stage; ++m) {
                    unsigned x, y, z, w;
                    const int row = m * 16 + (lane & 15);
                    const int col = (k * 32 + (lane >> 4) * 16) ^ ((lane & 7) << 4);
                    common::ldmatrix_x4(x, y, z, w, common::smem_addr(&sm.keys[buf][row][col]));
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        auto& c       = acc[m][n];
                        const auto& b = query[n][k];
                        if constexpr (Fp8)
                            common::mma_fp8_e4m3(c[0], c[1], c[2], c[3], x, y, z, w, b[0], b[1]);
                        else
                            common::mma_bf16(c[0], c[1], c[2], c[3], x, y, z, w, b[0], b[1]);
                    }
                }
            }
            // The four lanes in a quad each take one of the four reduced keys.
#pragma unroll
            for (int group = 0; group < cols / 32; ++group) {
                float score = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float lo = 0.f, hi = 0.f;
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            float v = fmaxf(0.f, acc[group * 2 + i / 2][n][(i % 2) * 2 + j]);
                            if (n < 2)
                                lo += weight[n][j] * v;
                            else
                                hi += weight[n][j] * v;
                        }
                    }
                    float val = lo + hi;
                    val += __shfl_xor_sync(full, val, 1);
                    val += __shfl_xor_sync(full, val, 2);
                    if ((lane & 3) == i) score = val;
                }
                const int row = group * 32 + (lane >> 2) + (lane & 3) * 8;
                if constexpr (Fp8) score *= common::ue8m0_to_float(sm.scale[buf][row]);
                const int id  = g + row;
                const Key key = pack_score_key(score, id);
                if (direct) {
                    if (limit > 512) {
                        const auto index =
                            (std::size_t(tile.base + (id >> 9)) * Width + warp) * 512;
                        a.ws_cands[index + (id & 511)] = id < limit ? key : 0;
                    }
                } else {
                    const bool keep     = id < limit && key > cutoff;
                    const unsigned bits = __ballot_sync(full, keep);
                    if (keep) keys[count + __popc(bits & ((1u << lane) - 1))] = key;
                    count += __popc(bits);
                }
            }
            // Use the stage barrier to align pruning across warps. Otherwise
            // independently filled queues stall the entire CTA one by one.
            cp_async_wait<0>();
            const bool prune = __syncthreads_or(count > pitch_qsa - cols || g + step >= end);
            if (prune && count > 512) {
                cutoff = warp_select<true>(keys, count, 512, sm.hist[warp], &count, g + step < end);
            }
        }
        if (!direct && limit > 512) {
            __syncwarp();
            const auto index = (std::size_t(tile.base + worker) * Width + warp) * 512;
            for (int j = lane; j < 512; j += 32) {
                if (tile.splits == 1)
                    a.out_block_ids[std::size_t(q) * 512 + j] = unpack_block_id(keys[j]);
                else
                    a.ws_cands[index + j] = j < count ? keys[j] : 0;
            }
            if (tile.splits == 1 && !lane) a.out_block_counts[q] = 512;
        }
        __syncthreads();
    }
}
