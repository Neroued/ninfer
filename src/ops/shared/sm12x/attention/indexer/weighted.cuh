// Each stage serves all queries in the CTA. A warp usually handles one
// query. Paired direct tiles reuse the staged K for a second query before
// the buffer is recycled. Streaming selection retains one queue per warp.
template <int Width, bool Fp8>
struct WeightedStorage {
    static constexpr int stride = Fp8 ? 128 : 256;
    static constexpr int cols   = Fp8 && Width >= 4 ? 64 : 32;
    alignas(16) unsigned char keys[2][cols][stride];
    alignas(16) unsigned char scale[2][cols];

    // The BF16 query needs exactly one queue's worth of shared memory.
    // It is in registers before scoring starts and the queue becomes live.
    struct Queue {
        Key keys[pitch_qsa];
        int hist[128];
    };

    static_assert(sizeof(Queue) == 32 * 256);

    union alignas(16) Row {
        Queue candidate;
        unsigned char staged[32][256];
    } rows[Width];
};

// Every parent consumes eight 512-key leaves. When there is spare space,
// fit six partitions of 640 keys in that same range. The final worker
// owns the remaining entries so each parent starts on a worker boundary.
constexpr int coarse_keys           = 512 + selection_slack;
constexpr int partitions_per_parent = Layout::fan_in * 512 / coarse_keys;
constexpr int parent_tail           = Layout::fan_in * 512 % coarse_keys;

template <int Width, bool Fp8, bool Paired = false, bool Wide = false, bool Cp = false>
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
        bool pair = false, direct = false;
        if (a.is_ragged) {
            tile   = planned_tile(a, slot);
            worker = slot - tile.base;
        } else {
            // In a paired direct scan, only even groups load K. Swap
            // adjacent groups on the second iteration so every CTA gets
            // one scan. Long rows still visit consecutive groups per wave.
            const int idx     = slot / workers;
            const int group   = Paired && slot >= int(gridDim.x) ? (idx ^ 1) : idx;
            worker            = slot % workers;
            const int per_seq = idiv_up(a.tokens, Width);
            const int seq     = group / per_seq;
            tile.first        = seq * a.tokens + (group % per_seq) * Width;
            tile.count        = min(Width, (seq + 1) * a.tokens - tile.first);
            const int glength = lane < tile.count ? global_visibility(a, tile.first + lane) : 0;
            int max_global    = __reduce_max_sync(full, glength);
            if constexpr (Cp) {
                const int llength =
                    lane < tile.count ? local_visibility_from_global<true>(a, glength) : 0;
                tile.visible = __reduce_max_sync(full, llength);
            } else {
                tile.visible = max_global;
            }
            if constexpr (Paired) {
                const int base        = (tile.first / (2 * Width)) * (2 * Width);
                const int bg          = lane < 2 * Width ? global_visibility(a, base + lane) : 0;
                const int both_global = __reduce_max_sync(full, bg);
                int both_local        = both_global;
                if constexpr (Cp) {
                    const int bl =
                        lane < 2 * Width ? local_visibility_from_global<true>(a, bg) : 0;
                    both_local = __reduce_max_sync(full, bl);
                }
                pair = both_local <= capacity * 512;
                if (pair && (group & 1)) continue;
                if (pair) {
                    tile.visible = both_local;
                    max_global   = both_global;
                }
            }
            if (max_global <= 512 || (Cp && tile.visible == 0)) continue;
            tile.row = a.table_rows[seq];
            // Small grids distribute a single packed leaf across several CTAs.
            // A larger grid prunes candidates within each resident warp.
            direct      = tile.visible <= capacity * 512;
            tile.splits = direct ? idiv_up(tile.visible, 512) : workers;
            tile.base   = group * capacity;
        }
        // A dense row owns a contiguous range of leaves. Use the spare
        // space after the worker partitions to defer the last exact prune
        // to the merge. Ragged tiles keep the planner's interleaved layout.
        const int row_base = tile.base * Width + warp * capacity;
        // In a flat merge, spare leaves can hold either the entire
        // queue or the coarse radix boundary. In a tree, align every
        // parent with the first key of a worker's partition.
        const int flat_keys       = !a.is_ragged && !direct && workers > 1 && workers <= 32
                                        ? (2 * workers <= capacity ? 1024
                                           : workers % 4 == 0 && workers * 5 / 4 <= capacity ? coarse_keys
                                                                                             : 512)
                                        : 512;
        const bool last_in_parent = worker % partitions_per_parent == partitions_per_parent - 1;
        const int partition_keys =
            Wide ? coarse_keys + (last_in_parent ? parent_tail : 0) : flat_keys;
        if (!a.is_ragged && worker == 0 && !lane && warp < tile.count) {
            auto row = tile;
            row.base = row_base;
            row.first += warp;
            if constexpr (Cp) {
                if (direct && tile.splits == 1) row.splits = -1;
            }
            if (!direct)
                row.splits = Wide ? workers / partitions_per_parent * Layout::fan_in
                                  : workers * partition_keys / 512;
            if (workers > 32) a.query_tile[row.first] = 0;
            a.tiles[row.first] = row;
            if (pair) {
                row.base += capacity * Width;
                row.first += Width;
                a.tiles[row.first] = row;
            }
        }
        const int q      = tile.first + warp;
        const int glimit = warp < tile.count ? global_visibility(a, q) : 0;
        const int limit =
            (warp < tile.count && glimit > 512) ? local_visibility_from_global<Cp>(a, glimit) : 0;
        const int pages = idiv_up(tile.visible, cols);
        // The tree relies on consecutive partition ranges. Stripe smaller
        // groups so adjacent workers fetch adjoining pages.
        const bool striped = direct || (!a.is_ragged && workers <= 3);
        const int begin    = striped ? worker * cols : (pages * worker / tile.splits) * cols;
        const int end      = direct    ? tile.splits * 512
                             : striped ? tile.visible
                                       : min(tile.visible, (pages * (worker + 1) / tile.splits) * cols);
        const int step     = striped ? workers * cols : cols;
        if (begin >= end) continue;
        // Prefetch 32 page addresses per warp across successive stages.
        // The hot stage consumes them with shuffles, hiding table latency.
        unsigned long long address = 0;
        const auto policy          = common::l2_streaming_policy();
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
                common::cp_async_cache_hint<Cache::cg>(&sm.keys[buf][row][col ^ ((row & 7) << 4)],
                                                       p + a.track.key_data_off +
                                                           (row & 15) * bytes + col,
                                                       g + row < tile.visible ? 16 : 0, policy);
                if constexpr (Fp8) {
                    if (x % 128 == 0)
                        common::cp_async_cache_hint<Cache::cg>(
                            &sm.scale[buf][row], p + a.track.key_scale_off,
                            min(16, max(0, tile.visible - page)), policy);
                }
            }
            cp_async_commit();
        };
        stage(begin, 0, 0);
        // The first K stage can overlap rotation. The query and folded
        // weights must be read through coherent loads after this wait.
        if constexpr (Fp8) {
            if (!a.is_ragged) pdl::wait_for_dependencies();
        }
        constexpr int rows = Paired ? 2 : 1;
        unsigned query[rows][4][steps][2]{};
        float weight[rows][4][2]{};
        const int other_g = pair ? global_visibility(a, q + Width) : 0;
        const int other =
            (pair && other_g > 512) ? local_visibility_from_global<Cp>(a, other_g) : 0;
#pragma unroll
        for (int u = 0; u < rows; ++u) {
            const int qi = q + u * Width;
            if ((u ? other : limit) > 0) {
                if constexpr (!Fp8) {
                    auto& staged_query = sm.rows[warp].staged;
                    const auto* src =
                        static_cast<const unsigned char*>(a.index_query) + std::size_t(qi) * 8192;
#pragma unroll
                    for (int r = 0; r < 32; r += 2) {
                        const int row = r + (lane >> 4), col = (lane & 15) * 16;
                        common::cp_async_zfill<16, Cache::cg>(
                            &staged_query[row][col ^ ((row & 7) << 4)], src + row * 256 + col, 16);
                    }
                    cp_async_commit();
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int r = 0; r < 2; ++r)
                            weight[u][n][r] = load_head_weight(a, qi, n * 8 + 2 * (lane & 3) + r);
                    }
                    cp_async_wait<0>();
                    __syncwarp();
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
#pragma unroll
                        for (int k = 0; k < steps; k += 2) {
                            const int row = n * 8 + (lane & 7),
                                      col = (k * 32 + (lane >> 3) * 16) ^ ((row & 7) << 4);
                            common::ldmatrix_x4(query[u][n][k][0], query[u][n][k][1],
                                                query[u][n][k + 1][0], query[u][n][k + 1][1],
                                                common::smem_addr(&staged_query[row][col]));
                        }
                    }
                } else {
#pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const int head = n * 8 + (lane >> 2);
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int h     = n * 8 + 2 * (lane & 3) + r;
                            weight[u][n][r] = a.coefficients[qi * 32 + h];
                            const auto offset =
                                (std::size_t(qi) * 32 + head) * bytes + r * 64 + (lane & 3) * 16;
                            const auto v = common::load_vec<uint4>(a.prepared_query + offset);
                            query[u][n][r * 2][0]     = v.x;
                            query[u][n][r * 2][1]     = v.y;
                            query[u][n][r * 2 + 1][0] = v.z;
                            query[u][n][r * 2 + 1][1] = v.w;
                        }
                    }
                }
            }
        }
        Key* keys  = sm.rows[warp].candidate.keys;
        int count  = 0;
        Key cutoff = 0;
        cp_async_wait<0>();
        __syncthreads();
        // Keep candidate maintenance out of the direct MMA loop.
        const auto run = [&]<bool Direct, bool TwoQueries = false>() {
            // Unroll both buffers of the four-warp FP8 pipeline. Keep the
            // wider tree's loop compact to limit register pressure.
            constexpr int factor = Fp8 && Width == 4 && !Wide ? 2 : 1;
#pragma unroll factor
            for (int g = begin, iteration = 0; g < end; g += step, ++iteration) {
                const int buf = iteration & 1;
                if (g + step < end) stage(g + step, buf ^ 1, iteration + 1);
#pragma unroll
                for (int u = 0; u < (TwoQueries ? 2 : 1); ++u) {
                    const int bound = u ? other : limit;
                    float acc[pages_per_stage][4][4]{};
#pragma unroll
                    for (int k = 0; k < steps; ++k) {
#pragma unroll
                        for (int m = 0; m < pages_per_stage; ++m) {
                            unsigned x, y, z, w;
                            const int row = m * 16 + (lane & 15);
                            const int col = (k * 32 + (lane >> 4) * 16) ^ ((lane & 7) << 4);
                            common::ldmatrix_x4(x, y, z, w,
                                                common::smem_addr(&sm.keys[buf][row][col]));
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                auto& c       = acc[m][n];
                                const auto& b = query[u][n][k];
                                if constexpr (Fp8)
                                    common::mma_fp8_e4m3(c[0], c[1], c[2], c[3], x, y, z, w, b[0],
                                                         b[1]);
                                else
                                    common::mma_bf16(c[0], c[1], c[2], c[3], x, y, z, w, b[0],
                                                     b[1]);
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
                                    float v =
                                        fmaxf(0.f, acc[group * 2 + i / 2][n][(i % 2) * 2 + j]);
                                    if (n < 2)
                                        lo += weight[u][n][j] * v;
                                    else
                                        hi += weight[u][n][j] * v;
                                }
                            }
                            float val = lo + hi;
                            val += __shfl_xor_sync(full, val, 1);
                            val += __shfl_xor_sync(full, val, 2);
                            if ((lane & 3) == i) score = val;
                        }
                        const int row = group * 32 + (lane >> 2) + (lane & 3) * 8;
                        if constexpr (Fp8) score *= common::ue8m0_to_float(sm.scale[buf][row]);
                        const int id = g + row;
                        const Key key =
                            pack_score_key(score, local_to_global_block<Cp, true>(a.track, id));
                        if constexpr (Direct) {
                            if (bound > 0) {
                                a.ws_cands[std::size_t(row_base + u * Width * capacity) * 512 +
                                           id] = id < bound ? key : 0;
                            }
                        } else {
                            const bool keep     = id < bound && key > cutoff;
                            const unsigned bits = __ballot_sync(full, keep);
                            if (keep) keys[count + __popc(bits & ((1u << lane) - 1))] = key;
                            count += __popc(bits);
                        }
                    }
                }
                // Use the stage barrier to align pruning across warps. Otherwise
                // independently filled queues stall the entire CTA one by one.
                cp_async_wait<0>();
                if constexpr (Direct)
                    __syncthreads();
                else {
                    const bool more = g + step < end;
                    const bool prune =
                        __syncthreads_or(count > (more ? pitch_qsa - cols : partition_keys));
                    if (prune && count > 512) {
                        cutoff = warp_select<true>(keys, count, 512, sm.rows[warp].candidate.hist,
                                                   &count, more || partition_keys > 512);
                    }
                }
            }
        };
        if (Paired && pair)
            run.template operator()<true, true>();
        else if (direct)
            run.template operator()<true>();
        else
            run.template operator()<false>();
        if (!direct && limit > 0) {
            __syncwarp();
            const int offset =
                Wide ? worker * coarse_keys + worker / partitions_per_parent * parent_tail
                     : worker * partition_keys;
            const auto index = a.is_ragged ? (std::size_t(tile.base + worker) * Width + warp) * 512
                                           : std::size_t(row_base) * 512 + offset;
            if constexpr (Cp) {
                if (tile.splits == 1) {
                    const int out_n = min(count, 512);
                    for (int j = lane; j < 512; j += 32) {
                        const Key kv = j < out_n ? keys[j] : Key(0);
                        a.out_block_keys[std::size_t(q) * 512 + j] = kv;
                        if (a.out_block_ids && j < out_n)
                            a.out_block_ids[std::size_t(q) * 512 + j] = unpack_block_id(kv);
                    }
                    if (!lane && a.out_block_counts) a.out_block_counts[q] = out_n;
                } else {
                    for (int j = lane; j < partition_keys; j += 32)
                        a.ws_cands[index + j] = j < count ? keys[j] : 0;
                }
            } else {
                for (int j = lane; j < partition_keys; j += 32) {
                    if (tile.splits == 1)
                        a.out_block_ids[std::size_t(q) * 512 + j] = unpack_block_id(keys[j]);
                    else
                        a.ws_cands[index + j] = j < count ? keys[j] : 0;
                }
                if (tile.splits == 1 && !lane) a.out_block_counts[q] = 512;
            }
        }
        __syncthreads();
    }
}
