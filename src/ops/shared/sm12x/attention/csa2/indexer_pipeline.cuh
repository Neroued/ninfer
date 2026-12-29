// Included in the indexer translation unit after the shared selection machinery.
// A warp owns the score queue of one query. Independent warps pipeline gathered
// blocks, while four consecutive dense queries share one K tile.
constexpr unsigned full_mask = 0xffffffffu;

struct WarpFrontier {
    Key keys[leaf_slots];
    int hist[128];

    __device__ static void append(Key* dst, int& count, Key x, Key cut) {
        unsigned keep = __ballot_sync(full_mask, x > cut);
        int lane      = threadIdx.x % 32;
        if (x > cut) dst[count + __popc(keep & ((1u << lane) - 1))] = x;
        count += __popc(keep);
    }

    // Descend only into the bucket containing rank k. The in-place gather
    // writes behind the reader. No CTA-wide coordination is needed.
    __device__ Key compact(Key* data, int& count, int k, bool intermediate = false) {
        int lane = threadIdx.x % 32, need = k;
        Key prefix = 0, mask = 0;
        __syncwarp();
        for (int shift = intermediate ? 64 : 57; shift >= 0;
             shift     = shift ? max(0, shift - 7) : -1) {
#pragma unroll
            for (int z = 0; z < 4; z++) hist[lane * 4 + z] = 0;
            __syncwarp();
            for (int i = lane; i < count; i += 32) {
                Key x = data[i];
                if (shift == 64)
                    atomicAdd(hist + (coarse(x) >> 1), 1);
                else if ((x & mask) == prefix)
                    atomicAdd(hist + ((x >> shift) & 127), 1);
            }
            __syncwarp();
            int bin = 127 - lane * 4;
            int a = hist[bin], b = hist[bin - 1], c = hist[bin - 2], d = hist[bin - 3];
            int sum = a + b + c + d;
#pragma unroll
            for (int z = 1; z < 32; z *= 2) {
                int other = __shfl_up_sync(full_mask, sum, z);
                if (lane >= z) sum += other;
            }
            int before = sum - a - b - c - d;
            int owner  = __ffs(__ballot_sync(full_mask, sum >= need)) - 1;
            int size   = a;
            if (before + size < need) {
                before += size;
                size = b;
                bin--;
                if (before + size < need) {
                    before += size;
                    size = c;
                    bin--;
                    if (before + size < need) {
                        before += size;
                        size = d;
                        bin--;
                    }
                }
            }
            need -= __shfl_sync(full_mask, before, owner);
            bin  = __shfl_sync(full_mask, bin, owner);
            size = __shfl_sync(full_mask, size, owner);
            __syncwarp();
            if (shift == 64) {
                // Intermediate passes may retain the complete cutoff bucket.
                // Decode its inclusive lower endpoint so ties always survive.
                if (k - need + size <= k + (k == 512 ? 128 : 1024) && bin > 0) {
                    unsigned bound = bin == 64  ? 0
                                     : bin > 64 ? (120u * 8 + 2 * bin - 128) << 20
                                                : 0u - ((120u * 8 + 127 - 2 * bin) << 20);
                    prefix         = Key(bound ^ 0x80000000u) << 32;
                    break;
                }
                need = k;
                continue;
            }
            prefix |= Key(bin) << shift;
            mask |= Key(127) << shift;
            if (need == size) break;
        }
        int out = 0;
        for (int i = 0; i < count; i += 32) {
            Key x = i + lane < count ? data[i + lane] : 0;
            __syncwarp();
            append(data, out, x, prefix - 1);
            __syncwarp();
        }
        count = out;
        return prefix;
    }
};

template <Format F, int Width>
struct Stage {
    static constexpr int bytes       = Tile<F>::bytes;
    static constexpr int rows        = Width == 1 ? 16 : 32;
    static constexpr int scale_bytes = F == mx ? 4 : 1;
    alignas(16) Byte data[2][rows][bytes];
    alignas(16) Byte scales[2][rows * scale_bytes];
    int ids[2][rows / 8];

    __device__ void fetch(Index a, int q, int row, int vis, int begin, int end, int offset,
                          int iter, unsigned& address, int& id, std::uint64_t policy) {
        int lane = threadIdx.x % 32, tid = threadIdx.x % (32 * Width), buf = iter & 1;
        constexpr int blocks = rows / 8;
        if (!(iter % (32 / blocks))) {
            int i = begin + offset + lane;
            id    = i < end ? a.global_block<false>(q, i) : -1;
            if (id * 8 >= vis) id = -1;
            if (id >= 0) {
                unsigned pg = (unsigned(id) * 8) >> a.p.shift;
                address = a.p.table[size_t(row) * a.p.stride + (a.p.cp == 1 ? pg : pg / a.p.cp)];
            } else
                address = 0;
        }
        constexpr int per_block = bytes / 2;
#pragma unroll
        for (int i = 0; i < rows * bytes / 16; i += 32 * Width) {
            int r = (tid + i) / (bytes / 16), col = (tid + i) % (bytes / 16) * 16;
            int source    = iter * blocks % 32 + r / 8;
            int block     = __shfl_sync(full_mask, id, source);
            size_t page   = size_t(__shfl_sync(full_mask, address, source)) << 8;
            int j         = block * 8 + r % 8;
            unsigned slot = block >= 0 ? a.p.slot(j) : 0;
            int valid     = block >= 0 && j < vis;
            common::cp_async_cache_hint<Cache::cg>(&data[buf][r][col ^ ((r % (bytes / 16)) * 16)],
                                                   a.p.codes + page + slot * bytes + col,
                                                   valid ? 16 : 0, policy);
            if (!((tid + i) % per_block)) {
                ids[buf][r / 8] = block;
                if constexpr (F == mx) {
#pragma unroll
                    for (int k = 0; k < 2; k++)
                        common::cp_async_cache_hint<Cache::cg>(
                            &scales[buf][r * 4 + k * 16], a.p.scales + page + slot * 4 + k * 16,
                            valid ? min(16, max(0, 4 * (vis - j) - k * 16)) : 0, policy);
                } else if constexpr (has_fp8_k_scale(F)) {
                    if (Width == 1 && !a.filter && a.p.shift >= 4) {
                        // Dense tiles begin at an even local block. A pair
                        // shares a page whenever it holds at least 16 slots.
                        if (!(r % 16))
                            common::cp_async_cache_hint<Cache::cg>(
                                &scales[buf][r], a.p.scales + page + slot,
                                valid ? min(16, vis - j) : 0, policy);
                    } else {
                        // Filtered blocks can be in unrelated pages.
#pragma unroll
                        for (int k = 0; k < 2; k++)
                            common::cp_async_zfill<4>(&scales[buf][r + k * 4],
                                                      a.p.scales + page + slot + k * 4,
                                                      valid ? min(4, max(0, vis - j - k * 4)) : 0);
                    }
                }
            }
        }
        common::cp_commit();
    }

    __device__ void compute(const Tile<F>& tile, int buf, int vis, Key& slot_key, Key& block_key,
                            bool source) {
        int lane  = threadIdx.x % 32;
        slot_key  = 0;
        block_key = 0;
#pragma unroll
        for (int m = 0; m < rows / 16; m++) {
            int krow    = m * 16 + (lane & 15);
            int row     = m * 16 + lane / 4;
            unsigned sa = 0;
            if constexpr (F == mx)
                sa = common::load_vec<unsigned>(&scales[buf][4 * (row + (lane & 1) * 8)]);
            float acc[4][4]{};
#pragma unroll
            for (int z = 0; z < Tile<F>::steps; z++) {
                unsigned x, y, u, v;
                int col = (z * 32 + (lane >> 4) * 16) ^ ((krow % (bytes / 16)) * 16);
                common::ldmatrix_x4(x, y, u, v, common::smem_addr(&data[buf][krow][col]));
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    auto& c = acc[h];
                    auto b  = tile.query[h][z];
                    if constexpr (F == mx)
                        mma_mx(c, make_uint2(x, u), make_uint2(y, v), b, sa >> (16 * z),
                               tile.qscale[h] >> (16 * z));
                    else
                        common::mma_fp8_e4m3(c[0], c[1], c[2], c[3], x, y, u, v, b.x, b.y);
                }
            }
#pragma unroll
            for (int r = 0; r < 2; r++) {
                float score = 0;
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    score = fmaf(tile.weights[h][0], fmaxf(0, acc[h][2 * r]), score);
                    score = fmaf(tile.weights[h][1], fmaxf(0, acc[h][2 * r + 1]), score);
                }
                score = common::warp_sum<4>(score);
                if constexpr (has_fp8_k_scale(F))
                    score *= common::ue8m0_to_float(scales[buf][row + r * 8]);
                int block = ids[buf][2 * m + r], j = block * 8 + lane / 4;
                bool live = block >= 0 && j < vis;
                if (lane % 4 == m * 2 + r && live) slot_key = pack(score, j);
                if (source) {
                    float best = common::warp_max(live ? score : -CUDART_INF_F);
                    if (lane == m * 2 + r && block >= 0 && block * 8 < vis)
                        block_key = pack(block == (vis - 1) / 8 ? CUDART_INF_F : best, block);
                }
            }
        }
    }
};

struct Partition {
    int n, fan, width, sw, bw;

    __device__ int block_stride() const { return width > 2048 ? block_queue : bw; }

    __device__ Partition(Index a, int q) {
        int first = q;
        if (a.shared) first -= q % a.b.t % 4;
        int length = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if (i == 0 || (a.shared && first % a.b.t + i < a.b.t))
                length = max(length, a.length(first + i, a.visible(first + i)));
        }
        n          = length;
        int chunks = max(1, (n + 3) / 4);
        int each   = (chunks + a.splits - 1) / a.splits;
        // A full leaf covers sixteen 32-slot chunks. Align medium rows
        // to that frontier instead of producing a nearly empty last parent.
        constexpr int leaf_chunks = 512 / 32;
        if (each > leaf_chunks / 2 && each < leaf_chunks) each = leaf_chunks;
        width = each * 4;
        fan   = (chunks + each - 1) / each;
        // Keep the slot frontier intact. The parent performs the final
        // exact cut, saving a full warp radix pass on each long leaf.
        sw = min(width * 8, leaf_slots);
        bw = min(width, a.splits == 1 ? block_queue : 2048);
    }

    __device__ int total(bool blocks) const { return fan * (blocks ? bw : sw); }

    __device__ int parents(bool blocks) const {
        return (total(blocks) + parent_keys - 1) / parent_keys;
    }
};

template <Format F, int Width>
__global__ __maxnreg__(is_fp8_code(F) ? (Width == 1 ? 96 : 114) : 88) void pipeline_kernel(Index a) {
    constexpr int warps = Width == 4 ? 4 : 2;
    __shared__ Stage<F, Width> stage[warps / Width];
    __shared__ WarpFrontier frontier[warps];
    if (!threadIdx.x) pdl::trigger_dependents();
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int seq, first, split;
    if constexpr (Width == 4) {
        int tile = blockIdx.x / a.splits, per = (a.b.t + 3) / 4;
        seq   = tile / per;
        first = seq * a.b.t + tile % per * 4;
        split = blockIdx.x % a.splits;
    } else {
        int task = blockIdx.x * warps + warp;
        first    = task / a.splits;
        if (first >= a.b.n) return;
        seq   = a.b.segment(first);
        split = task % a.splits;
    }
    int q = first + warp % Width;
    Partition part(a, first);
    if (!part.n || split >= part.fan) return;
    int row = a.b.rows[seq], end = min(part.n, (split + 1) * part.width),
        begin = split * part.width;
    int vis   = 0;
    if (Width == 1 || q < (seq + 1) * a.b.t) vis = a.visible(q);
    int upper = vis;
    if constexpr (Width == 4)
        upper = __reduce_max_sync(
            full_mask, lane < 4 && first + lane < (seq + 1) * a.b.t ? a.visible(first + lane) : 0);
    auto& st           = stage[warp / Width];
    auto& queue        = frontier[warp];
    bool valid         = Width == 1 || q < (seq + 1) * a.b.t;
    bool source        = a.blocks.ids && !a.dense_candidates(part.n);
    Key* leaf          = a.partial + size_t(valid ? q : first) * a.splits * leaf_stride;
    Key* candidates    = leaf + part.total(false) + split * part.block_stride();
    auto policy        = common::l2_streaming_policy();
    unsigned address   = 0;
    int id             = -1;
    constexpr int step = Stage<F, Width>::rows / 8;
    if (begin < end) st.fetch(a, first, row, upper, begin, end, 0, 0, address, id, policy);
    Tile<F> tile;
    if (vis) tile.template init<true>(a.q, q, a.b.n);
    int ns = 0, nb = 0;
    Key cut = 0, block_cut = 0;
    common::cp_wait<0>();
    if constexpr (Width == 4)
        __syncthreads();
    else
        __syncwarp();
    for (int i = 0, iter = 0; begin + i < end; i += step, iter++) {
        if (begin + i + step < end)
            st.fetch(a, first, row, upper, begin, end, i + step, iter + 1, address, id, policy);
        if (vis) {
            Key sk, bk;
            st.compute(tile, iter & 1, vis, sk, bk, source);
            queue.append(queue.keys, ns, sk, cut);
            if (source) queue.append(candidates, nb, bk, block_cut);
            if (ns > leaf_slots - 32) cut = queue.compact(queue.keys, ns, 512, true);
            if (nb > block_queue - 4) block_cut = queue.compact(candidates, nb, 2048, true);
        }
        common::cp_wait<0>();
        if constexpr (Width == 4)
            __syncthreads();
        else
            __syncwarp();
    }
    if (!valid || !vis) return;
    __syncwarp();
    for (int i = lane; i < part.sw; i += 32) leaf[split * part.sw + i] = i < ns ? queue.keys[i] : 0;
    if (source) {
        if (nb > part.bw) queue.compact(candidates, nb, 2048);
        __syncwarp();
        for (int i = nb + lane; i < part.bw; i += 32) candidates[i] = 0;
    }
}

// Each parent selects from up to 4096 keys. If one parent covers
// the whole row it publishes the selection directly.
__global__ void parent_kernel(Index a, int slot_parents, int all_parents) {
    __shared__ Histogram hist;
    __shared__ Buffer<4096, true> top;
    if (!threadIdx.x) pdl::trigger_dependents();
    int q = blockIdx.x / all_parents, parent = blockIdx.x % all_parents;
    bool blocks = parent >= slot_parents;
    if (blocks) parent -= slot_parents;
    Partition part(a, q);
    if (!part.n || !a.visible(q)) {
        if (!parent) clear_selection((blocks ? a.blocks : a.slots).row(q));
        return;
    }
    if (blocks && a.dense_candidates(part.n)) {
        if (!parent) enumerate(a.blocks.row(q), a.length(q, a.visible(q)));
        return;
    }
    int fan = part.parents(blocks);
    if (parent >= fan) return;
    int k = blocks ? 2048 : 512;
    int n = min(parent_keys, part.total(blocks) - parent * parent_keys);
    const auto* src =
        a.partial + size_t(q) * a.splits * leaf_stride + (blocks ? part.total(false) : 0);
    // Stride-4096 split padding only separates adjacent splits when part.fan > 1 (a.splits > 1,
    // part.bw == 2048 < block_queue). With part.fan == 1 (a.splits == 1), all part.bw <= 4096 keys
    // reside contiguously in split 0 at src[0..part.bw-1].
    bool padded = blocks && part.fan > 1 && part.bw < part.block_stride();
    src += padded ? parent * 2 * block_queue : parent * parent_keys;
    pdl::wait_for_dependencies();
    // A single parent may contain more than K physical entries solely
    // because of the padded last leaf. Compact those rows before deciding
    // whether they need an exact cut or a full-width score sort.
    if (fan == 1 && n <= 2 * k) {
        top.init();
        __syncthreads();
        // All lanes participate in the append ballot, including padding.
        for (int base = 0; base < n; base += threads) {
            int i = base + threadIdx.x;
            top.insert(i < n ? src[padded && i >= 2048 ? i + block_queue - 2048 : i] : 0);
        }
    } else {
        if (!threadIdx.x) top.size = n;
        for (int i = threadIdx.x; i < n; i += threads)
            top.keys[i] = src[padded && i >= 2048 ? i + block_queue - 2048 : i];
    }
    __syncthreads();
    auto out  = (blocks ? a.blocks : a.slots).row(q);
    auto* dst = a.parents;
    if (fan > 1)
        dst +=
            size_t(q) * all_parents * parent_stride + (blocks ? slot_parents * parent_stride : 0);
    int width = min(k, part.total(blocks));
    top.finish(hist, out, fan == 1 ? nullptr : dst + parent * width, width,
               fan * width <= parent_keys
                   ? nullptr
                   : reinterpret_cast<int*>(dst + fan * width + parent * extra));
}
