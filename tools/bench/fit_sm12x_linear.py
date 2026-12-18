#!/usr/bin/env python3
"""
Two-stage physically-bounded SM12x linear cost-model fitter & Pareto dead-kernel analyzer.
Exact 1-to-1 port of src/ops/shared/sm12x/linear/core/cost_model.h.
Uses Python standard library only (multiprocessing across CPU cores).
"""
import argparse, csv, glob, math, os, re, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

# ---------------------------------------------------------------------------
# Hardware profiles (exact match to rtx5090/hw_profile.h & spark/hw_profile.h)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HwProfile:
    name: str
    sm_count: int
    l2_bytes: int
    smem_per_sm_bytes: int
    hbm_bw_gbps: float
    l2_bw_gbps: float
    bw_sat_fraction: float
    bf16_tflops: float
    fp8_tflops: float
    mxfp8_tflops: float
    fp4_tflops: float
    launch_overhead_us: float
    quant_bw_efficiency: float
    reduce_bw_efficiency: float

HW_PROFILES = {
    "rtx5090": HwProfile(
        name="rtx5090", sm_count=170, l2_bytes=96 << 20, smem_per_sm_bytes=99 << 10,
        hbm_bw_gbps=1785.0, l2_bw_gbps=6500.0, bw_sat_fraction=0.38,
        bf16_tflops=240.0, fp8_tflops=960.0, mxfp8_tflops=960.0, fp4_tflops=1920.0,
        launch_overhead_us=0.55, quant_bw_efficiency=0.78, reduce_bw_efficiency=0.82,
    ),
    "spark": HwProfile(
        name="dgx_spark", sm_count=48, l2_bytes=24 << 20, smem_per_sm_bytes=99 << 10,
        hbm_bw_gbps=268.7, l2_bw_gbps=2500.0, bw_sat_fraction=0.22,
        bf16_tflops=125.89, fp8_tflops=249.75, mxfp8_tflops=249.52, fp4_tflops=499.02,
        launch_overhead_us=0.55, quant_bw_efficiency=0.75, reduce_bw_efficiency=0.80,
    ),
}

UNIFORM_SK_PARTS = (2, 3, 4, 5, 6, 8, 12, 16)

QTYPE_W_BPE = {
    "BF16": 2.0,
    "FP8": 1.0,
    "FP8_E4M3FN_ROW_BF16": 1.0,
    "MXFP8": 1.0 + 1.0 / 32.0,
    "FP8_BLOCK_FP32": 1.0 + 4.0 / (128.0 * 128.0),
    "FP8_BLOCK_BF16": 1.0 + 2.0 / (128.0 * 128.0),
    "NVFP4": 0.5 + 1.0 / 16.0,
    "NVFP4_MUL": 0.5 + 1.0 / 16.0,
    "Q8": 1.0 + 2.0 / 32.0,
    "Q4": 0.5 + 2.0 / 64.0,
    "Q5": 0.625 + 2.0 / 64.0,
    "Q6": 0.75 + 2.0 / 64.0,
}

def div_up(a: int, b: int) -> int:
    return (a + b - 1) // b

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)

def peak_tflops(hw: HwProfile, qtype: str, act_path: int) -> float:
    if act_path == 0:
        return hw.bf16_tflops
    if act_path == 1:
        return hw.mxfp8_tflops if qtype == "MXFP8" else hw.fp8_tflops
    return hw.fp4_tflops

def act_bpe(act_path: int, qtype: str, k: int) -> float:
    if act_path == 0:
        return 2.0
    if act_path == 1:
        if qtype in ("FP8", "FP8_E4M3FN_ROW_BF16"):
            return 1.0 + 4.0 / max(k, 32)
        if qtype in ("FP8_BLOCK_FP32", "FP8_BLOCK_BF16"):
            return 1.0 + 4.0 / 128.0
        return 1.0 + 1.0 / 32.0
    return 0.5 + 1.0 / 16.0

@dataclass
class KernelMeta:
    kid: int
    name: str
    qtype: str
    archetype: str
    act_path: int
    bm: int
    bn: int
    bk: int
    occ: int
    warps: int
    internal_tail_split_k: bool = False
    fixed_split_k: int = 1
    fused_quantize: bool = False
    split_k_cap: int = 0 # 0=None, 1=Uniform, 2=TailWave, 3=Both
    supports_raster: bool = True

def parse_descriptor_flags(repo_root: Path):
    """Extract internal_tail_split_k, fixed_split_k, fused_quantize, split_k_cap from C++ descriptors."""
    flags = {}
    for f in glob.glob(str(repo_root / "src/ops/shared/sm12x/linear/*/*_descriptors.cpp")):
        txt = Path(f).read_text()
        # Parse enum header in same dir to resolve k... enum constants -> int id
        enum_map = {}
        for h in glob.glob(str(Path(f).parent / "*_pool.cuh")):
            ht = Path(h).read_text()
            for m in re.finditer(r'(k[A-Za-z0-9_]+)\s*=\s*(\d+)', ht):
                enum_map[m.group(1)] = int(m.group(2))
        # Match descriptor initializers
        for blk in txt.split("KernelDescriptor{")[1:]:
            end = blk.find("},")
            body = blk[:end] if end != -1 else blk[:600]
            m_id = re.search(r'\.id\s*=\s*(k[A-Za-z0-9_]+|\d+)', body)
            if not m_id:
                continue
            raw_id = m_id.group(1)
            kid = int(raw_id) if raw_id.isdigit() else enum_map.get(raw_id)
            if kid is None:
                continue
            itsk = bool(re.search(r'\.internal_tail_split_k\s*=\s*true', body))
            m_fsk = re.search(r'\.fixed_split_k\s*=\s*(\d+)', body)
            fsk = int(m_fsk.group(1)) if m_fsk else 1
            fq = bool(re.search(r'\.fused_quantize\s*=\s*true', body))
            skc = 0
            if re.search(r'SplitKCapability::Both', body):
                skc = 3
            elif re.search(r'SplitKCapability::Uniform', body):
                skc = 1
            elif re.search(r'SplitKCapability::TailWave', body):
                skc = 2
            am = int(re.search(r'\.align_m\s*=\s*(\d+)', body).group(1)) if re.search(r'\.align_m\s*=\s*(\d+)', body) else 1
            ak = int(re.search(r'\.align_k\s*=\s*(\d+)', body).group(1)) if re.search(r'\.align_k\s*=\s*(\d+)', body) else 1
            flags[kid] = (itsk, fsk, fq, skc, am, ak)
        # Also handle helper calls like make_bf16_desc(...) if any
        for m in re.finditer(r'(k[A-Za-z0-9_]+)\s*,', txt):
            pass
    # Also parse bf16_descriptors.cpp helper calls explicitly
    bf16_f = repo_root / "src/ops/shared/sm12x/linear/bf16/bf16_descriptors.cpp"
    if bf16_f.exists():
        ht = (repo_root / "src/ops/shared/sm12x/linear/bf16/bf16_pool.cuh").read_text()
        enum_map = {m.group(1): int(m.group(2)) for m in re.finditer(r'(k[A-Za-z0-9_]+)\s*=\s*(\d+)', ht)}
        txt = bf16_f.read_text()
        for line in txt.splitlines():
            for kname, kid in enum_map.items():
                if kname in line and kid not in flags:
                    skc = 3 if ("SplitKCapability::Both" in line or "tma_" in line or "cpasync_" in line) else 0
                    if "gemv" in line or "simt" in line or "sliced" in line or "persist" in line:
                        skc = 0
                    am = 1
                    ak = 1
                    flags[kid] = (False, 1, False, skc, am, ak)
    return flags

def choose_raster(hw: HwProfile, km: KernelMeta, m: int, n: int, k: int):
    tiles_m = div_up(m, km.bm)
    tiles_n = div_up(n, km.bn)
    if tiles_m <= 1 or tiles_n <= 1:
        return (0, 1) # RowFast
    if not km.supports_raster or km.archetype in ("gemv", "simt"):
        return (0, 1)
    wt_elem = QTYPE_W_BPE[km.qtype]
    ax_elem = act_bpe(km.act_path, km.qtype, k)
    w_bytes = float(m) * k * wt_elem
    x_bytes = float(n) * k * ax_elem
    y_bytes = float(m) * n * 2.0
    row_tile_bytes = float(km.bm) * k * wt_elem
    tok_tile_bytes = float(km.bn) * k * ax_elem
    l2_f = float(hw.l2_bytes)
    l2_eff = 0.78 * l2_f

    if y_bytes >= 1.5 * (w_bytes + x_bytes) and w_bytes <= 0.35 * l2_f:
        return (0, 1)
    if x_bytes <= 0.45 * l2_f and w_bytes > l2_f:
        return (1, 1) # TokenFast

    wave_ctas = float(max(1, hw.sm_count * km.occ))
    best = (1, 1)
    best_dram = 1e30

    for g in (1, 2, 4, 6, 8, 12, 16):
        if g <= tiles_m:
            gf = float(g)
            c_wave = min(float(tiles_n), max(1.0, wave_ctas / gf))
            w_strip = gf * row_tile_bytes
            w_spill = clamp((w_strip - 0.65 * l2_eff) / (0.35 * l2_eff), 0.0, 1.0)
            n_waves = max(1.0, float(tiles_n) / c_wave)
            w_mult = 1.0 + (n_waves - 1.0) * w_spill
            x_avail = max(0.20 * l2_eff, l2_eff - min(w_strip, 0.70 * l2_eff))
            x_spill = clamp((x_bytes - 0.65 * x_avail) / (0.35 * l2_eff), 0.0, 1.0)
            m_grps = float(div_up(tiles_m, g))
            x_mult = 1.0 + (m_grps - 1.0) * x_spill
            score = (w_mult * w_bytes + x_mult * x_bytes) * (1.0 - 1e-4 * gf)
            if score < best_dram:
                best_dram = score
                best = (1, 1) if g <= 1 else (2, g)
        if g <= tiles_n:
            gf = float(g)
            r_wave = min(float(tiles_m), max(1.0, wave_ctas / gf))
            x_strip = gf * tok_tile_bytes
            x_spill = clamp((x_strip - 0.65 * l2_eff) / (0.35 * l2_eff), 0.0, 1.0)
            m_waves = max(1.0, float(tiles_m) / r_wave)
            x_mult = 1.0 + (m_waves - 1.0) * x_spill
            w_spill = clamp((w_bytes - 0.55 * l2_eff) / (0.45 * l2_eff), 0.0, 1.0)
            n_grps = float(div_up(tiles_n, g))
            w_mult = 1.0 + (n_grps - 1.0) * w_spill
            score = (w_mult * w_bytes + x_mult * x_bytes) * 1.01 * (1.0 - 1e-4 * gf)
            if score < best_dram:
                best_dram = score
                best = (0, 1) if g <= 1 else (3, g)
    return best

def eval_single_plan(hw: HwProfile, km: KernelMeta, m: int, n: int, k: int,
                     sk_mode: int, sk_splits: int,
                     bw_eff: float, mma_eff: float, fixed_us: float,
                     occ_alpha: float, cta_lat_ns: float) -> float:
    tiles_m = div_up(m, km.bm)
    tiles_n = div_up(n, km.bn)
    base_tiles = tiles_m * tiles_n
    k_tiles = max(1, div_up(k, km.bk))
    occ = max(1, min(16, km.occ))
    wave_slots = max(1, hw.sm_count * occ)

    bw_elem = QTYPE_W_BPE[km.qtype]
    ax_elem = act_bpe(km.act_path, km.qtype, k)
    w_bytes = float(m) * k * bw_elem
    x_bytes = float(n) * k * ax_elem
    y_bytes = float(m) * n * 2.0
    l2_f = float(hw.l2_bytes)

    quant_us = 0.0
    if km.act_path != 0 and not km.fused_quantize:
        q_bytes = float(n) * k * (2.0 + ax_elem)
        q_l2_miss = clamp((q_bytes - 0.45 * l2_f) / (0.45 * l2_f), 0.0, 1.0)
        q_bw = hw.l2_bw_gbps * (1.0 - q_l2_miss) + hw.hbm_bw_gbps * q_l2_miss
        q_cta_floor_us = 1.45 if km.act_path == 2 else 0.95
        quant_us = hw.launch_overhead_us + q_cta_floor_us + (q_bytes / (q_bw * 1e3 * hw.quant_bw_efficiency))

    r_order, r_grp = choose_raster(hw, km, m, n, k)
    row_tile_bytes = float(km.bm) * k * bw_elem
    sm_f = float(max(1, hw.sm_count))

    tok_tile_bytes = float(km.bn) * k * ax_elem
    if r_order in (1, 2): # TokenFast / GroupedRows
        g_rows = float(r_grp) if r_order == 2 else max(1.0, sm_f / max(1.0, float(tiles_n)))
        conc_n = min(float(tiles_n), max(1.0, sm_f / max(1.0, g_rows)))
        wave_l2 = g_rows * row_tile_bytes + conc_n * tok_tile_bytes
        w_spill = clamp((wave_l2 - 0.70 * l2_f) / (0.45 * l2_f), 0.0, 1.0)
        n_waves = max(1.0, float(tiles_n) / conc_n)
        w_read_mult = 1.0 + (n_waves - 1.0) * (0.05 + 0.80 * w_spill)
        x_spill = clamp((x_bytes - 0.60 * l2_f) / (0.45 * l2_f), 0.0, 1.0)
        m_groups = max(1.0, float(tiles_m) / g_rows)
        x_read_mult = 1.0 + (m_groups - 1.0) * (0.008 + 0.75 * x_spill)
    elif r_order == 3: # GroupedTokens
        g_toks = float(max(1, r_grp))
        conc_m = min(float(tiles_m), max(1.0, sm_f / max(1.0, g_toks)))
        wave_l2 = g_toks * tok_tile_bytes + conc_m * row_tile_bytes
        x_spill = clamp((wave_l2 - 0.70 * l2_f) / (0.45 * l2_f), 0.0, 1.0)
        m_waves = max(1.0, float(tiles_m) / conc_m)
        x_read_mult = 1.0 + (m_waves - 1.0) * (0.05 + 0.80 * x_spill)
        w_spill = clamp((w_bytes - 0.60 * l2_f) / (0.45 * l2_f), 0.0, 1.0)
        n_groups = max(1.0, float(tiles_n) / g_toks)
        w_read_mult = 1.0 + (n_groups - 1.0) * (0.008 + 0.75 * w_spill)
    else: # RowFast (grid(tiles_m, tiles_n): token_tile stays L2-shared across concurrent rows; W re-reads when W > L2)
        w_spill = clamp((w_bytes - 0.45 * l2_f) / (0.35 * l2_f), 0.0, 1.0)
        conc_w_rf = min(w_bytes, sm_f * row_tile_bytes)
        x_spill = clamp((tok_tile_bytes + conc_w_rf - 0.70 * l2_f) / (0.45 * l2_f), 0.0, 1.0)
        m_waves_rf = max(1.0, float(tiles_m) / sm_f)
        w_read_mult = 1.0 + float(tiles_n - 1) * (0.02 + 0.96 * w_spill)
        x_read_mult = 1.0 + (m_waves_rf - 1.0) * (0.04 + 0.70 * x_spill)

    # Effective Split-K (including fixed_split_k)
    eff_sk_mode = sk_mode
    eff_splits = sk_splits
    if km.fixed_split_k > 1:
        eff_sk_mode = 1
        eff_splits = km.fixed_split_k
    elif km.internal_tail_split_k and eff_sk_mode == 0 and base_tiles > wave_slots:
        eff_sk_mode = 2

    # Split-K overhead (accounts for L2 contention with resident W+X and K-split TMA pipeline fill/drain)
    active_blocks = float(base_tiles)
    extra_mem_us = 0.0
    reduce_us = 0.0
    red_eff = max(0.10, hw.reduce_bw_efficiency)
    wx_l2_occ = min(w_bytes + x_bytes, 0.85 * l2_f)
    tw_valid = False
    tw_wave_mult = 1.0
    if eff_sk_mode == 1 and eff_splits > 1:
        active_blocks = float(base_tiles * eff_splits)
        partial_bytes = float(m) * n * eff_splits * 4.0
        l2_used = partial_bytes + wx_l2_occ
        l2_miss = clamp((l2_used - 0.72 * l2_f) / (0.35 * l2_f), 0.0, 1.0)
        sk_bw = hw.l2_bw_gbps * (1.0 - l2_miss) + hw.hbm_bw_gbps * l2_miss
        # If partials evict previously L2-resident W/X, charge DRAM re-fetch of evicted working set
        evicted_wx = max(0.0, min(w_bytes + x_bytes, l2_used - 0.90 * l2_f))
        extra_mem_us = (partial_bytes / (sk_bw * 1e3 * red_eff)) + (evicted_wx / (hw.hbm_bw_gbps * 1e3))
        reduce_us = hw.launch_overhead_us + 0.90 + partial_bytes / (sk_bw * 1e3 * red_eff) + y_bytes / (hw.hbm_bw_gbps * 1e3 * red_eff)
    elif eff_sk_mode == 2:
        tail = base_tiles % wave_slots
        if base_tiles > wave_slots and tail > 0 and tail <= wave_slots // 2:
            k_cap = (k_tiles // 2) if k_tiles >= 4 else k_tiles
            avail_parts = min(8, k_cap)
            split_ctas = min(wave_slots, tail * avail_parts) if avail_parts >= 2 else tail
            if split_ctas > tail:
                tw_valid = True
                avg_parts = float(split_ctas) / tail
                tail_elems = float(tail) * km.bm * km.bn
                partial_bytes = tail_elems * avg_parts * 4.0
                l2_used = partial_bytes + wx_l2_occ
                l2_miss = clamp((l2_used - 0.72 * l2_f) / (0.35 * l2_f), 0.0, 1.0)
                sk_bw = hw.l2_bw_gbps * (1.0 - l2_miss) + hw.hbm_bw_gbps * l2_miss
                evicted_wx = max(0.0, min(w_bytes + x_bytes, l2_used - 0.90 * l2_f))
                extra_mem_us = (partial_bytes / (sk_bw * 1e3 * red_eff)) + (evicted_wx / (hw.hbm_bw_gbps * 1e3))
                reduce_us = hw.launch_overhead_us + 0.90 + partial_bytes / (sk_bw * 1e3 * red_eff) + (tail_elems * 2.0) / (hw.hbm_bw_gbps * 1e3 * red_eff)
                full_tiles = base_tiles - tail
                min_parts = max(1, split_ctas // max(1, tail))
                k_per_tail_split = max(1.0, float(k_tiles) / float(min_parts))
                tail_k_frac = (1.0 / float(min_parts)) * (1.0 + 1.2 / k_per_tail_split) * 1.08
                tw_wave_mult = (float(full_tiles) + float(wave_slots) * tail_k_frac) / float(base_tiles)

    # Resident wave factors
    active_i = max(1, int(round(active_blocks)))
    sm_i = max(1, hw.sm_count)
    res_slots = sm_i * occ
    full_rw = active_i // res_slots
    rem_rw = active_i - full_rw * res_slots
    alpha = clamp(occ_alpha, 0.10, 0.98)
    w_full = 1.0 + alpha * float(occ - 1)
    w_rem = 0.0 if rem_rw == 0 else (1.0 + alpha * float(div_up(rem_rw, sm_i) - 1))
    eff_waves = float(full_rw) * w_full + w_rem
    ideal_waves = float(active_i) * (w_full / float(res_slots))
    raw_res_wave = eff_waves / max(1e-9, ideal_waves)

    comp_wave = raw_res_wave
    if km.archetype == "persistent_tma" and eff_sk_mode == 0:
        comp_wave = 1.0 + 0.20 * (raw_res_wave - 1.0)
    elif tw_valid:
        comp_wave = tw_wave_mult

    mem_wave = 1.03
    if tw_valid:
        mem_wave = max(1.03, tw_wave_mult)
    else:
        warp_sat_boost = 1.0 if km.warps >= 8 else math.sqrt(8.0 / float(max(2, km.warps)))
        bw_sat = clamp(sm_f * hw.bw_sat_fraction * warp_sat_boost, 1.0, sm_f)
        equiv_ctas = float(full_rw * res_slots)
        if rem_rw > 0:
            rem_full_layers = rem_rw // sm_i
            rem_tail_sm = rem_rw - rem_full_layers * sm_i
            if rem_full_layers > 0:
                if occ >= 2 and km.warps < 8 and rem_full_layers < occ:
                    layer_eff = 0.90 + 0.10 * float(rem_full_layers) / float(occ)
                else:
                    layer_eff = 1.0
                equiv_ctas += (float(rem_full_layers) * sm_f) / max(0.5, layer_eff)
            if rem_tail_sm > 0:
                tail_frac = float(rem_tail_sm) / sm_f
                sat_ratio = float(rem_tail_sm) / bw_sat
                bw_tail = clamp(sat_ratio ** 0.78, tail_frac, 1.0)
                is_mma_tile = km.archetype in ("tma_mma", "persistent_tma", "cpasync_mma")
                tail_eff = min(bw_tail, 0.75 + 0.25 * tail_frac) if (is_mma_tile and full_rw >= 1) else bw_tail
                equiv_ctas += float(rem_tail_sm) / tail_eff
        mem_wave = equiv_ctas / float(active_i)

    # Roofline latency (including K-split TMA pipeline fill/drain penalty)
    sk_pipe_mult = 1.0
    if eff_sk_mode == 1 and eff_splits > 1:
        k_per_split = max(1.0, float(k_tiles) / float(eff_splits))
        sk_pipe_mult = (1.0 + 0.02 * float(eff_splits - 1)) * (1.0 + 0.75 / k_per_split)
    split_eff = sk_pipe_mult
    # Moderate DRAM write turnaround (~1.15x read bytes)
    hbm_bytes = w_bytes * w_read_mult + x_bytes * x_read_mult + 1.15 * y_bytes
    l2_traffic = w_bytes * float(tiles_n) + x_bytes * float(tiles_m) + 1.15 * y_bytes
    ebw = max(0.05, bw_eff)
    hbm_us = hbm_bytes / (hw.hbm_bw_gbps * 1e3 * ebw)
    l2_us = l2_traffic / (hw.l2_bw_gbps * 1e3 * ebw)
    short_k_mult = 1.0
    if km.archetype in ("tma_mma", "persistent_tma", "cpasync_mma") and k_tiles == 1 and eff_sk_mode == 0:
        short_k_mult = 1.20
    elif km.archetype == "sliced_k" and k <= 512:
        short_k_mult = 1.0 + 0.25 * (512.0 / float(max(64, k)))
    mem_us = max(hbm_us, l2_us) * mem_wave * short_k_mult * (1.0 + 0.35 * (sk_pipe_mult - 1.0)) + extra_mem_us

    flops = 2.0 * float(tiles_m * km.bm) * float(tiles_n * km.bn) * float(k_tiles * km.bk)
    ptf = peak_tflops(hw, km.qtype, km.act_path)
    base_comp_us = flops / (ptf * max(0.002, mma_eff) * 1e6)
    comp_us = base_comp_us * split_eff * comp_wave * short_k_mult

    # 3rd Roofline: pure single-CTA serial K-loop latency lower bound (NOT scaled by full wave count!)
    k_per_cta = (float(k) / float(max(1, eff_splits))) if eff_sk_mode == 1 else float(k)
    cta_lat_us = (k_per_cta * cta_lat_ns * 1e-3) if cta_lat_ns > 0.0 else 0.0

    tma_oob_mult = 1.0
    if km.archetype in ("tma_mma", "persistent_tma"):
        if n < km.bn:
            oob_frac = float(km.bn - n) / float(km.bn)
            severe = max(0.0, oob_frac - 0.50) / 0.50
            tma_oob_mult *= (1.0 + 0.18 * (ax_elem / 2.0) * oob_frac + 0.55 * severe * severe)
        padded_m_i = tiles_m * km.bm
        if padded_m_i > m:
            m_oob_frac = float(padded_m_i - m) / float(padded_m_i)
            tma_oob_mult *= (1.0 + 0.12 * m_oob_frac)
    elif km.archetype == "cpasync_mma":
        padded_m_i = tiles_m * km.bm
        if padded_m_i > m:
            m_oob_frac = float(padded_m_i - m) / float(padded_m_i)
            tma_oob_mult *= (1.35 + 0.30 * m_oob_frac)
    elif km.archetype == "sliced_k" and km.act_path == 0 and bw_elem < 2.0 and tiles_n > 1:
        tma_oob_mult *= (1.0 + min(0.28, 0.07 * float(tiles_n - 1)))

    cta_dispatch_us = ((float(base_tiles) / sm_f) * 0.075) if km.archetype in ("gemv", "simt") else 0.0
    core_us = max(mem_us, comp_us, cta_lat_us, cta_dispatch_us)
    body_us = (core_us + 0.06 * min(mem_us, comp_us)) * tma_oob_mult
    return body_us + reduce_us + quant_us + fixed_us + hw.launch_overhead_us

def huber(r: float, delta: float = 0.06) -> float:
    ar = abs(r)
    return 0.5 * ar * ar if ar <= delta else delta * (ar - 0.5 * delta)

def bounds_for_archetype(arch: str):
    if arch in ("gemv", "simt"):
        return ((0.25, 0.995), (0.005, 0.25), (0.0, 14.0), (0.15, 0.95), (0.0, 12.0))
    return ((0.25, 0.995), (0.15, 0.98), (0.0, 14.0), (0.15, 0.95), (0.0, 12.0))

def fit_single_kernel_stage1(args):
    hw, km, obs = args
    bnds = bounds_for_archetype(km.archetype)
    # Weight each (m, n, k) problem equally: sk=0 gets 0.65 (or 1.0 if alone), sk=1 splits share 0.35
    by_mnk = defaultdict(list)
    for o in obs:
        by_mnk[(o[0], o[1], o[2])].append(o)
    w_obs = []
    bw_elem = QTYPE_W_BPE[km.qtype]
    is_tma = km.archetype in ("tma_mma", "persistent_tma")
    for (m, n, k), lst in by_mnk.items():
        n0 = sum(1 for o in lst if o[3] == 0)
        n1 = len(lst) - n0
        w_bytes = float(m) * float(k) * bw_elem
        if is_tma and n < km.bn // 2:
            # Severe TMA OOB (T < bn/2): do not let OOB stalls distort operating-regime bw/mma
            shape_boost = 0.15
        else:
            # Anchor bw_efficiency to cold-HBM (> 0.5*L2) and mma_efficiency to compute-regime (T >= 256)
            hbm_boost = 1.8 if w_bytes > 0.5 * float(hw.l2_bytes) else 1.0
            comp_boost = 1.8 if n >= 256 else 1.0
            shape_boost = max(hbm_boost, comp_boost)
        for o in lst:
            w = ((0.65 / n0) if n1 > 0 else (1.0 / max(1, n0))) if o[3] == 0 else ((0.35 / n1) if n0 > 0 else (1.0 / max(1, n1)))
            w_obs.append((o, w * shape_boost))
    tot_w = sum(w for _, w in w_obs) or 1.0

    # Initial guess
    init_mma = 0.08 if km.archetype in ("gemv", "simt") else 0.65
    best_p = [0.80, init_mma, 0.8, 0.55, 0.0]

    def loss(p):
        s = 0.0
        for (m, n, k, skm, sks, actual), w in w_obs:
            pred = eval_single_plan(hw, km, m, n, k, skm, sks, p[0], p[1], p[2], p[3], p[4])
            r = math.log(max(pred, 1e-6) / max(actual, 1e-6))
            s += w * huber(r, 0.06)
        # Gentle tie-breaking priors prevent unidentifiable mma_eff / fixed_us
        # from drifting to degenerate ceiling/zero values when L2/HBM dominates.
        mma_anchor = 0.08 if km.archetype in ("gemv", "simt") else 0.50
        return ((s / tot_w)
                + 0.00004 * p[4] * p[4]
                + 1e-4 * (p[1] - mma_anchor) ** 2
                + 1e-5 * (p[2] - 4.0) ** 2)

    # Coarse multi-start over (bw, mma, fixed_us, cta_lat_ns_per_k)
    best_l = loss(best_p)
    bw_grid = (0.55, 0.80, 0.98)
    mma_grid = (0.02, 0.08, 0.20) if km.archetype in ("gemv", "simt") else (0.35, 0.60, 0.85)
    for b in bw_grid:
        for mm in mma_grid:
            for fx in (0.2, 1.5):
                for cl in (0.0, 2.0, 5.0):
                    cand = [b, mm, fx, 0.55, cl]
                    closs = loss(cand)
                    if closs < best_l:
                        best_l, best_p = closs, cand

    # Adaptive coordinate descent
    steps = [0.12, 0.10 if km.archetype not in ("gemv", "simt") else 0.04, 0.6, 0.18, 0.80]
    for _ in range(18):
        improved = False
        for i in range(5):
            lo, hi = bnds[i]
            cur = best_p[i]
            for d in (-steps[i], steps[i]):
                nv = clamp(cur + d, lo, hi)
                if nv == cur:
                    continue
                best_p[i] = nv
                nl = loss(best_p)
                if nl < best_l - 1e-7:
                    best_l = nl
                    cur = nv
                    improved = True
                else:
                    best_p[i] = cur
        if not improved:
            steps = [st * 0.55 for st in steps]
            if max(steps) < 1e-4:
                break
    return (km.kid, tuple(best_p), best_l)

def load_csv(path: Path, desc_flags):
    rows_by_prob = defaultdict(list) # (qtype, N, K, T) -> list of (kid, skm, sks, actual_us, km)
    metas = {}
    with path.open() as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            # Gate and segment epilogues are ranked separately. They do not
            # contribute to the general projection throughput prior.
            if r.get("op", "linear") != "linear" or not r["actual_us"]:
                continue
            act = float(r["actual_us"])
            if act <= 0.0 or not math.isfinite(act):
                continue
            qt = r["qtype"]
            n = int(r["N"])
            k = int(r["K"])
            t = int(r["T"])
            kid = int(r["kernel_id"])
            skm = int(r["sk_mode"])
            sks = int(r["sk_splits"])
            if kid not in metas:
                itsk, fsk, fq, skc, _, _ = desc_flags.get(kid, (False, 1, False, 0, 1, 1))
                arch = r["archetype"]
                ap = int(r["act_path"])
                has_rast = False
                if arch in ("gemv", "simt"):
                    has_rast = False
                elif qt == "BF16":
                    has_rast = True
                elif qt in ("FP8", "FP8_E4M3FN_ROW_BF16", "FP8_BLOCK_FP32", "FP8_BLOCK_BF16", "MXFP8"):
                    has_rast = (arch in ("tma_mma", "persistent_tma") and ap == 1)
                elif qt in ("NVFP4", "NVFP4_MUL"):
                    has_rast = (arch in ("tma_mma", "persistent_tma") and ap == 2)
                elif qt in ("Q8", "Q4"):
                    has_rast = (arch in ("tma_mma", "persistent_tma"))
                elif qt in ("Q5", "Q6"):
                    has_rast = (arch in ("cpasync_mma", "tma_mma", "persistent_tma"))
                metas[kid] = KernelMeta(
                    kid=kid, name=r["name"], qtype=qt, archetype=arch,
                    act_path=ap, bm=int(r["bm"]), bn=int(r["bn"]),
                    bk=int(r["bk"]), occ=int(r["occ"]), warps=int(r["warps"]),
                    internal_tail_split_k=itsk, fixed_split_k=fsk, fused_quantize=fq,
                    split_k_cap=skc, supports_raster=has_rast,
                )
            # Skip illegal/dummy TailWave rows swept by old main.cu (sk_mode=2 without valid wave_slots tail)
            if skm == 2:
                continue
            rows_by_prob[(qt, n, k, t)].append((kid, skm, sks, act))
    return rows_by_prob, metas

def eval_pool_metrics(hw: HwProfile, qt: str, probs_for_qt, metas, params):
    # Pre-group by (N, K) for monotonicity check
    by_shape = defaultdict(list)
    h_or_list = []
    worst_pt = (100.0, "")
    regret_sq = 0.0
    for (n, k, t), entries in probs_for_qt.items():
        # entries: list of (kid, skm, sks, actual_us)
        oracle_us = min(e[3] for e in entries)
        best_est = 1e30
        sel_act = oracle_us
        sel_name = ""
        for (kid, skm, sks, act) in entries:
            if kid not in params:
                continue
            p = params[kid]
            est = eval_single_plan(hw, metas[kid], n, t, k, skm, sks, p[0], p[1], p[2], p[3], p[4])
            if est < best_est:
                best_est = est
                sel_act = act
                sel_name = f"{metas[kid].name}[{skm}/{sks}]"
        hor = 100.0 * oracle_us / max(sel_act, 1e-6)
        h_or_list.append(hor)
        if hor < worst_pt[0]:
            worst_pt = (hor, f"{n}x{k} T={t} sel={sel_name} ({sel_act:.2f} vs {oracle_us:.2f}us)")
        reg = max(0.0, (sel_act - oracle_us) / max(oracle_us, 1e-6))
        regret_sq += reg * reg
        by_shape[(n, k)].append((t, sel_act))

    mono_v = 0
    worst_mono = 1.0
    mono_pen = 0.0
    for (n, k), pts in by_shape.items():
        pts.sort()
        for i in range(1, len(pts)):
            t1, u1 = pts[i - 1]
            t2, u2 = pts[i]
            if u1 > u2 * 1.02 and (u1 - u2) >= 0.4:
                mono_v += 1
                mr = u1 / max(u2, 1e-6)
                if mr > worst_mono:
                    worst_mono = mr
            ex = max(0.0, (u1 - u2) / max(u2, 1e-6) - 0.015)
            mono_pen += ex * ex

    mean_hor = sum(h_or_list) / max(1, len(h_or_list))
    return mean_hor, worst_pt[0], worst_pt[1], mono_v, worst_mono, regret_sq, mono_pen

def stage2_refine_qt(args):
    hw, qt, probs_for_qt, metas, init_params, obs_by_kid = args
    params = {k: list(v) for k, v in init_params.items()}
    active_kids = sorted({e[0] for entries in probs_for_qt.values() for e in entries if e[0] in params})
    # Precompute prediction cache per (prob_key, entry_idx)
    prob_keys = sorted(probs_for_qt.keys())
    by_shape_idx = defaultdict(list)
    for pi, (n, k, t) in enumerate(prob_keys):
        by_shape_idx[(n, k)].append((t, pi))
    for ksh in by_shape_idx:
        by_shape_idx[ksh].sort()

    # Cache predictions: preds[pi][ei]
    preds = []
    kid_to_refs = defaultdict(list)
    oracles = []
    for pi, pkey in enumerate(prob_keys):
        n, k, t = pkey
        entries = probs_for_qt[pkey]
        oracles.append(min(e[3] for e in entries))
        row_p = []
        for ei, (kid, skm, sks, act) in enumerate(entries):
            p = params[kid]
            row_p.append(eval_single_plan(hw, metas[kid], n, t, k, skm, sks, p[0], p[1], p[2], p[3], p[4]))
            kid_to_refs[kid].append((pi, ei, n, k, t, skm, sks, act))
        preds.append(row_p)

    def total_obj():
        reg_s = 0.0
        sel_u = [0.0] * len(prob_keys)
        for pi, pkey in enumerate(prob_keys):
            entries = probs_for_qt[pkey]
            rp = preds[pi]
            best_i = 0
            best_v = rp[0]
            for ei in range(1, len(rp)):
                if rp[ei] < best_v:
                    best_v = rp[ei]
                    best_i = ei
            sa = entries[best_i][3]
            sel_u[pi] = sa
            r = max(0.0, (sa - oracles[pi]) / max(oracles[pi], 1e-6))
            tail = max(0.0, r - 0.05)
            reg_s += r * r + 8.0 * tail * tail
        mono_s = 0.0
        for pts in by_shape_idx.values():
            for i in range(1, len(pts)):
                u1 = sel_u[pts[i - 1][1]]
                u2 = sel_u[pts[i][1]]
                ex = max(0.0, (u1 - u2) / max(u2, 1e-6) - 0.012)
                mono_s += ex * ex
        # Soft Huber anchor to keep parameters physically truthful
        hub_s = 0.0
        cnt = 0
        for pi, pkey in enumerate(prob_keys):
            _n, _k, t_val = pkey
            entries = probs_for_qt[pkey]
            rp = preds[pi]
            for ei, e in enumerate(entries):
                km_e = metas[e[0]]
                hw_e = 0.15 if (km_e.archetype in ("tma_mma", "persistent_tma") and t_val < km_e.bn // 2) else 1.0
                hub_s += hw_e * huber(math.log(max(rp[ei], 1e-6) / max(e[3], 1e-6)), 0.08)
                cnt += hw_e
        # Per-kernel-scaled Huber anchor (not diluted by #active_kids!) keeps non-winning/fallback kernels physically truthful
        return reg_s + 35.0 * mono_s + 0.12 * (hub_s / max(1.0, float(len(prob_keys))))

    cur_obj = total_obj()
    step_scales = [1.0, 0.5, 0.25, 0.12, 0.06]
    base_steps = [0.08, 0.08, 0.45, 0.15, 0.60]

    for sc in step_scales:
        for _pass in range(5):
            any_imp = False
            for kid in active_kids:
                km = metas[kid]
                bnds = bounds_for_archetype(km.archetype)
                refs = kid_to_refs[kid]
                p = params[kid]
                for dim in range(5):
                    st = base_steps[dim] * sc
                    if dim == 1 and km.archetype in ("gemv", "simt"):
                        st *= 0.35
                    lo, hi = bnds[dim]
                    orig = p[dim]
                    for delta in (-st, st):
                        nv = clamp(orig + delta, lo, hi)
                        if abs(nv - orig) < 1e-6:
                            continue
                        p[dim] = nv
                        saved = []
                        for (pi, ei, n, k, t, skm, sks, _act) in refs:
                            saved.append((pi, ei, preds[pi][ei]))
                            preds[pi][ei] = eval_single_plan(hw, km, n, t, k, skm, sks, p[0], p[1], p[2], p[3], p[4])
                        nobj = total_obj()
                        if nobj < cur_obj - 1e-7:
                            cur_obj = nobj
                            orig = nv
                            any_imp = True
                            break
                        else:
                            p[dim] = orig
                            for (pi, ei, ov) in saved:
                                preds[pi][ei] = ov
            if not any_imp:
                break

    return qt, {k: tuple(v) for k, v in params.items()}

def analyze_pareto(csv_5090: Path, csv_spark: Path, desc_flags, desc_rows=None, max_oracle_loss: float = 0.022):
    """Greedy minimum-regret Pareto compaction across BOTH 5090 & Spark (and A16Only!).
    Guarantees every single point on both platforms retains >= 1/(1+max_oracle_loss) of full-pool oracle."""
    desc_rows = desc_rows or {}
    r50, m50 = load_csv(csv_5090, desc_flags)
    rsp, msp = load_csv(csv_spark, desc_flags)
    all_metas = {**m50, **msp}

    by_qt = defaultdict(list)
    for kid, km in sorted(all_metas.items()):
        by_qt[km.qtype].append(km)

    # Build per-qtype problem lists: each problem is (best_per_kid_dict, full_oracle_us)
    # Include BOTH global problems AND A16Only sub-problems so A16Only policy never loses > max_oracle_loss!
    qt_probs = defaultdict(list)
    for plat_rows in (r50, rsp):
        for (qt, n, k, t), entries in plat_rows.items():
            best_g = {}
            best_a16 = {}
            for kid, _skm, _sks, act in entries:
                if kid not in best_g or act < best_g[kid]:
                    best_g[kid] = act
                if all_metas[kid].act_path == 0:
                    if kid not in best_a16 or act < best_a16[kid]:
                        best_a16[kid] = act
            if best_g:
                qt_probs[qt].append((best_g, min(best_g.values())))
            if best_a16 and len(best_a16) < len(best_g):
                qt_probs[qt].append((best_a16, min(best_a16.values())))

    print(f"\n=== GREEDY PARETO COMPACTION across 5090 + Spark ({len(all_metas)} kernels, max_loss<={max_oracle_loss*100:.1f}%) ===")
    dead_ids = []
    for qt, kms in sorted(by_qt.items()):
        probs = qt_probs[qt]
        # Mandatory protected kernels (universal fallbacks, swiglu_pkt sole providers, etc.)
        protected = set()
        for km in kms:
            _, _, _, _, am, ak = desc_flags.get(km.kid, (False, 1, False, 0, 1, 1))
            if (am == 1 and ak == 1) or ("fallback" in km.name.lower()) or ("pred" in km.name.lower()):
                protected.add(km.kid)
        alive = {km.kid for km in kms}
        # Track coverage requirements for swiglu / swiglu_pkt / t_buckets
        def cov_keys(kid):
            km = all_metas[kid]
            dr = desc_rows.get(kid, {})
            keys = []
            if dr.get("swiglu") == "1":
                keys.append(("swiglu", km.act_path, 1 if int(dr.get("max_t", "999999")) <= 4 else 2))
            if dr.get("swiglu_pkt") == "1":
                keys.append(("swiglu_pkt", km.act_path))
            keys.append(("path_t", km.act_path, 1 if int(dr.get("max_t", "999999")) <= 4 else 2))
            return keys

        cov_counts = defaultdict(int)
        for kid in alive:
            for ck in cov_keys(kid):
                cov_counts[ck] += 1

        # Greedy removal: always remove the kernel causing minimum worst-case loss <= max_oracle_loss
        while True:
            best_cand = None
            best_loss = max_oracle_loss + 1e-9
            for kid in sorted(alive):
                if kid in protected:
                    continue
                if any(cov_counts[ck] <= 1 for ck in cov_keys(kid)):
                    continue
                worst_loss = 0.0
                ok = True
                for bmap, orig_or in probs:
                    if kid not in bmap:
                        continue
                    # Find best remaining kernel in alive - {kid}
                    best_rem = 1e30
                    for okid, val in bmap.items():
                        if okid != kid and okid in alive and val < best_rem:
                            best_rem = val
                    if best_rem >= 1e29:
                        ok = False
                        break
                    loss = (best_rem - orig_or) / max(orig_or, 1e-6)
                    if loss > worst_loss:
                        worst_loss = loss
                        if worst_loss > best_loss:
                            ok = False
                            break
                if ok and worst_loss < best_loss:
                    best_loss = worst_loss
                    best_cand = kid
            if best_cand is None:
                break
            alive.remove(best_cand)
            for ck in cov_keys(best_cand):
                cov_counts[ck] -= 1
            dead_ids.append(best_cand)

        print(f"  {qt:15s}: total={len(kms):3d} -> alive={len(alive):3d}  pruned={len(kms)-len(alive):3d}")
    print(f"  TOTAL: {len(all_metas)} -> alive={len(all_metas)-len(dead_ids)}, pruned={len(dead_ids)} (guaranteed <={max_oracle_loss*100:.1f}% oracle loss at every 5090 & Spark point!)")
    return dead_ids

# Spark has distinct short-reduction, sparse-grid and bandwidth-saturated
# regimes. Learn where a single schedule covers a region, with a per-point
# loss budget. The analytical model remains the prior outside the fitted
# domain and for any unsupported schedule or prequantized input.
def cold_features(rows, tokens, k):
    return (tokens, rows, k, rows * k, tokens * k, rows * tokens,
            rows % 128, tokens % 128, k % 256)


def cold_tree(points, limit=0.035):
    # A leaf may combine adjacent problems only when each individual
    # measured plan meets the relative loss budget.
    shapes = sorted(points)
    x = [cold_features(*shape) for shape in shapes]
    losses = []
    for shape in shapes:
        costs = points[shape]
        optimum = min(costs.values())
        losses.append({plan: value / optimum - 1 for plan, value in costs.items()})
    nodes = []

    def fit(indices):
        pos = len(nodes)
        nodes.append(None)
        choices = sorted({plan for i in indices for plan, loss in losses[i].items() if loss <= limit})
        valid = [plan for plan in choices if all(losses[i].get(plan, 1) <= limit for i in indices)]
        if valid:
            plan = min(valid, key=lambda p: (sum(losses[i][p] for i in indices), p))
            nodes[pos] = (None, *plan)
            return pos

        # Prefix and suffix costs allow every threshold on each feature
        # to be tested in linear time per schedule. Cap the loss during
        # partitioning so unsupported plans do not dominate all other errors.
        penalties = {}
        for i in indices:
            row = []
            for plan in choices:
                loss = min(0.75, losses[i].get(plan, 1))
                row.append(loss + max(0, loss - limit) + 0.02 * (loss > limit))
            penalties[i] = row

        def prefix(order):
            total = [0.0] * len(choices)
            peak = total.copy()
            result = []
            for i in order:
                for j, cost in enumerate(penalties[i]):
                    total[j] += cost
                    if cost > peak[j]:
                        peak[j] = cost
                result.append(min(a + b for a, b in zip(total, peak)))
            return result

        best = math.inf
        for column in range(len(x[0])):
            order = sorted(indices, key=lambda i: x[i][column])
            if x[order[0]][column] == x[order[-1]][column]:
                continue
            left, right = prefix(order), prefix(reversed(order))
            for j in range(1, len(order)):
                low, high = x[order[j - 1]][column], x[order[j]][column]
                if low == high:
                    continue
                score = left[j - 1] + right[-j - 1]
                if score < best:
                    best = score
                    split = column, (low + high) // 2, order, j
        column, cut, order, j = split
        nodes[pos] = (column, cut, fit(order[:j]), fit(order[j:]))
        return pos

    fit(range(len(shapes)))
    return nodes


def bound_sliced_passes(nodes, points, widths):
    """Keep a short sliced reduction from adding another complete weight pass."""
    # The usual feature splits also partition on N*T and K*T. A smaller N
    # can therefore reach a leaf with too few token columns. For each column
    # interval, choose a one-pass alternative by worst relative measured cost
    # across all calibration geometries. Wider inputs keep their fitted rank.
    alternatives = []
    previous = 0
    for width in sorted(set(widths.values())):
        samples = [costs for (_, t, _), costs in points.items() if previous < t <= width]
        previous = width
        if not samples:
            continue
        choices = [p for p, cap in widths.items() if cap >= width and
                   all(p in sample for sample in samples)]
        if choices:
            best = [min(costs.values()) for costs in samples]

            def loss(plan):
                return max(costs[plan] / optimum for costs, optimum in zip(samples, best)), plan

            alternatives.append((width, min(choices, key=loss)))

    def visit(i, lo, hi):
        feature, value, left, right = nodes[i]
        if feature is not None:
            visit(left, lo, min(hi, value) if feature == 0 else hi)
            visit(right, max(lo, value + 1) if feature == 0 else lo, hi)
            return
        capacity = widths.get((value, left, right))
        if capacity is None or hi <= capacity:
            return
        wider = [(cap, plan) for cap, plan in alternatives if cap > capacity and cap >= lo]
        if not wider:
            return
        leaf = nodes[i]
        if lo <= capacity:
            nodes[i] = (0, capacity, len(nodes), len(nodes) + 1)
            i = len(nodes) + 1
            nodes.extend([leaf, leaf])
        for cap, plan in wider:
            if cap >= hi:
                nodes[i] = (None, *plan)
                break
            nodes[i] = (0, cap, len(nodes), len(nodes) + 1)
            i = len(nodes) + 1
            nodes.extend([(None, *plan), leaf])

    visit(0, 1, max(t for _, t, _ in points))


def spark_schedule_tables(path, prune_set, refine_path=None):
    families = defaultdict(lambda: defaultdict(dict))
    sliced_widths = defaultdict(dict)

    def add(source, refine):
        for r in csv.DictReader(source):
            protocol = tuple(r.get(k) for k in ('protocol', 'timing', 'calls'))
            if protocol != ('ColdPerCall', 'GraphBody', '1') or int(r['flush_mib']) < 256:
                raise ValueError('Spark fitting requires cold graph body samples and a 256 MiB or larger flush')
            if int(r['kernel_id']) in prune_set:
                continue
            value = float(r['actual_us'])
            if not math.isfinite(value) or value <= 0:
                raise ValueError('invalid Spark candidate timing')
            shape = tuple(int(r[c]) for c in ('N', 'T', 'K'))
            plan = tuple(int(r[c]) for c in ('kernel_id', 'sk_mode', 'sk_splits'))
            if plan[1] == 2:
                plan = plan[0], plan[1], int(r['split_ctas'])
            op = r.get('op', 'linear')
            if op not in ('linear', 'split', 'swiglu'):
                raise ValueError(f'unsupported projection kind {op}')
            # A sparse gate or split sweep can cover a narrow decode case
            # and a very wide prefill case. Avoid transferring the latter's
            # epilogue plan to intervening, unmeasured geometries.
            band = (shape[0].bit_length(), shape[2].bit_length()) if op != 'linear' else ()
            if refine:
                if op != 'linear':
                    raise ValueError('local schedule refinement requires plain projection sweeps')
                band = (shape[0], shape[2])
            family = r['qtype'], int(r['policy']), op, band
            if r['qtype'] == 'Q8' and op == 'linear' and r['archetype'] == 'sliced_k':
                sliced_widths[family][plan] = int(r['bn'])
            row = families[family][shape]
            if plan in row:
                raise ValueError(f'duplicate schedule {shape} {plan}')
            row[plan] = value

    with path.open() as source:
        add(source, False)
    if refine_path:
        with refine_path.open() as source:
            add(source, True)
    qtypes = dict(BF16='BF16', Q4='Q4_G64_FP16', Q5='Q5_G64_FP16', Q6='Q6_G64_FP16',
                  Q8='Q8_G32_FP16', FP8='FP8_E4M3FN_ROW_BF16', MXFP8='MXFP8',
                  FP8_BLOCK_FP32='FP8_E4M3FN_BLOCK128X128_FP32',
                  FP8_BLOCK_BF16='FP8_E4M3FN_BLOCK128X128_BF16',
                  NVFP4='NVFP4', NVFP4_MUL='NVFP4_MUL')
    lines = ['// Per-format cold schedules. Each branch tests one of the physical dimensions',
             '// in cold_features. A leaf contains a descriptor ID, split mode and partition count.']
    tables = []
    # Try the measured refinement intervals first. The original tree still
    # covers other shapes and token ranges without moving their split points.
    ordered = sorted(families.items(), key=lambda item: (*item[0][:3], not item[0][3], item[0][3]))
    for (qtype, policy, op, band), points in ordered:
        # Direct epilogue measurements cover a smaller range. Keep those
        # local transitions instead of merging them with adjacent tiles.
        nodes = cold_tree(points, 0.01 if band else 0.035)
        kind = {'linear': 'Linear', 'split': 'Split', 'swiglu': 'SwiGlu'}[op]
        widths = sliced_widths.get((qtype, policy, op, band))
        if widths:
            bound_sliced_passes(nodes, points, widths)
        tag = f'k{qtype}_{policy}'
        if band:
            tag += f'_{kind}_{band[0]}_{band[1]}'
        lines.append(f'inline constexpr ColdNode {tag}[] = {{')
        for feature, a, b, c in nodes:
            if feature is None:
                lines.append(f'    leaf({a}, {b}, {c}),')
            else:
                lines.append(f'    branch({feature}, {a}, {b}, {c}),')
        lines.append('};')
        extent = list(zip(*points))
        bounds = ', '.join(f'{min(d)}, {max(d)}' for d in extent)
        pol = ('A16Only', 'AllowA8', 'AllowA4')[policy]
        tables.append(f'    {{QType::{qtypes[qtype]}, ActivationPolicy::{pol}, {bounds}, {tag}, common::ProjectionKind::{kind}}},')
        print(f'{qtype}/{pol}/{op} {len(points)} points, {len(nodes)} cold scheduling nodes')
    return '\n'.join(lines + ['inline constexpr ColdTable kColdTables[] = {', *tables, '};'])


def emit_pools_h(out_path: Path, old_pools_path: Path, fitted_params, metas, keep_ids=None,
                 cold_tables=None):
    """Update pools.h preserving existing comments/entries for any unmeasured fallback kernels."""
    old_txt = old_pools_path.read_text() if cold_tables is None else ""
    # Parse existing entries
    existing = {}
    order = []
    for m in re.finditer(
        r'\{(\d+)U,\s*([0-9.]+),\s*([0-9.]+),\s*([0-9.]+),\s*(\d+),\s*([0-9.]+)(?:,\s*([0-9.]+))?\},\s*//\s*(.*)',
        old_txt,
    ):
        kid = int(m.group(1))
        existing[kid] = (
            float(m.group(2)), float(m.group(3)), float(m.group(4)),
            int(m.group(5)), float(m.group(6)),
            float(m.group(7)) if m.group(7) else 0.0,
            m.group(8).strip(),
        )
        order.append(kid)

    # Add any new measured IDs not yet in pools.h
    for kid in sorted(fitted_params.keys()):
        if kid not in existing:
            km = metas[kid]
            existing[kid] = (0.80, 0.65, 0.5, km.occ, 0.55, 0.0, f"{km.qtype} {km.name}")
            order.append(kid)

    lines = []
    lines.append("#pragma once\n")
    lines.append('#include "shared/sm12x/linear/core/cost_model.h"\n')
    lines.append("#include <array>\n#include <cstdint>\n#include <span>\n#include <vector>\n")
    lines.append("namespace ninfer::ops::target_linear {\n")
    lines.append("""struct KernelCalibration {
    std::uint32_t id;
    double bw_efficiency;
    double mma_efficiency;
    double fixed_us;
    std::int32_t residency;
    double occ_overlap_alpha;
    double cta_lat_ns_per_k = 0.0;
};

inline constexpr std::array kCalibrations = std::to_array<KernelCalibration>({""")

    for kid in order:
        if keep_ids is not None and kid not in keep_ids:
            continue
        if kid in fitted_params:
            bw, mma, fx, al, cl = fitted_params[kid]
            occ = metas[kid].occ
            comment = existing[kid][6]
            lines.append(f"    {{{kid}U, {bw:.4f}, {mma:.4f}, {fx:.3f}, {occ}, {al:.3f}, {cl:.4f}}}, // {comment}")
        else:
            bw, mma, fx, occ, al, cl, comment = existing[kid]
            # Clamp any legacy unmeasured fallback into physical bounds
            bw = clamp(bw, 0.25, 1.03)
            mma = clamp(mma, 0.005, 0.98)
            fx = clamp(fx, 0.0, 6.0)
            al = clamp(al, 0.15, 0.95)
            cl = clamp(cl, 0.0, 2.0)
            lines.append(f"    {{{kid}U, {bw:.4f}, {mma:.4f}, {fx:.3f}, {occ}, {al:.3f}, {cl:.4f}}}, // {comment}")

    lines.append("""});

template <std::uint32_t Tag, class PostFn>
inline std::span<const sm12x::KernelDescriptor>
calibrated_pool(std::span<const sm12x::KernelDescriptor> base, PostFn&& post) {
    static const std::vector<sm12x::KernelDescriptor> kPool = [&]() {
        std::vector<sm12x::KernelDescriptor> out(base.begin(), base.end());
        for (auto& d : out) {
            for (const auto& c : kCalibrations) {
                if (d.id == c.id) {
                    d.bw_efficiency     = c.bw_efficiency;
                    d.mma_efficiency    = c.mma_efficiency;
                    d.fixed_us          = c.fixed_us;
                    d.min_blocks_per_sm = c.residency;
                    d.occ_overlap_alpha = c.occ_overlap_alpha;
                    d.cta_lat_ns_per_k  = c.cta_lat_ns_per_k;
                    break;
                }
            }
        }
        post(std::span<sm12x::KernelDescriptor>(out));
        return out;
    }();
    return kPool;
}

template <std::uint32_t Tag>
inline std::span<const sm12x::KernelDescriptor>
calibrated_pool(std::span<const sm12x::KernelDescriptor> base) {
    return calibrated_pool<Tag>(base, [](std::span<sm12x::KernelDescriptor>) {});
}

} // namespace ninfer::ops::target_linear
""")
    if cold_tables is not None:
        lines.insert(2, '#include "cost_model.h"')
        lines.insert(5, cold_tables)
        lines.insert(6, """inline sm12x::SchedulePreference rank_cold(const sm12x::ProblemDesc& p) noexcept {
    return cold_schedule(kColdTables, p);
}
""")
    out_path.write_text("\n".join(lines))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--target", choices=("rtx5090", "spark"), required=True)
    ap.add_argument("--cal-csv", required=True)
    ap.add_argument("--refine-csv", type=Path,
                    help="Spark cold sweeps for locally remeasured plain projection intervals")
    ap.add_argument("--other-csv", default="")
    ap.add_argument("--descriptors-csv", default="")
    ap.add_argument("--emit-prune-ids", default="")
    ap.add_argument("--write-pools", default="")
    ap.add_argument("--prune-ids-file", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = ap.parse_args()

    repo = Path(args.repo)
    hw = HW_PROFILES[args.target]
    desc_flags = {}
    desc_rows = {}
    if args.descriptors_csv and Path(args.descriptors_csv).exists():
        with Path(args.descriptors_csv).open() as df:
            for r in csv.DictReader(df):
                kid = int(r["kernel_id"])
                desc_flags[kid] = (
                    r["internal_tw"] == "1",
                    int(r["fixed_sk"]),
                    r["fused_q"] == "1",
                    int(r["sk_cap"]),
                    int(r["align_m"]),
                    int(r["align_k"]),
                )
                desc_rows[kid] = r
        print(f"Loaded {len(desc_flags)} compiler-exact descriptor flags from {args.descriptors_csv}; target={args.target}", flush=True)
    else:
        desc_flags = parse_descriptor_flags(repo)
        print(f"Loaded {len(desc_flags)} C++ descriptor flags; target={args.target}", flush=True)

    rows_by_prob, metas = load_csv(Path(args.cal_csv), desc_flags)
    if args.refine_csv:
        if args.target != 'spark':
            ap.error('--refine-csv is only available for Spark')
        updated, local_metas = load_csv(args.refine_csv, desc_flags)
        rows_by_prob.update(updated)
        metas.update(local_metas)
    print(f"Loaded {len(rows_by_prob)} calibration (qtype,N,K,T) points across {len(metas)} kernels", flush=True)

    prune_set = set()
    if args.prune_ids_file and Path(args.prune_ids_file).exists():
        for ln in Path(args.prune_ids_file).read_text().splitlines():
            ln = ln.strip()
            if ln and ln.isdigit():
                prune_set.add(int(ln))
        print(f"Excluding {len(prune_set)} pruned kernel IDs from fitting", flush=True)
        for pkey in list(rows_by_prob.keys()):
            kept = [e for e in rows_by_prob[pkey] if e[0] not in prune_set]
            if kept:
                rows_by_prob[pkey] = kept

    if args.other_csv:
        dead_ids = analyze_pareto(Path(args.cal_csv) if args.target == "rtx5090" else Path(args.other_csv),
                                  Path(args.other_csv) if args.target == "rtx5090" else Path(args.cal_csv),
                                  desc_flags, desc_rows=desc_rows)
        if args.emit_prune_ids:
            Path(args.emit_prune_ids).write_text("\n".join(str(x) for x in sorted(dead_ids)) + ("\n" if dead_ids else ""))
            print(f"Wrote {len(dead_ids)} safe-to-prune kernel IDs -> {args.emit_prune_ids}", flush=True)

    # Group observations per kernel for Stage 1
    obs_by_kid = defaultdict(list)
    probs_by_qt = defaultdict(dict)
    for (qt, n, k, t), entries in rows_by_prob.items():
        if args.target == 'spark':
            # Only mandatory reads constrain a single cold call. A fast
            # allocation can skew absolute rates even if all variants use
            # identical storage, so keep only its relative plan ranking.
            compulsory = n * k * QTYPE_W_BPE[qt] + 2 * t * k
            if any(compulsory > us * hw.hbm_bw_gbps * 1e3 for _, _, _, us in entries):
                print(f'Rank only (above sustained read) {qt} N={n} K={k} T={t}')
                continue
        probs_by_qt[qt][(n, k, t)] = entries
        for (kid, skm, sks, act) in entries:
            obs_by_kid[kid].append((n, t, k, skm, sks, act))

    t0 = time.time()
    s1_tasks = [(hw, metas[kid], obs) for kid, obs in sorted(obs_by_kid.items()) if kid not in prune_set]
    s1_params = {}
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for kid, p, l in ex.map(fit_single_kernel_stage1, s1_tasks):
            s1_params[kid] = p
    print(f"Stage-1 Huber fit done for {len(s1_params)} kernels in {time.time()-t0:.1f}s", flush=True)

    if args.target == "spark":
        # Refit the prior from scratch and partition the *measured* schedule
        # rankings, keeping A16 and A8 permission sets independent.
        tables = spark_schedule_tables(Path(args.cal_csv), prune_set, args.refine_csv)
        if args.write_pools:
            emit_pools_h(Path(args.write_pools), None, s1_params, metas, cold_tables=tables)
        return

    # Stage 2 per QType in parallel
    t1 = time.time()
    s2_tasks = []
    for qt, pdict in sorted(probs_by_qt.items()):
        qt_init = {kid: p for kid, p in s1_params.items() if metas[kid].qtype == qt}
        s2_tasks.append((hw, qt, pdict, metas, qt_init, obs_by_kid))

    final_params = dict(s1_params)
    with ProcessPoolExecutor(max_workers=min(args.jobs, max(1, len(s2_tasks)))) as ex:
        for qt, qp in ex.map(stage2_refine_qt, s2_tasks):
            final_params.update(qp)
    print(f"Stage-2 Regret+Mono refinement done in {time.time()-t1:.1f}s", flush=True)

    # Report per-QType calibration metrics
    print(f"\n=== FITTED CALIBRATION SUMMARY ({args.target}) ===")
    print(f"{'QType':16s} {'Mean H/Or':>10s} {'Min H/Or':>10s} {'MonoV':>6s} {'WorstMono':>10s}  Worst Point")
    all_means = []
    all_mins = []
    tot_mono = 0
    for qt, pdict in sorted(probs_by_qt.items()):
        mh, minh, wpt, mv, wm, _, _ = eval_pool_metrics(hw, qt, pdict, metas, final_params)
        all_means.append(mh)
        all_mins.append(minh)
        tot_mono += mv
        print(f"{qt:16s} {mh:9.2f}% {minh:9.2f}% {mv:6d} {wm:9.2f}x  {wpt}")
    print(f"OVERALL: Mean={sum(all_means)/max(1,len(all_means)):.2f}% Min={min(all_mins) if all_mins else 0:.2f}% MonoViolations={tot_mono}")

    # Boundary audit
    clamped_bw = sum(1 for p in final_params.values() if p[0] >= 1.029)
    clamped_mma = sum(1 for p in final_params.values() if p[1] >= 0.979)
    clamped_fx = sum(1 for p in final_params.values() if p[2] >= 5.99)
    print(f"Boundary audit: bw>=1.03: {clamped_bw}/{len(final_params)}, mma>=0.98: {clamped_mma}/{len(final_params)}, fixed>=6.0: {clamped_fx}/{len(final_params)}")

    if args.write_pools:
        old_p = repo / f"src/ops/targets/{args.target}/linear/pools.h"
        keep_ids = None
        if prune_set:
            keep_ids = set(metas.keys()) - prune_set
            # Also keep unmeasured fallback IDs not in prune_set
            for m in re.finditer(r'\{(\d+)U,', old_p.read_text()):
                kid = int(m.group(1))
                if kid not in prune_set:
                    keep_ids.add(kid)
        emit_pools_h(Path(args.write_pools), old_p, final_params, metas, keep_ids=keep_ids)
        print(f"Wrote calibrated pools -> {args.write_pools}", flush=True)

if __name__ == "__main__":
    main()
