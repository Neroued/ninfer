#!/usr/bin/env python3
"""Generate expanded, non-overlapping linear calibration and blind manifests.

Each row describes one invocation. SKU-specific probes are generated for both
members of a family. The fold belongs to the geometry across all formats and
contexts, even when a shape can be generated on both machines.
"""
import argparse
import csv
import math
from pathlib import Path

SUITES = Path(__file__).resolve().parents[2] / 'bench/ops/linear/suites'
# SM/CU, L2 MiB, nominal FLOP/byte for BF16, FP8 and FP4.
# ivcore30 values are sampling priors at 4096 BF16 FLOP/CU/clk, not fit inputs.
CHIPS = {
    '5090': (170, 96, 134.5, 538, 2*302/(9/16)),
    'spark': (48, 24, 468.5, 930, 1856),
    'oam': (20, 16, 20 * 1.5 * 4096 / 1540, 20 * 1.5 * 8192 / 1540, 0),
    'pcie': (18, 16, 18 * 1.1 * 4096 / 1540, 18 * 1.1 * 8192 / 1540, 0),
}
SKUS = {'sm12x': ('5090', 'spark'), 'ivcore30': ('oam', 'pcie')}
# QType, layout, bytes per weight, primary activation, K alignment.
FORMATS = {
    'bf16': (4, 1, 2, 'a16', 8),
    'fp8_row': (8, 3, 1, 'a8', 128),
    'fp8_block': (14, 6, 1 + 4/16384, 'a8', 128),
    'fp8_block_bf16': (10, 6, 1 + 2/16384, 'a8', 128),
    'mxfp8': (13, 9, 1 + 1/32, 'a8', 128),
    'nvfp4': (7, 2, 9/16, 'a4', 128),
    'nvfp4_mul': (12, 2, 9/16, 'a4', 128),
    'q4': (0, 0, 17/32, 'a16', 64),
    'q5': (1, 0, 21/32, 'a16', 64),
    'q6': (2, 0, 25/32, 'a16', 64),
    'q8': (3, 0, 17/16, 'a16', 32),
    'int4_row': (18, 3, 0.5, 'a8', 32),
    'fp4_g256': (15, 9, 0.5 + 4/256, 'a8', 256),
}
ALIASES = {'fp8': 'fp8_row', 'fp8_block_fp32': 'fp8_block'}
TOKENS = (*range(1, 10), 12, 15, 16, 17, 24, 31, 32, 33, 40, 48, 49, 63,
          64, 65, 96, 127, 128, 129, 192, 256, 384, 512, 1024, 2048, 4096)


def rho(sku, policy):
    return CHIPS[sku][{'a16': 2, 'a8': 3, 'a4': 4}[policy]]


def knee(sku, dtype, policy):
    return rho(sku, policy) * FORMATS[dtype][2] / 2


def regime(sku, dtype, policy, n, k, t, *, packets=False):
    sm, l2, *_ = CHIPS[sku]
    star = knee(sku, dtype, policy)
    # Streaming BF16 inputs for end-to-end samples, packed bytes for bare GEMM.
    x_bytes = {'a16': 2, 'a8': 1, 'a4': 9/16}[policy] if packets else 2
    ai_limit = 2*n*k / (k*x_bytes + 2*n)
    tiles = math.ceil(n/128) * math.ceil(t/64)
    if t <= 0.1*star and n*k*FORMATS[dtype][2] > 0.8*l2*2**20:
        return 'bandwidth'
    if ai_limit > rho(sku, policy) and t >= 2*star and tiles >= sm:
        return 'compute'
    if k >= 4096 and tiles < sm:
        return 'serial'
    return 'waves'


def production(paths):
    keys = set()
    for path in paths:
        with path.open() as f:
            for row in csv.reader(line for line in f if not line.startswith('#')):
                if not row or row[0] == 'label':
                    continue
                dtype = ALIASES.get(row[1].lower(), row[1].lower())
                qt, layout = FORMATS[dtype][:2]
                for t in row[5].split(','):
                    keys.add((qt, layout, row[2].lower(), int(row[3]), int(row[4]), int(t)))
    if not keys:
        raise ValueError('empty production matrix')
    return keys


def geometries(sku, dtype):
    sm, l2, *_ = CHIPS[sku]
    b = FORMATS[dtype][2]
    # Representative bm128/bn64, occupancy 1 and 2, at T <= 64.
    for occ in (1, 2):
        for ratio in (0.25, 1, 1.2, 4):
            yield round(sm * occ * ratio) * 128, 3072, 'waves'
    for ratio in (0.2, 0.7, 0.95, 1.1, 1.5, 3.5):
        yield max(1, round(l2 * 2**20 * ratio / b / 4096 / 128)) * 128, 4096, 'l2'
    for k in (128, 256, 320, 512, 5376, 14336, 24576):
        yield 8192, k, 'depth'
    for n in (128, 256, 384, 32768, 131072, 248320):
        yield n, 16384 if n < 512 else 1536, 'aspect'
    for n, k in ((640, 18944), (10112, 3328), (22912, 5632), (32000, 4608)):
        yield n, k, 'validation'
    for n, k in ((896, 17664), (7296, 6912), (26752, 4864), (37888, 2816)):
        yield n, k, 'blind'


def generate(arch, prod):
    seen = {}
    keys = {f: set() for f in ('Train', 'Val', 'Held-Out')}
    held = set()
    prod_geom = {(n, k) for _, _, _, n, k, _ in prod}
    for sku in SKUS[arch]:
        for dtype, (qt, layout, _, primary, align) in FORMATS.items():
            if (arch == 'sm12x' and qt in (15, 18)) or (
                    arch == 'ivcore30' and qt not in (4, 8, 10, 14, 15, 18)):
                continue
            contexts = [('a16', 0)]
            if primary != 'a16':
                contexts.extend([(primary, 0), (primary, 1)])
            for n, k, axis in geometries(sku, dtype):
                if k % align or (axis == 'blind' and (n, k) in prod_geom):
                    continue
                fold = {'validation': 'Val', 'blind': 'Held-Out'}.get(axis, 'Train')
                assert seen.setdefault((n, k), fold) == fold
                for policy, pq in contexts:
                    star = knee(sku, dtype, policy)
                    ts = sorted(set(TOKENS).union(max(1, round(star*x)) for x in
                                                 (0.1, 0.25, 0.5, 1, 1.5, 2, 3)))
                    for t in ts:
                        key = (qt, layout, policy, n, k, t)
                        if key in prod:
                            continue
                        reg = regime(sku, dtype, policy, n, k, t, packets=pq)
                        ops = ['linear']
                        if not pq and axis in ('aspect', 'validation', 'blind') and t in (1, 32, 128, 512):
                            if 2048 <= n <= 65536:
                                ops.append('swiglu')
                            if n >= 16384:
                                ops.append('candidates')
                        for op in ops:
                            ident = (sku, key, pq, op)
                            if ident in held:
                                continue
                            held.add(ident)
                            keys[fold].add(key)
                            yield (sku, fold, axis, reg, dtype, layout, policy, n, k, t, pq, op)
    train, val, blind = keys.values()
    assert train and val and blind and train.isdisjoint(val)
    assert (train | val).isdisjoint(blind)
    assert (train | val | blind).isdisjoint(prod)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arch', choices=SKUS, default='sm12x')
    ap.add_argument('--production', type=Path, nargs='+')
    ap.add_argument('--output', type=Path)
    ap.add_argument('--self-check', action='store_true')
    args = ap.parse_args()
    if not args.output and not args.self_check:
        ap.error('specify --output DIR or --self-check')
    paths = args.production or sorted(p for p in SUITES.glob('*.csv') if 'calibration' not in p.name)
    prod = production(paths)
    rows = list(generate(args.arch, prod))
    if args.self_check:
        for sku, expected in [('5090', [134.5, 269, 302]), ('spark', [468.5, 465, 522])]:
            for d, ref in zip(('bf16', 'fp8_row', 'nvfp4'), expected):
                assert knee(sku, d, FORMATS[d][3]) == ref
            assert regime(sku, 'bf16', 'a16', 8192, 128, 4096) != 'compute'
        for sku in SKUS[args.arch]:
            assert {r[3] for r in rows if r[0] == sku} == {'bandwidth', 'serial', 'compute', 'waves'}
        print(args.arch, len(rows), 'expanded samples,', len(prod), 'production keys, disjoint')
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for fold in ('Train', 'Val', 'Held-Out'):
            with (args.output / (fold + '.csv')).open('w') as f:
                out = csv.writer(f)
                out.writerow('sku fold axis regime qtype layout policy N K T prequantized op'.split())
                out.writerows(r for r in rows if r[1] == fold)


if __name__ == '__main__':
    main()
