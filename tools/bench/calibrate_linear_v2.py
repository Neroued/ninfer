#!/usr/bin/env python3
"""Calibrate a dtype from cold --sweep-pool --dump-candidates CSV files.

Example: calibrate_linear_v2.py --lib build/libninfer_linear_cost.so
  --profile 5090=probe.json --samples 5090=bf16.csv --manifest suites
  --emit-header generated --report diagnostics.json

Use repeated --profile/--samples for joint OAM/PCIe fits. Profiles are the
Step 0 JSON objects. Optional CSV fields baseline_us and retained specify the
external baseline and the final pool membership for pointwise attribution.
Only Train/Val manifests are read. Held-Out is deliberately inaccessible.
"""
import argparse
import csv
import ctypes as ct
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from gen_linear_suites import ALIASES, FORMATS, SKUS, regime

# Read the fixed-width POD declarations directly so layout changes cannot
# silently de-synchronize the Python binding from the checked-in header.
def bindings():
    header = (Path(__file__).resolve().parents[2] / 'src/ops/common/linear/cost_capi.h').read_text()
    header = re.sub(r'/\*.*?\*/', '', header, flags=re.S)
    types = dict(int32_t=ct.c_int32, uint32_t=ct.c_uint32, uint64_t=ct.c_uint64, double=ct.c_double)
    for body, name in re.findall(r'typedef struct\s*{([^}]+)}\s*(\w+);', header):
        fields = []
        for decl in body.strip().rstrip(';').split(';'):
            base, rest = decl.strip().split(None, 1)
            for field in rest.split(','):
                f, size = re.fullmatch(r'(\w+)(?:\[(\d+)\])?', field.strip()).groups()
                fields.append((f, types[base] * int(size) if size else types[base]))
        types[name] = type(name, (ct.Structure,), {'_fields_': fields})
    return types


TYPES = bindings()
Sample = TYPES['NinferCostSample']
Calib = TYPES['NinferCostCalib']
PARAMS = [field for field, typ in Calib._fields_ if typ == ct.c_double]
PRIOR = [0.85, 0.7, 0.7, 0.55, 0., 0.8]
LIMIT = [1., 1., 1., 1., math.inf, math.inf]
ISOLATE = [('bandwidth', [0]), ('compute', [1, 2]), ('serial', [4, 5]), ('waves', [3])]


def library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    lib.ninfer_cost_eval_plan.argtypes = [ct.POINTER(Sample), ct.POINTER(ct.c_double)]
    lib.ninfer_cost_batch_eval.argtypes = [ct.POINTER(Sample), ct.c_uint32, ct.POINTER(ct.c_double)]
    return lib


def fill(obj, data):
    for name, typ in obj._fields_:
        if name not in data:
            continue
        value = data[name]
        if issubclass(typ, ct.Structure):
            fill(getattr(obj, name), value)
        elif issubclass(typ, ct.Array):
            for i, (frac, bw) in enumerate(value):
                getattr(obj, name)[2*i:2*i+2] = (frac, bw)
        else:
            setattr(obj, name, float(value) if typ == ct.c_double else int(value))


def sample(sku, hw, row):
    if row['protocol'] != 'ColdPerCall' or row['timing'] != 'GraphBody' or int(row['calls']) != 1:
        raise ValueError('expected cold single-call GraphBody measurement')
    if int(row['flush_mib']) * 2**20 < max(256 << 20, 3*hw['l2_bytes']):
        raise ValueError('insufficient eviction')
    s = Sample()
    fill(s.hw, hw)
    s.hw.version, s.hw.arch = 1, 1 if sku in SKUS['sm12x'] else 2
    s.hw.bw_sat_points = len(hw.get('bw_sat_curve', []))
    s.hw.bw_sat_wide_points = len(hw.get('bw_sat_curve_wide', []))
    live = float(row['clock_mhz']) / 1000
    if live <= 0 or s.hw.sm_clock_ghz <= 0:
        raise ValueError('missing loaded clock')
    scale = live / s.hw.sm_clock_ghz
    for f in ('bf16_tflops', 'fp8_tflops', 'fp4_tflops', 'mxfp8_tflops', 'int8_tflops', 'l2_bw_gbps'):
        reference = hw.get(f.replace('_tflops', '_sm_clock_ghz'), hw['sm_clock_ghz']) if f.endswith('_tflops') else hw['sm_clock_ghz']
        if f == 'mxfp8_tflops':
            reference = hw.get('fp8_sm_clock_ghz', reference)
        setattr(s.hw, f, getattr(s.hw, f)*live/reference)
    s.hw.sm_clock_ghz = live
    dtype = canonical(row['qtype'])
    qt, layout = FORMATS[dtype][:2]
    fill(s.problem, dict(row, qtype=qt, layout=layout, m=row['N'], n=row['T'], k=row['K'],
                         workspace_limit=2**64-1))
    fill(s.kernel, dict(row, id=row['kernel_id'], real_occ=row['occ'], warps_per_cta=row['warps']))
    s.kernel.deq_telements_per_s = hw.get('deq_telements_per_s', {}).get(dtype, 0)*scale
    aux = hw['aux']
    quant = 'quantize_' + dtype
    if dtype.startswith('nvfp4'):
        quant = 'quantize_nvfp4_' + {1: 'rm', 2: 't128', 3: 't256'}.get(s.kernel.scale_layout, 'rm')
    if dtype.startswith('fp8_block'):
        quant = 'quantize_fp8_block'
    if dtype == 'int4_row':
        quant = 'quantize_int4_row_i8'
    if dtype == 'fp4_g256':
        quant = 'quantize_fp4_g256_e4'
    if s.kernel.act_path:
        fill(s.kernel.quantize, aux[quant])
    fill(s.kernel.uniform_reduce, aux['uniform_splitk_reduce'])
    fill(s.kernel.tail_reduce, aux['tailwave_reduce'])
    fill(s.plan, dict(row, mode=row['sk_mode'], splits=row['sk_splits']))
    return s


def canonical(name):
    return ALIASES.get(name.lower(), name.lower())


def load_rows(args):
    manifest = {}
    splits = {}
    for fold in ('Train', 'Val'):
        with (args.manifest / (fold + '.csv')).open() as f:
            for r in csv.DictReader(f):
                geom = int(r['N']), int(r['K'])
                if splits.setdefault(geom, fold) != fold or r['fold'] != fold:
                    raise ValueError('geometry shared across folds')
                key = (r['sku'], r['qtype'], *geom, int(r['T']), r['policy'], int(r['prequantized']), r['op'])
                manifest[key] = fold
    hw = {sku: json.loads(Path(path).read_text()) for sku, path in args.profile}
    rows = []
    for sku, path in args.samples:
        with open(path) as f:
            for r in csv.DictReader(f):
                q = canonical(r['qtype'])
                policy = ['a16', 'a8', 'a4'][int(r['policy'])]
                n, k, t, pq = (int(r[x]) for x in ('N', 'K', 'T', 'prequantized'))
                key = sku, q, n, k, t, policy, pq, r['op']
                fold = manifest[key]
                if r['op'] != 'linear':
                    raise ValueError('fit derived domains independently')
                s = sample(sku, hw[sku], r)
                path_policy = ['a16', 'a8', 'a4'][s.kernel.act_path]
                reg = regime(sku, q, path_policy, n, k, t, packets=pq)
                tiles = math.ceil(n/s.kernel.bm) * math.ceil(t/s.kernel.bn)
                if reg == 'compute' and tiles < s.hw.sm_count*s.kernel.real_occ:
                    reg = 'waves'
                if reg == 'serial' and tiles >= s.hw.sm_count:
                    reg = 'waves'
                us = float(r['actual_us'])
                if not (0 < us < math.inf):
                    raise ValueError('invalid candidate measurement')
                noise = max(args.noise_us, args.noise_fraction*us,
                            (float(r['p95_us'])-float(r['min_us']))/2)
                rows.append(dict(key=key+(s.problem.has_bias, s.problem.has_residual,
                                          s.problem.has_bf16_input, s.problem.packet_scale_layout),
                                 fold=fold, sku=sku, dtype=q, reg=reg, id=s.kernel.id, s=s,
                                 us=us, noise=noise, retained=bool(int(r.get('retained', 1))),
                                 baseline=float(r['baseline_us']) if r.get('baseline_us') else None))
    skus = {r['sku'] for r in rows}
    if not any(skus <= set(family) for family in SKUS.values()) or {'spark', '5090'} <= skus:
        raise ValueError('incompatible hardware families')
    if {r['fold'] for r in rows} != {'Train', 'Val'} or len({r['dtype'] for r in rows}) != 1:
        raise ValueError('expected one dtype with Train and Val samples')
    return rows


def predict(lib, rows, params):
    batch = (Sample * len(rows))()
    for i, row in enumerate(rows):
        batch[i] = row['s']
        batch[i].calib = Calib(row['id'], *params[row['id']], 0)
    result = (ct.c_double * len(rows))()
    code = lib.ninfer_cost_batch_eval(batch, len(rows), result)
    if code:
        raise ValueError(f'batch evaluation failed ({code})')
    return np.ctypeslib.as_array(result)


def weights(rows):
    counts = Counter((r['sku'], r['reg']) for r in rows)
    regimes = Counter(sku for sku, reg in counts)
    return np.array([1/(len(regimes)*regimes[r['sku']]*counts[r['sku'], r['reg']]) for r in rows])


def huber_residual(err, w, delta=0.04):
    a = np.abs(err)
    return np.sign(err)*np.sqrt(w*np.where(a <= delta, a*a, delta*(2*a-delta)))


def fit_one(lib, rows, params):
    kid = rows[0]['id']
    active = []
    for group, dims in ISOLATE:
        subset = [r for r in rows if r['reg'] == group]
        if not subset:
            continue
        y = np.array([r['us'] for r in subset])
        sigma = np.array([r['noise']/r['us'] for r in subset])
        w = weights(subset)
        prior = params[kid].copy()
        if group == 'serial' and subset[0]['s'].kernel.prototype != 2:
            # A max() serial roof at zero has zero local derivative.
            prior[4] = np.median([r['us']*1000*r['s'].hw.sm_clock_ghz/r['s'].problem.k for r in subset])
        elif group == 'serial':
            dims = [5]

        def residual(x):
            params[kid][dims] = x
            return np.log(predict(lib, subset, params)/y)

        x = prior[dims]
        base = residual(x)
        jac = np.empty((len(subset), len(dims)))
        for i in range(len(dims)):
            step = max(0.01, x[i]*0.01)
            perturbed = x.copy()
            perturbed[i] += step
            jac[:, i] = (residual(perturbed)-base)/sigma * max(1., x[i])/step
        _, tri, order = qr(jac * np.sqrt(w[:, None]), pivoting=True, mode='economic')
        diag = abs(np.diag(tri))
        rank = int(np.sum(diag > max(1., 1e-3*diag.max())))
        params[kid][dims] = np.array(PRIOR)[dims]
        dims = [dims[i] for i in order[:rank]]
        if not dims:
            continue
        fit = least_squares(lambda v: huber_residual(residual(v), w), prior[dims],
                            method='dogbox', ftol=1e-6, max_nfev=1500,
                            bounds=(1e-8, np.array(LIMIT)[dims]))
        if not fit.success:
            raise RuntimeError(f'isolation failed for {kid} {group}')
        params[kid][dims] = fit.x
        active.extend(dims)
    return sorted(active)


def group_by(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    return groups


def align(lib, rows, params, active):
    # Compare each measured loser with the measured winner of the same
    # invocation. Rasters and split variants remain distinct candidates.
    pairs = []
    index = {id(r): i for i, r in enumerate(rows)}
    for group in group_by(rows, 'key').values():
        best = min(group, key=lambda r: r['us'])
        for r in group:
            margin = r['us']-best['us']-best['noise']-r['noise']
            if margin > 0:
                pairs.append((index[id(best)], index[id(r)], math.log1p(margin/best['us'])))
    dims = [(kid, i) for kid, mask in active.items() for i in mask]
    if not pairs or not dims:
        return
    w = weights(rows)
    a, b, margin = map(np.array, zip(*pairs))
    pw = weights([rows[i] for i in b])
    y = np.array([r['us'] for r in rows])
    x = np.array([params[k][i] for k, i in dims])

    def residual(v):
        for (k, i), value in zip(dims, v):
            params[k][i] = value
        pred = predict(lib, rows, params)
        rank_loss = np.maximum(0., np.minimum(margin, 0.06)-np.log(pred[b]/pred[a]))
        return np.r_[huber_residual(np.log(pred/y), w), huber_residual(rank_loss, pw)]

    bounds = (0.94*x, np.minimum(1.06*x, [LIMIT[i] for _, i in dims]))
    fit = least_squares(residual, x, bounds=bounds)
    if not fit.success:
        raise RuntimeError('pairwise alignment failed')
    residual(fit.x)


def report(lib, rows, params):
    for r, p in zip(rows, predict(lib, rows, params)):
        r['pred'] = float(p)
    points = []
    for key, group in group_by(rows, 'key').items():
        f = min(r['us'] for r in group)
        kept = [r for r in group if r['retained']]
        p = min(r['us'] for r in kept)
        selected = min(kept, key=lambda r: r['pred'])
        s, b = selected['us'], selected['baseline']
        points.append(dict(key=key, fold=selected['fold'], selected=selected['id'],
                           B=b, F=f, P=p, S=s, F_B=f/b if b else None, P_F=p/f,
                           S_P=s/p, S_B=s/b if b else None))
    errors = sorted(rows, key=lambda r: abs(math.log(r['pred']/r['us'])), reverse=True)
    return dict(attribution=points, worst_regret=sorted(points, key=lambda r: -r['S_P'])[:20],
                top_residuals=[{**{k: v for k, v in r.items() if k != 's'},
                                'plan': {k: getattr(r['s'].plan, k) for k, _ in r['s'].plan._fields_}}
                               for r in errors[:20]])


def emit(folder, dtype, params, active):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / f'calib_{dtype}.h').open('w') as out:
        print('#pragma once\n#include "common/linear/routing_types.h"\n#include <array>\n', file=out)
        print('namespace ninfer::ops::target_linear {', file=out)
        print(f'inline constexpr std::array<common::KernelCalibV2, {len(params)}> k_{dtype} = {{{{', file=out)
        for kid, p in sorted(params.items()):
            flags = sum(1 << i for i in active[kid])
            print('    {' + ', '.join(map(str, [kid, *p, flags])) + '},', file=out)
        print('}};\n}', file=out)


def main():
    global np, qr, least_squares
    import numpy as np
    from scipy.linalg import qr
    from scipy.optimize import least_squares
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lib', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    for opt in ('--profile', '--samples'):
        ap.add_argument(opt, action='append', type=lambda s: s.split('=', 1), required=True)
    ap.add_argument('--emit-header', type=Path)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--noise-us', type=float, default=0.05)
    ap.add_argument('--noise-fraction', type=float, default=0.01)
    args = ap.parse_args()
    rows = load_rows(args)
    train = [r for r in rows if r['fold'] == 'Train']
    lib = library(args.lib)
    params = {r['id']: np.array(PRIOR) for r in rows}
    active = {kid: fit_one(lib, group, params) for kid, group in group_by(train, 'id').items()}
    if params.keys() != active.keys():
        raise ValueError('kernel present only in validation')
    align(lib, train, params, active)
    result = report(lib, rows, params)
    result['identified'] = {k: [PARAMS[i] for i in v] for k, v in active.items()}
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False))
    if args.emit_header:
        emit(args.emit_header, rows[0]['dtype'], params, active)


if __name__ == '__main__':
    main()
