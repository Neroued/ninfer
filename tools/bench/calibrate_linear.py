#!/usr/bin/env python3
"""Calibrate a dtype from cold --sweep-pool --dump-candidates CSV files.

Example: calibrate_linear.py --lib build/libninfer_linear_cost.so
  --profile 5090=probe.json --samples 5090=bf16.csv --manifest suites
  --emit-header generated --report diagnostics.json

Use repeated --samples for multi-file fits. Profiles are the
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

from physical_bounds import bounds as physical_limits, blockers, monotonicity, peak_name, roofline, wave_evidence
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
    version = re.search(r'#define NINFER_LINEAR_COST_CAPI_VERSION (\d+)', header)
    return types, int(version[1])


TYPES, ABI_VERSION = bindings()
CAPI_VERSION = ABI_VERSION
Sample = TYPES['NinferCostSample']
Calib = TYPES['NinferCostCalib']
PARAMS = [field for field, typ in Calib._fields_ if typ == ct.c_double]
PRIOR = [0.85, 0.7, 0.7, 0.55, 0., 0.8]
# Historical sweeps recorded all MMA variants under prototype 2.
PROTOTYPES = {'gemv': 0, 'simt': 0, 'sliced_k': 1, 'cpasync_mma': 2,
              'tma_mma': 3, 'persistent_tma': 4}


def hardware_profile(path):
    hw = json.loads(Path(path).read_text())
    if hw.get('name') == 'dgx_spark':
        curve = hw['bw_sat_curve']
        plateau = curve[-1][1]
        hw['bw_sat_curve'] = [(sm, min(1., bw/plateau)) for sm, bw in curve]
    return hw


def library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    lib.ninfer_cost_eval_plan.argtypes = [ct.POINTER(Sample), ct.POINTER(ct.c_double)]
    lib.ninfer_cost_batch_eval.argtypes = [ct.POINTER(Sample), ct.c_uint32, ct.POINTER(ct.c_double)]
    lib.ninfer_cost_batch_raster_match.argtypes = [ct.POINTER(Sample), ct.c_uint32, ct.POINTER(ct.c_uint8)]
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


def sample(sku, hw, row, lib=None):
    if row['protocol'] != 'ColdPerCall' or row['timing'] != 'GraphBody' or int(row['calls']) != 1:
        raise ValueError('expected cold single-call GraphBody measurement')
    if int(row['flush_mib']) * 2**20 < max(256 << 20, 3*hw['l2_bytes']):
        raise ValueError('insufficient eviction')
    s = Sample()
    fill(s.hw, hw)
    if sku not in SKUS['sm12x']:
        raise ValueError(f'unsupported SKU: {sku}')
    s.hw.version, s.hw.arch = ABI_VERSION, 1
    s.hw.bw_sat_points = len(hw.get('bw_sat_curve', []))
    s.hw.bw_sat_wide_points = len(hw.get('bw_sat_curve_wide', []))
    live = float(row['clock_mhz']) / 1000
    if not math.isfinite(live) or live <= 0 or s.hw.sm_clock_ghz <= 0:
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
                         workspace_limit=int(row['workspace_limit'])))
    if int(row['workspace_bytes']) > s.problem.workspace_limit:
        raise ValueError('sample exceeds production workspace')
    fill(s.kernel, dict(row, id=row['kernel_id'], real_occ=row['occ'], warps_per_cta=row['warps']))
    if sku in SKUS['sm12x']:
        s.kernel.prototype = PROTOTYPES[row['archetype'].lower()]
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
    # The compact tail probe fits in L2 and provides only one bandwidth.
    if 'resident_eff_bw_gbps' not in aux['tailwave_reduce']:
        s.kernel.tail_reduce.resident_eff_bw_gbps = s.kernel.tail_reduce.eff_bw_gbps
    if 'swiglu_post' in aux and hasattr(s.kernel, 'swiglu_post'):
        fill(s.kernel.swiglu_post, aux['swiglu_post'])
    fill(s.plan, dict(row, mode=row['sk_mode'], splits=row['sk_splits']))
    return s


def canonical(name):
    return ALIASES.get(name.lower(), name.lower())


def load_rows(args, lib):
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
    hw = {sku: hardware_profile(path) for sku, path in args.profile}
    rows, chunk, full = [], [], {}

    def consume():
        choose_rows(lib, chunk)
        rows.extend(chunk)
        chunk.clear()

    for sku, path in sorted(args.samples):
        if re.search(r'held[-_ ]?out|production', Path(path).name, re.IGNORECASE):
            raise ValueError('held-out samples cannot be used for calibration')
        with open(path) as f:
            for r in csv.DictReader(f):
                q = canonical(r['qtype'])
                policy = ['a16', 'a8', 'a4'][int(r['policy'])]
                n, k, t, pq = (int(r[x]) for x in ('N', 'K', 'T', 'prequantized'))
                key = sku, q, n, k, t, policy, pq, r['op']
                fold = manifest[key]
                if r['op'] not in ('linear', 'swiglu'):
                    raise ValueError('only linear and independent swiglu samples are fit inputs')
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
                minimum = float(r['min_us'])
                if not 0 < minimum <= us <= float(r['p95_us']) < math.inf:
                    raise ValueError('invalid timing interval')
                burst = (sku == 'spark' and int(r['repeat']) == 3 and
                         us/minimum > args.burst_guard_ratio)
                fit_us = minimum if fold == 'Train' and burst else us
                noise = max(args.noise_us, args.noise_fraction*fit_us,
                            (float(r['p95_us'])-float(r['min_us']))/2)
                chunk.append(dict(key=key+(s.problem.has_bias, s.problem.has_residual,
                                          s.problem.has_bf16_input, s.problem.packet_scale_layout),
                                 fold=fold, sku=sku, dtype={'nvfp4_mul': 'nvfp4',
                                     'fp8_block_bf16': 'fp8_block'}.get(q, q),
                                 op=r['op'], reg=reg, id=s.kernel.id, s=s,
                                 us=us, min_us=minimum, fit_us=fit_us, burst=burst,
                                 noise=noise, retained=bool(int(r.get('retained', 1))),
                                 baseline=float(r['baseline_us']) if r.get('baseline_us') else None))
                if len(chunk) == 8192:
                    consume()
    if chunk:
        consume()
    if full and set(full) != {r['key'] for r in rows}:
        raise ValueError('production raster absent from the measured pool')
    skus = {r['sku'] for r in rows}
    if not any(skus <= set(family) for family in SKUS.values()) or {'spark', '5090'} <= skus:
        raise ValueError('incompatible hardware families')
    if {r['fold'] for r in rows} != {'Train', 'Val'} or len({r['dtype'] for r in rows}) != 1:
        raise ValueError('expected one dtype with Train and Val samples')
    for sku in skus:
        if {r['fold'] for r in rows if r['sku'] == sku} != {'Train', 'Val'}:
            raise ValueError(f'missing Train or Val on {sku}')
    for group in group_by(rows, 'key').values():
        if not any(r['eligible'] for r in group):
            raise ValueError(f'missing production raster for {group[0]["key"]}')
        oracle = min(r['fit_us'] for r in group if r['retained'])
        for row in group:
            row['train_oracle'] = oracle
    return rows, hw, full


class Predictions:
    """Pack the invariant POD fields once per optimization problem."""
    def __init__(self, lib, rows):
        self.lib = lib
        self.batch = (Sample * len(rows))()
        self.ids, self.index = np.unique([row['id'] for row in rows], return_inverse=True)
        for i, row in enumerate(rows):
            self.batch[i] = row['s']
            self.batch[i].calib.id = row['id']
        # Calib's adjacent doubles are declared in cost_capi.h. Keep the sample stride,
        # including all native padding, instead of materializing each ctypes row per step.
        self.coeffs = np.ndarray((len(rows), len(PARAMS)), dtype=np.float64, buffer=self.batch,
                                 offset=Sample.calib.offset + Calib.bw_eff.offset,
                                 strides=(ct.sizeof(Sample), ct.sizeof(ct.c_double)))

    def __call__(self, params):
        self.coeffs[:] = np.asarray([params[k] for k in self.ids])[self.index]
        result = (ct.c_double * len(self.batch))()
        code = self.lib.ninfer_cost_batch_eval(self.batch, len(self.batch), result)
        if code:
            raise ValueError(f'batch evaluation failed ({code})')
        out = np.ctypeslib.as_array(result)
        if not np.all(np.isfinite(out) & (out > 0)):
            raise ValueError('invalid cost prediction')
        return out


def group_by(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def choose_rows(lib, rows):
    # Filter only for fitting and runtime selection. The oracle must keep all
    # measured rasters, including those not chosen by the runtime policy.
    for offset in range(0, len(rows), 8192):
        chunk = rows[offset:offset+8192]
        batch = (Sample * len(chunk))(*(row['s'] for row in chunk))
        matches = (ct.c_uint8 * len(chunk))()
        if lib.ninfer_cost_batch_raster_match(batch, len(chunk), matches):
            raise ValueError('C++ raster selection failed')
        for row, match in zip(chunk, matches):
            row['eligible'] = bool(match) and row['retained']


def weights(rows):
    # Equal mass per SKU, regime and problem. A problem with many legal
    # split counts should not outweigh a problem having only one.
    counts = Counter((r['sku'], r['reg'], r['key']) for r in rows)
    problems = Counter((sku, reg) for sku, reg, _ in counts)
    regimes = Counter(sku for sku, _ in problems)
    return np.array([1/(len(regimes)*regimes[r['sku']]*problems[r['sku'], r['reg']]*
                        counts[r['sku'], r['reg'], r['key']]) for r in rows])


def huber(err, delta=.10):
    a = np.abs(err)
    return np.where(a <= delta, err*err, delta*(2*a-delta))


def bounds(row):
    return tuple(map(np.asarray, physical_limits(row['s'].kernel)))


def competitive_weights(rows, y):
    w = weights(rows)
    w *= (np.array([r['train_oracle'] for r in rows])/y)**2
    return w / w.sum()


def fit_kernel(lib, rows):
    """Jointly fit all observable roofs, including the serial cost of MMA."""
    kid = rows[0]['id']
    kernel = rows[0]['s'].kernel
    memory = kernel.prototype == 0
    has_deq = kernel.deq_telements_per_s > 0
    low, high = bounds(rows[0])
    dims = [0, 3, 4, 5] if memory else [0, 1, 3, 4, 5]
    if has_deq:
        dims.append(2)
        dims.sort()
    y = np.array([r['fit_us'] for r in rows])
    # A slow split with many legal variants should not set the efficiency
    # of a competitive tile. Preserve every observation and the scale of
    # the prior, weighting by squared relative throughput on Train only.
    w = competitive_weights(rows, y)
    predict = Predictions(lib, rows)
    prior = np.array([.85, .04 if memory else .76, .70, .55, 4., .8])
    scale = np.array([.06, .12, .06 if has_deq else 0., .045, .001, .01])
    seeds = [[.65, .35, .35, .85, 16., 2.], [.97, .92, .90, .22, 36., .15]]
    value = prior.copy()

    def residual(v):
        value[dims] = v
        diff = np.log(predict({kid: value})/y)
        robust = np.sign(diff)*np.sqrt(w*huber(diff))
        return np.r_[robust, (value-prior)*scale]

    # Distinct starts activate the memory, compute and serial branches of the
    # smooth roof. Inactive coefficients stay at their prototype priors.
    best = None
    for seed in (prior, *seeds):
        x = np.clip(seed, low, high)[dims]
        fit = least_squares(residual, x, bounds=(low[dims], high[dims]), method='trf',
                            ftol=1e-6, max_nfev=250, x_scale='jac')
        if fit.success and (best is None or fit.cost < best.cost):
            best = fit
    if best is None:
        raise RuntimeError(f'joint fit failed for kernel {kid}')
    value[dims] = best.x
    # Preserve the joint solution. Replacing weak columns by their priors
    # after fitting would also invalidate the coupled, observable directions.
    return value, sorted(dims)


def nominal(predict, rows, profiles):
    for r, sample in zip(rows, predict.batch):
        hw = profiles[r['sku']]
        for field in ('sm_clock_ghz', 'bf16_tflops', 'fp8_tflops', 'mxfp8_tflops',
                      'fp4_tflops', 'int8_tflops', 'l2_bw_gbps'):
            setattr(sample.hw, field, hw.get(field, 0))
        sample.kernel.deq_telements_per_s = hw.get('deq_telements_per_s', {}).get(r['dtype'], 0)
    return predict


def refine(lib, rows, params, active, profiles, trust=1., timing=.15):
    """Refine steady-clock decisions against the measured full-raster oracle.

    Only one kernel changes in each coordinate step. Cache the best other
    plan per problem and re-evaluate that kernel alone at both clock settings.
    """
    groups = group_by(rows, 'key')
    keys = {key: i for i, key in enumerate(groups)}
    problem = np.array([keys[r['key']] for r in rows])
    y = np.array([r['fit_us'] for r in rows])
    oracle = np.array([group[0]['train_oracle'] for group in groups.values()])
    w = weights(rows)
    mass = np.bincount(problem, weights=w)
    w = competitive_weights(rows, y)
    index = np.arange(len(rows))
    ids = np.array([r['id'] for r in rows])
    prices = nominal(Predictions(lib, rows), rows, profiles)(params)
    anchors = {kid: v.copy() for kid, v in params.items()}

    def winners(i, pred):
        price = np.full(len(keys), np.inf)
        np.minimum.at(price, problem[i], pred)
        choice = np.full(len(keys), len(rows))
        tied = pred == price[problem[i]]
        np.minimum.at(choice, problem[i[tied]], i[tied])
        return price, choice

    fraction = np.array([.12, .12, .12, .25, .35, .50])
    pad = np.array([0., 0., 0., 0., 1.5, .8])
    for step in (1., .5, .25):
        for kid in sorted(params):
            if not active[kid]:
                continue
            i = index[ids == kid]
            others = index[ids != kid]
            other_cost, other = winners(others, prices[others])
            subset = [rows[j] for j in i]
            live = Predictions(lib, subset)
            steady = nominal(Predictions(lib, subset), subset, profiles)
            lo, hi = bounds(subset[0])
            center = anchors[kid]
            radius = trust * (fraction*center + pad)
            lo, hi = np.maximum(lo, center-radius), np.minimum(hi, center+radius)
            value = params[kid]

            def objective():
                pred = steady(params)
                price, choice = winners(i, pred)
                # Ties retain descriptor and split enumeration order, as in rank().
                take = (price < other_cost) | ((price == other_cost) & (choice < other))
                selected = np.where(take, choice, other)
                regret = y[selected]/oracle - 1.
                error = np.log(live(params)/y[i])
                return mass @ (regret*regret) + timing*(w[i] @ huber(error)), pred

            score, chosen = objective()
            for dim in active[kid]:
                initial = best = value[dim]
                for direction in (-1., 1.):
                    trial = np.clip(initial+direction*radius[dim]*step, lo[dim], hi[dim])
                    if trial == initial:
                        continue
                    value[dim] = trial
                    loss, pred = objective()
                    if loss < score:
                        best, score, chosen = trial, loss, pred
                value[dim] = best
            prices[i] = chosen


def summarize(points):
    summary = {}
    for fold in ('Train', 'Val'):
        summary[fold] = {}
        for reg in ('bandwidth', 'waves', 'serial', 'compute'):
            group = [p for p in points if p['fold'] == fold and p['regime'] == reg]

            def stats(field, quantiles=(25, 50, 75)):
                if not group:
                    return None
                vals = np.percentile([p[field] for p in group], quantiles)
                return dict(zip(('p25', 'med', 'p75') if len(vals) == 3 else ('med', 'min'),
                                vals.tolist()))

            summary[fold][reg] = dict(count=len(group), oracle_rf_pct=stats('oracle_rf_pct'),
                                      heur_rf_pct=stats('heur_rf_pct'),
                                      h_over_or_pct=stats('h_over_or_pct', (50, 0)),
                                      over_3pct_count=sum(p['S_P'] > 1.03 for p in group),
                                      mono_violations=sum(p['mono_max'] > 1.05 for p in group))
    return summary


def report(lib, rows, params, profiles, full, target, evidence):
    evaluate = Predictions(lib, rows)
    for r, p in zip(rows, evaluate(params)):
        r['pred'] = float(p)
    # Residuals use the clock measured at each launch. The runtime ranks all
    # variants of one problem at the same steady clock from the target profile.
    nominal(evaluate, rows, profiles)
    for r, p in zip(rows, evaluate(params)):
        r['route_us'] = float(p)
    points = []
    for key, group in group_by(rows, 'key').items():
        fastest = min(group, key=lambda r: r['us'])
        sk = fastest['s'].plan
        f, fid, raster = full.get(key, (fastest['us'], fastest['id'], (sk.raster, sk.group_size)))
        kept = [r for r in group if r['retained']]
        p = min(r['us'] for r in kept)
        choices = [r for r in kept if r['eligible']]
        selected = min(choices, key=lambda r: r['route_us'])
        s, b = selected['us'], selected['baseline']
        winner = min(kept, key=lambda r: r['us'])
        def plan(row):
            sk = row['s'].plan
            return [row['id'], sk.mode, sk.splits, sk.raster, sk.group_size]
        kernel = selected['s'].kernel
        metrics = roofline(key, profiles[key[0]], kernel.act_path, f, p, s,
                           tile=(kernel.bm, kernel.bn))
        points.append(dict(key=key, fold=selected['fold'], selected=selected['id'],
                           **metrics, pred_us=selected['route_us'], oracle_id=fid,
                           oracle_raster=raster, retained_id=winner['id'],
                           retained_plan={k: getattr(winner['s'].plan, k)
                                          for k, _ in winner['s'].plan._fields_},
                           selected_plan=plan(selected), oracle_plan=plan(winner),
                           S_min=selected['min_us'], P_min=min(r['min_us'] for r in kept),
                           S_min_P_min=selected['min_us']/min(r['min_us'] for r in kept),
                           raster_floor=min(r['us'] for r in choices), B=b, F=f, P=p, S=s,
                           F_B=f/b if b else None, P_F=p/f,
                           S_P=s/p, S_F=s/f, S_B=s/b if b else None))
    monotonicity(points)
    for point in points:
        point['flags'] = blockers(point, target, evidence)
    result = dict(attribution=points, summary=summarize(points), burst_adjusted_train=sum(
        r['burst'] and r['fold'] == 'Train' and r['eligible'] for r in rows))
    for fold in ('Train', 'Val'):
        samples = [r for r in rows if r['fold'] == fold]
        by_regret = sorted((p for p in points if p['fold'] == fold), key=lambda r: -r['S_P'])
        prefix = 'train_' if fold == 'Train' else ''
        result[prefix+'worst_regret'] = by_regret[:20]
        result[prefix+'worst_min_regret'] = sorted(
            by_regret, key=lambda r: -r['S_min_P_min'])[:20]
        for field, label in (('us', 'top_residuals'), ('min_us', 'top_min_residuals')):
            errors = sorted(samples, key=lambda r: abs(math.log(r['pred']/r[field])), reverse=True)
            result[prefix+label] = [
                {**{k: v for k, v in r.items() if k != 's'},
                 'plan': {k: getattr(r['s'].plan, k) for k, _ in r['s'].plan._fields_}}
                for r in errors[:20]]
        result[fold] = dict(worst_regret=by_regret[:20],
                            top_residuals=result[prefix+'top_residuals'],
                            over_limit=sum(r['S_P'] > 1.03 for r in by_regret),
                            raster_over_one=sum(r['P_F'] > 1.01 for r in by_regret),
                            raster_max=max(r['P_F'] for r in by_regret),
                            total_over_limit=sum(r['S_F'] > 1.03 for r in by_regret))
    return result


def emit(folder, dtype, tables):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / f'calib_{dtype}.h').open('w') as out:
        print('#pragma once\n#include "common/linear/routing_types.h"\n#include <array>\n', file=out)
        print('namespace ninfer::ops::target_linear {', file=out)
        for op in ('linear', 'swiglu'):
            params, active = tables.get(op, ({}, {}))
            suffix = '_swiglu' if op == 'swiglu' else ''
            print(f'inline constexpr std::array<common::KernelCalib, {len(params)}> k_{dtype}{suffix} = {{{{', file=out)
            for kid, p in sorted(params.items()):
                flags = sum(1 << i for i in active[kid])
                print('    {' + ', '.join(map(str, [kid, *p, flags])) + '},', file=out)
            print('}};', file=out)
        print('}', file=out)


def main():
    global np, least_squares
    import os
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '1'
    import numpy as np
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
    ap.add_argument('--burst-guard-ratio', type=float, default=1.08,
                    help='Spark 3-repeat Train samples above this median/min ratio use min')
    ap.add_argument('--ranking-trust', type=float)
    ap.add_argument('--timing-weight', type=float)
    ap.add_argument('--wave-evidence', type=Path, help=wave_evidence.__doc__)
    ap.add_argument('--min-rf-pct', type=float, default=80.,
                    help='screening floor for steady bandwidth and compute points')
    args = ap.parse_args()
    if args.burst_guard_ratio < 1:
        ap.error('--burst-guard-ratio must be at least 1')
    lib = library(args.lib)
    rows, profiles, full = load_rows(args, lib)
    trust = args.ranking_trust if args.ranking_trust is not None else 1.
    timing = args.timing_weight if args.timing_weight is not None else .15
    if not (0 < trust <= 1 and 0 < timing < math.inf and 0 < args.min_rf_pct <= 100):
        ap.error('invalid ranking trust, timing weight or RF threshold')
    evidence = wave_evidence(args.wave_evidence)
    tables, reports = {}, {}
    flags = defaultdict(list)
    for op, domain in group_by(rows, 'op').items():
        if {r['fold'] for r in domain} != {'Train', 'Val'}:
            raise ValueError(f'expected Train and Val for {op}')
        train = [r for r in domain if r['fold'] == 'Train' and r['eligible']]
        params, active = {}, {}
        for kid, subset in sorted(group_by(train, 'id').items()):
            params[kid], active[kid] = fit_kernel(lib, subset)
        unseen = sorted({r['id'] for r in domain} - params.keys())
        if unseen:
            raise ValueError(f'kernel absent from eligible training samples: {unseen}')
        print(op, 'train plans', len(train), 'kernels', len(params))
        refine(lib, train, params, active, profiles, trust, timing)
        result = report(lib, domain, params, profiles, full, args.min_rf_pct, evidence)
        result['identified'] = {k: [PARAMS[i] for i in v] for k, v in active.items()}
        for point in result['attribution']:
            for flag in point['flags']:
                flags[flag].append(point['key'])
        reports[op] = result
        tables[op] = {k: v for k, v in params.items() if active[k]}, active
        print(op, json.dumps(result['summary'], allow_nan=False))
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(json.dumps(reports, indent=2, allow_nan=False))
    verdict = dict(AUTO_GATE='FAIL' if flags else 'PASS', min_rf_pct=args.min_rf_pct,
                   summary={op: result['summary'] for op, result in reports.items()}, **flags)
    args.report.with_name('verdict.json').write_text(json.dumps(verdict, indent=2, allow_nan=False))
    if 'ANOMALY' in flags:
        raise ValueError('cold measurement exceeds the supplied roofline, refusing header emission')
    if args.emit_header:
        emit(args.emit_header, rows[0]['dtype'], tables)


if __name__ == '__main__':
    main()
