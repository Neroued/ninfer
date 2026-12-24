"""Physical coefficient bounds and cold, useful-work roofline accounting."""
import math
from collections import defaultdict

from gen_linear_suites import FORMATS, regime


def bounds(kernel):
    simt = kernel.prototype == 0
    return ([.05, .003 if simt else .03, .03, .10, 0., 0.],
            [1., .35 if simt else 1., 1., .98, 120., 25.])


def peak_name(dtype, act_path):
    if act_path == 0:
        return 'bf16_tflops'
    if act_path == 2:
        return 'fp4_tflops'
    if dtype == 'int4_row':
        return 'int8_tflops'
    return 'mxfp8_tflops' if dtype == 'mxfp8' else 'fp8_tflops'


def work(key, topk=0, candidate_kind=''):
    """Useful bytes, including scales, packet inputs and actual output shape."""
    _, dtype, n, k, t, _, pq, op, bias, residual, *_ = key
    weight = n * k * FORMATS[dtype][2]
    if dtype.startswith('fp8_block'):
        scale = 2 if dtype.endswith('_bf16') else 4
        weight = n*k + math.ceil(n/128)*math.ceil(k/128)*scale
    elif dtype in ('fp8_row', 'int4_row'):
        weight += n * (2 if dtype == 'fp8_row' else 4)
    x = 2 * t * k
    if pq:
        if dtype.startswith('nvfp4'):
            x = t * k * 9/16
        elif dtype == 'mxfp8':
            x = t * k * 33/32
        elif dtype.startswith('fp8_block'):
            x = t * (k + 4 * math.ceil(k/128))
        else:
            x = t * (k + (8 if dtype == 'int4_row' else 4))
    y = n*t if op == 'swiglu' else 2*n*t
    if op == 'candidates':
        y = 8*t*(2 if candidate_kind == 'top1_lse' else topk)
    count = 2 if op == 'pair' else 1
    return count*(weight + x + y + 2*n*bias + 2*n*t*residual), count*2*n*k*t


def roofline(key, profile, act_path, f, p, s, *, tile=(128, 64), **spec):
    sku, dtype, n, k, t, _, pq, *_ = key
    bw, peak = profile['hbm_bw_gbps'], profile[peak_name(dtype, act_path)]
    if not all(math.isfinite(v) and v > 0 for v in (bw, peak, f, p, s)):
        raise ValueError('nonpositive or invalid timing or peak')
    size, flops = work(key, **spec)
    bound = max(size/(bw*1e3), flops/(peak*1e6))
    reg = regime(sku, dtype, ('a16', 'a8', 'a4')[act_path], n, k, t,
                 packets=pq, flop_per_byte=1000*peak/bw, tile=tile)
    return dict(total_bytes=size, flops=flops, bound_us=bound, act_path=act_path,
                peak_tflops=peak, hbm_bw_gbps=bw, oracle_rf_pct=100*bound/f,
                retained_rf_pct=100*bound/p, heur_rf_pct=100*bound/s,
                h_over_or_pct=100*p/s, eff_gbps=size/(1e3*s), eff_tflops=flops/(1e6*s),
                regime=reg)


def monotonicity(points):
    groups = defaultdict(list)
    for r in points:
        key = tuple(r['key'])
        groups[r['fold'], key[:4] + key[5:]].append(r)
    for group in groups.values():
        prev = None
        for r in sorted(group, key=lambda r: r['key'][4]):
            fields = ('S', 'pred_us')
            r['mono_max'] = max([1.] + [prev[k]/r[k] for k in fields
                                        if prev and prev.get(k) and r.get(k)])
            prev = r


def wave_evidence(path):
    """Load reviewed per-point launch, occupancy and cache-line evidence.

    JSON list keyed by the exact 'key' from the report. Each record needs
    a profile reference, measured launch_us and launch_limit_us, wave_fill
    and attainable_fill fractions, and avoidable_line_bytes.
    """
    if path is None:
        return {}
    import json
    data = {}
    for item in json.loads(path.read_text()):
        key = tuple(item['key'])
        if (key in data or not item['profile'] or
                not 0 < item['launch_us'] <= item['launch_limit_us'] < math.inf or
                not 0 < item['attainable_fill'] <= item['wave_fill'] <= 1 or
                item['avoidable_line_bytes'] != 0):
            raise ValueError(f'invalid wave evidence for {key}')
        data[key] = item
    return data


def blockers(point, target, evidence=None):
    """A high score cannot compensate for a bad point in another regime."""
    flags = []
    if max(point['oracle_rf_pct'], point['heur_rf_pct']) > 100:
        flags.append('ANOMALY')
    if point['regime'] in ('bandwidth', 'compute'):
        if min(point['oracle_rf_pct'], point['heur_rf_pct']) < target:
            flags.append('UNDER_ROOFLINE')
    elif evidence and tuple(point['key']) in evidence:
        point['wave_evidence'] = evidence[tuple(point['key'])]
    else:
        # A rate alone cannot prove launch, wave fill and line efficiency.
        flags.append('UNVERIFIED_WAVE')
    if point['S'] > 1.03 * point['P']:
        flags.append('ROUTING')
    if point['mono_max'] > 1.05:
        flags.append('MONOTONICITY')
    return flags
