#!/usr/bin/env python3
"""Usage: check_linear_cost_abi.py build-cpu-rel"""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys

from calibrate_linear import ABI_VERSION, Calib, PRIOR, Sample, library, fill, hardware_profile

assert ABI_VERSION == 3
build = Path(sys.argv[1]).resolve()
test = build / 'tests/unit_cpu/test_linear_cost_model'
hw = dict(version=ABI_VERSION, arch=1, sm_count=16, sm_clock_ghz=2.65, hbm_bw_gbps=1000,
          l2_bw_gbps=4000, l2_bytes=16 << 20, bf16_tflops=100, launch_overhead_us=3,
          bw_sat_fraction=.35)
env = dict(os.environ, NINFER_PRINT_COST_REFERENCE='1')
profile = None
if len(sys.argv) > 2:
    hw.update(hardware_profile(sys.argv[2]))
    hw['version'] = ABI_VERSION
    hw['bw_sat_points'] = len(hw['bw_sat_curve'])
    fields = ('sm_count sm_clock_ghz l2_bytes hbm_bw_gbps hbm_write_bw_gbps mixed_bw_gbps '
              'l2_bw_gbps bf16_tflops launch_overhead_us pdl_overlap_frac bw_sat_points')
    values = [hw[key] for key in fields.split()] + [x for pair in hw['bw_sat_curve'] for x in pair]
    profile = ' '.join(map(str, values)) + '\n'
    env['NINFER_INPUT_COST_PROFILE'] = '1'
output = subprocess.check_output([str(test)], text=True, env=env, input=profile)
lib = library(build / 'libninfer_linear_cost.so')
rows = [line.split() for line in output.splitlines() if line.startswith('plan ')]
assert len(rows) == 9
batch = (Sample * len(rows))()
for s, (_, splits, ref) in zip(batch, rows):
    fill(s.hw, hw)
    fill(s.problem, dict(qtype=4, layout=1, m=256, n=64, k=4096, has_bf16_input=1,
                         workspace_limit=2**64-1))
    fill(s.kernel, dict(id=11, prototype=2, bm=64, bn=64, bk=64, split_row_granularity=64,
                        align_m=1, align_k=1, real_occ=1, fixed_split_k=1, epilogue_mask=1,
                        max_tokens=2**31-1, max_k=2**31-1, split_k_cap=3, pipeline_stages=2))
    s.calib = Calib(11, *PRIOR, 0)
    fill(s.plan, dict(mode=int(splits != '1'), splits=splits, group_size=1))
result = (ct.c_double * len(rows))()
assert lib.ninfer_cost_batch_eval(batch, len(rows), result) == 0
for value, (_, splits, ref) in zip(result, rows):
    assert value.hex() == float.fromhex(ref).hex(), (value.hex(), ref)
s = batch[0]
choose = lib.ninfer_cost_choose_raster
choose.argtypes = [ct.POINTER(type(x)) for x in (s.hw, s.problem, s.kernel, s.plan)]
assert choose(s.hw, s.problem, s.kernel, s.plan) == 0
matches = ct.c_uint8()
assert lib.ninfer_cost_batch_raster_match(batch, 1, ct.byref(matches)) == 0 and matches.value
s.kernel.pipeline_stages = -1
assert lib.ninfer_cost_batch_eval(batch, 1, result) == -1
s.kernel.pipeline_stages = 2
s.hw.version = ABI_VERSION - 1
assert lib.ninfer_cost_batch_eval(batch, 1, result) == -2
print('ABI', ABI_VERSION, hw.get("name", "synthetic"), len(rows), 'ctypes and inline prices, maximum absolute error 0.0 us')
