"""Standalone quantizer ABI, device dispatch and portable mathematical reference."""

from __future__ import annotations

import ctypes as ct
import hashlib
import importlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tools.artifact.formats import NF4_CODEBOOK

_ROOT = Path(__file__).resolve().parent
LOWER_TIES, AUTO_G32_PEAKS, MAXABS_ONLY, RETAIN_G32_GRID = 1, 2, 4, 8
SYMMETRIC, ALLOW_NEG_SCALE, AUTO_HEAVY_TAIL_BUMP = 1, 2, 8
PHASES = {"maxabs": 0, "pow2": 1, "pow2_zero_clip": 1, "src_block": 2, "src_block_zero_clip": 2}


class _Moments(ct.Structure):
    _fields_ = [
        (field, ct.c_double)
        for field in (
            "signal",
            "noise",
            "reconstructed",
            "dot",
            "max_relative",
            "top01_ref_sq",
            "top01_err_sq",
        )
    ]


class _Buffers(ct.Structure):
    _fields_ = [
        ("moments_out", ct.POINTER(_Moments)),
        ("unit_eta_out", ct.c_void_p),
        ("unit_peak_chop_out", ct.c_void_p),
        ("top01_threshold", ct.c_float),
    ]


@dataclass(frozen=True, slots=True)
class QuantDiagnostics:
    signal: float
    noise: float
    reconstructed: float
    dot: float
    max_relative: float
    top01_ref_sq: float
    top01_err_sq: float
    top01_threshold: float
    unit_eta: torch.Tensor
    unit_peak_chop: torch.Tensor
    eta_p95: float
    peak_chop_p95: float

    @property
    def top01_rel(self) -> float:
        return math.sqrt(self.top01_err_sq / self.top01_ref_sq) if self.top01_ref_sq else 0.0

    @property
    def top01_mse_share(self) -> float:
        return self.top01_err_sq / self.noise if self.noise else 0.0

    @property
    def status(self) -> str:
        if (
            self.eta_p95 > 2.2
            or self.top01_rel > 0.22
            or self.top01_mse_share > 0.08
            or self.peak_chop_p95 > 0.45
        ):
            return "alert"
        if self.top01_rel > 0.15 or self.top01_mse_share > 0.04 or self.peak_chop_p95 > 0.35:
            return "warn"
        return "ok"


def estimate_top01_threshold(tensor: torch.Tensor) -> float:
    """Estimate the 99.9th percentile of magnitudes from at most 16384 samples."""
    x = tensor.detach().reshape(-1)
    # Use an odd stride to avoid repeatedly sampling one channel in aligned rows.
    step = math.ceil(x.numel() / 16384) | 1
    sample = x[::step].abs()
    return sample.topk(1 + (sample.numel() - 1) // 1000).values[-1].item()


def _p95(x):
    # torch.quantile limits the input length to 2**24 entries.
    pos = 0.95 * (x.numel() - 1)
    i = int(pos)
    tail = x.topk(x.numel() - i).values
    return (tail[-1] if pos == i else tail[-1].lerp(tail[-2], pos - i)).item()


(
    CAP_FP4_G256,
    CAP_INT4_ROW,
    CAP_INT8_ROW,
    CAP_FP8_ROW,
    CAP_FP8_BLOCK128,
    CAP_MXFP8,
    CAP_STORED_SCALE,
    CAP_GROUPED_FP16,
) = (1 << i for i in range(8))
NF4 = 1

# The prefix (input, dtype, dimensions) and suffix (flags, outputs, diagnostics, stream)
# are common. Stored-scale inserts the matrix count before N and K.
_i, _f, _ptr_t, _size = ct.c_int32, ct.c_float, ct.c_void_p, ct.c_int64
_OPS = {
    "fp4_g256": (CAP_FP4_G256, 256, [_ptr_t, _ptr_t, _f, _f, _i, _i]),
    "int4_row": (CAP_INT4_ROW, 2, [_ptr_t, _f, _f, _i, _i]),
    "int8_row": (CAP_INT8_ROW, 1, []),
    "fp8_row": (CAP_FP8_ROW, 1, [_i, _ptr_t, _i, _i]),
    "fp8_block128": (CAP_FP8_BLOCK128, 128, [_i, _i]),
    "mxfp8": (CAP_MXFP8, 32, []),
    "stored_scale": (CAP_STORED_SCALE, 16, [_size, ct.c_double, _ptr_t]),
    "grouped_fp16": (CAP_GROUPED_FP16, 1, [_size, _i]),
}


def _build(compiler: str, arch: str | None) -> Path:
    headers = ["quant_abi.h", "quant_common.h"]
    options = ["-O3", "-std=c++17"]
    if arch:
        headers.append("quant_cuda.cuh")
        target = arch
        arch_flag = f"-arch=sm_{arch}"
        options += [arch_flag, "-Xcompiler", "-fPIC", "-c"]
        sources = {
            "quant_cuda_lp.cu": ["--use_fast_math", "--ftz=false"],
            "quant_cuda_bb.cu": ["--fmad=false"],
        }
    else:
        sources = {"quant_cpu.cpp": []}
        options += [
            "-shared",
            "-fopenmp",
            "-march=native",
            "-fPIC",
            "-ffp-contract=off",
            "-fno-math-errno",
        ]
        target = platform.machine()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            target += next(
                (
                    s
                    for s in cpuinfo.read_text().splitlines()
                    if s.startswith(("flags", "Features"))
                ),
                "",
            )
    key = hashlib.sha256(subprocess.check_output([compiler, "--version"]))
    key.update(repr((compiler, target, options)).encode())

    key.update(repr(sources).encode())
    for name in [*sources, *headers]:
        key.update((_ROOT / name).read_bytes())
    cache = Path.home() / ".cache/ninfer/quant_backends"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"quant_{arch or 'cpu'}_{key.hexdigest()[:24]}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            output = Path(temp) / path.name
            objects = []
            for name, extra in sources.items():
                obj = Path(temp) / (name + ".o") if arch else output
                subprocess.run(
                    [compiler, *options, *extra, _ROOT / name, "-o", obj], check=True
                )
                objects.append(obj)
            if arch:
                subprocess.run(
                    [compiler, "-shared", arch_flag, *objects, "-o", output], check=True
                )
            output.replace(path)
    return path


def _bind(path, cuda):
    lib = ct.CDLL(str(path))
    for name, result in (
        ("memory_space", _i),
        ("backend_name", ct.c_char_p),
        ("capabilities", ct.c_uint64),
    ):
        fn = getattr(lib, "ninfer_quant_" + name)
        fn.argtypes, fn.restype = [], result
    if lib.ninfer_quant_memory_space() != int(cuda):
        raise RuntimeError(f"{path} has incompatible quantization memory space")
    caps = lib.ninfer_quant_capabilities()
    for name, (cap, _, args) in _OPS.items():
        if caps & cap:
            fn = getattr(lib, "ninfer_quant_" + name)
            fn.argtypes = [
                _ptr_t,
                _i,
                _size,
                _size,
                *args,
                _i,
                _ptr_t,
                _ptr_t,
                ct.POINTER(_Buffers),
                _ptr_t,
            ]
            fn.restype = _i
    return lib


@lru_cache(None)
def _backend(device, override):
    cuda = device.type == "cuda"
    if override:
        return _bind(override, cuda)
    if cuda:
        with torch.cuda.device(device):
            for path in sorted((_ROOT / "plugins").glob("*/plugin.py")):
                module = importlib.import_module(
                    f"{__package__}.plugins.{path.parent.name}.plugin"
                )
                if module.is_available():
                    return _bind(module.get_library_path(), True)
            compiler = shutil.which("nvcc")
            if compiler:
                major, minor = torch.cuda.get_device_capability()
                return _bind(_build(compiler, f"{major}{minor}"), True)
    elif device.type == "cpu":
        compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
        if compiler:
            try:
                return _bind(_build(compiler, None), False)
            except (subprocess.CalledProcessError, OSError) as exc:
                warnings.warn(
                    f"OpenMP build unavailable, using PyTorch ({exc})", RuntimeWarning
                )
                return None
    warnings.warn(f"No native compiler for {device}, using fallback", RuntimeWarning)
    return None


def get_backend(device="cpu"):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _backend(device, os.getenv("NINFER_QUANT_BACKEND_LIB"))


def _ptr(tensor):
    return None if tensor is None else tensor.data_ptr()


def _aux(x, shape, device, name, *, positive=False):
    if x is None:
        return None
    if positive and (x.shape != shape or x.dtype != torch.float32):
        raise TypeError("channel_weights must be a rank-one FP32 tensor of length K")
    if x.shape != shape or not x.is_floating_point():
        raise ValueError(f"{name} requires decoded floating multipliers of shape {shape}")
    x = x.detach().to(device, torch.float32).contiguous()
    valid = x > 0 if positive else x >= 0
    if not bool((torch.isfinite(x) & valid).all()):
        raise ValueError(
            f"{name} must be {'positive' if positive else 'nonnegative'} and finite"
        )
    return x


def quantize(
    kind,
    weight,
    *,
    flags=0,
    lp=0.0,
    min_alpha=0.0,
    grid_steps=0,
    refine_steps=-1,
    channel_weights=None,
    source_scales=None,
    phase_mode="maxabs",
    src_block_rows=128,
    return_diagnostics=False,
    scale_format="bf16",
    divisor=1.0,
    matrix_divisors=None,
    bits=0,
    k_pad=None,
    top01_threshold=None,
    compute_percentiles=True,
):
    """Run the ABI on the input device. Return codes, scales and optional statistics."""

    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.ndim not in (
        (2, 3) if kind == "stored_scale" else (2,)
    ):
        raise TypeError(f"{kind} requires BF16 or FP32 matrix input")
    n, k = weight.shape[-2:]
    matrices = weight.shape[0] if weight.ndim == 3 else 1
    cap, alignment, _ = _OPS[kind]
    if min(weight.shape) <= 0 or k % alignment or (kind == "fp8_block128" and n % 128):
        raise ValueError(
            f"{kind} requires positive dimensions and K divisible by {alignment}"
            + (" and N divisible by 128" if kind == "fp8_block128" else "")
        )
    lp = ct.c_float(lp).value
    if not math.isfinite(lp) or not math.isfinite(min_alpha) or min_alpha > 1:
        raise ValueError("lp and min_alpha must be finite and min_alpha <= 1")

    requested = weight.device
    lib = get_backend(requested)
    if lib is None or not lib.ninfer_quant_capabilities() & cap:
        # A device override must never be loaded as a host library.
        lib = _backend(torch.device("cpu"), None) if requested.type != "cpu" else None
        if lib is not None and not lib.ninfer_quant_capabilities() & cap:
            lib = None
        dev = torch.device("cpu")
    else:
        dev = requested
    x = (
        weight.detach().contiguous()
        if dev == requested
        else weight.detach().to(dev).contiguous()
    )
    h = _aux(channel_weights, (k,), dev, "channel_weights", positive=True)
    src = None
    phase = 0
    code_shape, scale_shape = (n, k), (n,)
    code_dtype, scale_dtype = torch.uint8, torch.float32
    dimensions = [n, k]
    args = []
    if kind == "fp4_g256":
        src = _aux(source_scales, (n, k // 32), dev, "source_scales")
        args = [_ptr(src), _ptr(h), lp, min_alpha, grid_steps, refine_steps]
        code_shape, scale_shape = (n, k // 2), (n, k // 256)
    elif kind == "int4_row":
        code_shape = (n, k // 2)
        args = [_ptr(h), lp, min_alpha, grid_steps, refine_steps]
    elif kind == "int8_row":
        code_dtype = torch.int8
    elif kind in ("fp8_row", "fp8_block128"):
        if phase_mode not in PHASES:
            raise ValueError(f"unknown FP8 phase_mode {phase_mode}")
        phase = PHASES[phase_mode]
        if kind == "fp8_block128":
            if phase == 2 or scale_format not in ("fp32", "bf16"):
                raise ValueError(
                    "FP8 block requires maxabs or pow2 and bf16 or fp32 scale_format"
                )
            scale_dtype = torch.bfloat16 if scale_format == "bf16" else torch.float32
            scale_shape = (n // 128, k // 128)
            args = [int(scale_dtype == torch.bfloat16), phase]
        else:
            scale_dtype = torch.bfloat16
            if phase == 2:
                if (
                    src_block_rows <= 0
                    or source_scales is None
                    or source_scales.ndim != 2
                    or not source_scales.size(1)
                ):
                    raise ValueError(
                        "src_block requires src_block_scales and positive src_block_rows"
                    )
                shape = ((n + src_block_rows - 1) // src_block_rows, source_scales.size(1))
                src = _aux(source_scales, shape, dev, "src_block_scales")
            args = [phase, _ptr(src), src_block_rows, src.size(1) if src is not None else 0]
    elif kind == "mxfp8":
        scale_dtype, scale_shape = torch.uint8, (n, k // 32)
    elif kind == "stored_scale":
        if matrix_divisors is not None:
            if (
                flags & NF4
                or weight.ndim != 3
                or matrix_divisors.shape != (matrices,)
                or matrix_divisors.dtype != torch.float32
            ):
                raise ValueError("matrix_divisors requires one FP32 divisor per NVFP4 matrix")
            src = matrix_divisors.detach().to(dev).contiguous()
        elif not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("divisor must be finite and positive")
        dimensions = [matrices, n, k]
        code_shape, scale_shape = (*x.shape[:-1], k // 2), (*x.shape[:-1], k // 16)
        scale_dtype = torch.uint8
        args = [divisor, _ptr(src)]
    elif kind == "grouped_fp16":
        size = 32 if bits == 8 else 64
        if bits not in (4, 5, 6, 8) or k_pad is None or k_pad < k or k_pad % size:
            raise ValueError("invalid grouped FP16 bits or k_pad")
        code_shape, scale_shape = (n, k_pad), (n, k_pad // size)
        code_dtype, scale_dtype = torch.int8, torch.float16
        args = [k_pad, bits]

    threshold = _threshold(x, top01_threshold) if return_diagnostics else -1.0
    codes = torch.empty(code_shape, device=dev, dtype=code_dtype)
    scales = torch.empty(scale_shape, device=dev, dtype=scale_dtype)
    stats = None
    if lib is None:
        stats = _portable(
            kind,
            x,
            codes,
            scales,
            h,
            src,
            flags,
            lp,
            min_alpha,
            grid_steps,
            refine_steps,
            phase,
            src_block_rows,
            divisor,
            bits,
            threshold,
            compute_percentiles,
        )
    else:
        buffers = None
        if return_diagnostics:
            moments = _Moments()
            eta = torch.empty(scales.numel(), device=dev, dtype=torch.float32)
            chop = torch.empty_like(eta)
            buffers = _Buffers(ct.pointer(moments), _ptr(eta), _ptr(chop), threshold)
        fn = getattr(lib, "ninfer_quant_" + kind)
        params = [
            x.data_ptr(),
            int(x.dtype == torch.bfloat16),
            *dimensions,
            *args,
            flags,
            codes.data_ptr(),
            scales.data_ptr(),
            buffers,
        ]
        if x.is_cuda:
            with torch.cuda.device(dev):
                status = fn(*params, torch.cuda.current_stream().cuda_stream)
        else:
            status = fn(*params, None)
        if status == 1:
            raise ValueError(f"{kind} source contains NaN or infinity")
        if status == -1:
            raise ValueError(f"{kind} invalid arguments or multipliers")
        if status:
            raise RuntimeError(
                f"{lib.ninfer_quant_backend_name().decode()} {kind} failed ({status})"
            )
        if return_diagnostics:
            values = [getattr(moments, field) for field, _ in moments._fields_]
            stats = _diagnostics(values, threshold, eta, chop, compute_percentiles)
    if dev == requested:
        return codes, scales, stats
    if stats is not None:
        stats = replace(
            stats,
            unit_eta=stats.unit_eta.to(requested),
            unit_peak_chop=stats.unit_peak_chop.to(requested),
        )
    return codes.to(requested), scales.to(requested), stats


def _threshold(x, value):
    if value is None:
        return estimate_top01_threshold(x)
    value = ct.c_float(value).value
    if not math.isfinite(value) or value < 0:
        raise ValueError("top01_threshold must be nonnegative and finite")
    return value


def _diagnostics(values, threshold, eta, chop, percentiles):
    return QuantDiagnostics(
        *values,
        threshold,
        eta,
        chop,
        _p95(eta) if percentiles else 0.0,
        _p95(chop) if percentiles else 0.0,
    )


def _eta(x):
    if x.shape[1] == 1:
        return torch.zeros_like(x[:, 0])
    std = x.double().std(1, correction=0)
    return torch.where(
        std > 0, x.abs().amax(1) / (std * math.sqrt(2 * math.log(x.shape[1]))), 0
    ).float()


def _fit(x, h, base, alpha, steps, refine, p, quant, *, extra=(), upper=1.0, fp4=False):
    """Search a batch of scale magnitudes for a single orientation."""
    floor = (base.double() * alpha).float().clamp_min(1e-30 if fp4 else 2.0**-149)
    ceiling = (base.double() * upper).float()
    best = torch.where(base > 0, base, 1e-30 if fp4 else 2.0**-149)
    xd = x.double()

    def loss(s):
        q = quant(x / s[:, None]).double()
        return ((xd - q * s[:, None]).abs().pow(p) * h).sum(1)

    error = loss(best)
    for i in range(1, steps):
        ratio = alpha if i == steps - 1 else 1.0 - i * ((1.0 - alpha) / (steps - 1))
        s = (base.double() * ratio).float().maximum(floor)
        cost = loss(s)
        best = torch.where(cost < error, s, best)
        error = torch.minimum(error, cost)
    for s in extra:
        s = torch.where(s > 0, s, best)
        cost = loss(s)
        best = torch.where(cost < error, s, best)
        error = torch.minimum(error, cost)
    active = ceiling >= floor
    for _ in range(refine):
        q = quant(x / best[:, None]).double()
        d = (xd - q * best[:, None]).abs()
        if p < 2:
            d = d.clamp_min(1e-30)
        wq = q * h * d.pow(p - 2)
        den = (q * wq).sum(1)
        s = ((xd * wq).sum(1) / den).float().clamp(min=floor, max=ceiling)
        s = torch.where(active & (den > 0), s, best)
        cost = loss(s)
        active &= cost < error
        if not bool(active.any()):
            break
        best = torch.where(active, s, best)
        error = torch.where(active, cost, error)
    return best, error


def _fp4(x, h, src, flags, p, alpha, steps, refine):
    p = p if p > 0 else 3.0
    alpha = alpha if alpha > 0 else 0.35
    peak = x.abs().amax(1)
    base = peak / 6
    cuts = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    levels = x.new_tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    upper = src is None and not flags & LOWER_TIES

    def magnitude(z):
        return torch.bucketize(z.abs(), cuts, right=upper)

    def quant(z):
        return levels[magnitude(z)].copysign(z)

    extra = []
    if flags & MAXABS_ONLY:
        steps, refine = 1, 0
    elif src is not None:
        if flags & RETAIN_G32_GRID:
            floor = (base.double() * alpha).float().clamp_min(1e-30)
            extra.extend((base * (i / 32)).maximum(floor) for i in range(31, 15, -1))
        extra.extend(src.unbind(1))
    elif flags & AUTO_G32_PEAKS:
        extra.extend((x.reshape(-1, 8, 32).abs().amax(2) / 6).unbind(1))
    s, _ = _fit(
        x,
        h,
        base,
        alpha,
        steps if steps > 0 else 20,
        refine if refine >= 0 else (6 if p == 2 else 4),
        p,
        quant,
        extra=extra,
        upper=1.15,
        fp4=True,
    )
    s = torch.where(peak == 0, 1.0, s)
    z = x / s[:, None]
    b = magnitude(z).byte() | ((z < 0).byte() << 3)
    return b[:, ::2] | (b[:, 1::2] << 4), s, quant(z)


def _integer(x, h, packed, flags, lp, alpha, steps, refine):
    hi = 7 if packed else 127
    sym = bool(flags & SYMMETRIC)
    lo = -hi - int(not sym)
    fast = not packed or flags & MAXABS_ONLY
    p = lp if lp > 0 else 3.0 if x.size(1) <= 2048 else 3.5 if x.size(1) <= 8192 else 4.0
    if fast:
        p, steps, refine = 2.0, 1, 0
    if not fast and lp <= 0 and flags & AUTO_HEAVY_TAIL_BUMP and p < 4:
        bump = _eta(x) > 2.2
        if bool(bump.any()):
            parts = [
                _integer(x[mask], h, packed, flags, exponent, alpha, steps, refine)
                for mask, exponent in ((~bump, p), (bump, p + 0.5))
            ]
            order = torch.cat([mask.nonzero().flatten() for mask in (~bump, bump)]).argsort()
            return tuple(torch.cat(pair)[order] for pair in zip(*parts))
    alpha = alpha if alpha > 0 else 0.5 if p >= 3 else 0.3
    steps = steps if steps > 0 else 16 if p >= 3 else 24
    refine = refine if refine >= 0 else 4

    def quant(z):
        return z.round().clamp(lo, hi)

    def search(v):
        base = torch.maximum(v.amax(1) / hi, v.amin(1) / lo).clamp_min(2.0**-149)
        return _fit(v, h, base, alpha, steps, refine, p, quant)

    s, err = search(x)
    if not sym and flags & ALLOW_NEG_SCALE:
        neg, cost = search(-x)
        better = cost < err
        # Opposite orientations with the same scale differ only at the
        # asymmetric end points. Compare those terms directly when a
        # reduction could reorder a mathematically tied pair of peaks.
        tied = (s == neg) & torch.isclose(cost, err, rtol=1e-12, atol=0.0)
        if tied.any():
            v = x[tied]
            a = s[tied, None]
            dpos = (v.double() - a * quant(v / a).double()).abs().pow(p)
            dneg = (v.double() + a * quant(-v / a).double()).abs().pow(p)
            better[tied] = ((dneg - dpos) * h).sum(1) < 0
        s = torch.where(better, -neg, s)
    q = quant(x / s[:, None])
    s = torch.where(x.abs().amax(1) == 0, 0.0, s)
    codes = q.to(torch.int8)
    if packed:
        b = codes.byte() & 15
        codes = b[:, ::2] | (b[:, 1::2] << 4)
    return codes, s, q


def _ceil_bf16(x):
    rounded = x.float().bfloat16().float()
    return (rounded.view(torch.int32) + ((rounded.double() < x).int() << 16)).view(
        torch.float32
    )


def _fp8(x, phase, src, fp32=False, mx=False):
    peak = x.abs().amax(1)
    raw = peak.double() / 448.0
    safe = raw.clamp_min(2.0 ** (-127 if mx else -126))
    pow2 = torch.exp2(safe.log2().ceil()).float()

    def quant(s):
        return (x / s[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)

    if not phase:
        s = (
            raw.float().clamp_min(2.0**-149)
            if fp32
            else raw.float().bfloat16().float().clamp_min(2.0**-133)
        )
    elif phase == 1:
        s = pow2
    else:
        s = _ceil_bf16(raw).clamp_min(2.0**-133)

        def loss(t):
            return (x - quant(t).double() * t[:, None]).square().sum(1)

        error = loss(s)
        for source in (None, *src.unbind(1)):
            t = pow2
            if source is not None:
                base = torch.where(source > 0, source, 1.0).double()
                t = _ceil_bf16(base * torch.exp2((raw / base).log2().ceil()))
                t = torch.where((source > 0) & (peak > 0), t, s)
            cost = loss(t)
            s = torch.where(cost < error, t, s)
            error = torch.minimum(cost, error)
    b = quant(s).view(torch.uint8)
    b[peak == 0] = 0
    return b, torch.where(peak == 0, 0.0, s), b.view(torch.float8_e4m3fn).float()


def _group_search(x, bits):
    """Independent exhaustive reference. Enumerate magnitudes in tie priority order."""
    limit = 1 << (bits - 1)
    candidates = np.arange(1, 0x7C00, dtype=np.uint16).view(np.float16).astype(np.float64)
    if not x.any():
        return np.zeros(len(x), np.int8), 0.0
    best, scale = np.inf, 0.0
    for sign in (1, -1):
        y = sign * x
        for start in range(0, len(candidates), 2048):
            a = candidates[start : start + 2048, None]
            q = np.rint(y / a).clip(-limit, limit - 1)
            costs = np.square(y - q * a)
            while costs.shape[1] > 1:
                costs = costs[:, ::2] + costs[:, 1::2]
            i = costs.argmin()
            if costs[i, 0] < best:
                best, scale = costs[i, 0], sign * a[i, 0]
    return np.rint(x / scale).clip(-limit, limit - 1).astype(np.int8), scale


def _stored_search(x, d, nf4):
    table = np.array(NF4_CODEBOOK if nf4 else [0, 0.5, 1, 1.5, 2, 3, 4, 6])
    cuts = (table[1:] + table[:-1]) * 0.5
    candidates = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
    values = x.double().numpy() * d
    target = values if nf4 else np.abs(values)
    loss = np.full(len(x), np.inf)
    scales = np.zeros(len(x), np.uint8)
    codes = np.zeros_like(target, dtype=np.uint8)
    for word in range(1, 127):
        s = candidates[word]
        boundaries = cuts * s
        index = np.searchsorted(boundaries, target)
        if not nf4:
            odd = np.minimum(index, 6)
            index += ((index & 1) != 0) & (target == boundaries[odd])
        errors = np.square(target - table[index] * s)
        for half in (8, 4, 2, 1):
            errors = errors[:, :half] + errors[:, half:]
        better = errors[:, 0] < loss
        loss[better] = errors[better, 0]
        scales[better] = word
        codes[better] = index[better]
    zero = ~(target != 0).any(1)
    scales[zero] = 0
    codes[zero] = 7 if nf4 else 0
    y = table[codes] * candidates[scales, None] / d
    if not nf4:
        codes[~zero] |= np.signbit(values[~zero]).astype(np.uint8) << 3
        y = np.copysign(y, values)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    return torch.from_numpy(packed), torch.from_numpy(scales), torch.from_numpy(y)


def _portable(
    kind,
    weight,
    codes,
    scales,
    h,
    src,
    flags,
    lp,
    alpha,
    steps,
    refine,
    phase,
    block_rows,
    divisor,
    bits,
    threshold,
    percentiles,
):
    """CPU reference used when no compiler is installed. Bound workspace by chunk."""
    n, k = weight.shape[-2:]
    if (
        kind == "stored_scale"
        and src is not None
        and not bool((torch.isfinite(src) & (src > 0)).all())
    ):
        raise ValueError("matrix divisors must be positive finite")
    totals = [0.0] * 7
    etas, chops = [], []

    def record(x, y):
        if threshold < 0:
            return
        if not x.numel():
            etas.append(torch.zeros(1))
            chops.append(torch.zeros(1))
            return
        v, y = x.double(), y.double()
        err = (v - y).square()
        relative = torch.where(v != 0, ((v - y) / v).abs(), 0.0)
        top = v.abs() >= threshold
        stats = (
            v.square().sum(),
            err.sum(),
            y.square().sum(),
            (v * y).sum(),
            relative.max(),
            v[top].square().sum(),
            err[top].sum(),
        )
        for i, value in enumerate(stats):
            totals[i] = max(totals[i], value.item()) if i == 4 else totals[i] + value.item()
        etas.append(_eta(x))
        chops.append(relative.gather(1, x.abs().argmax(1, keepdim=True)).flatten().float())

    def checked(x):
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"{kind} source contains NaN or infinity")
        return x.float()

    if kind == "fp8_block128":
        for row in range(0, n, 128):
            for col in range(0, k, 128):
                region = (slice(row, row + 128), slice(col, col + 128))
                x = checked(weight[region]).reshape(1, -1)
                b, s, q = _fp8(x, phase, None, fp32=scales.dtype == torch.float32)
                codes[region] = b.view(128, 128)
                scales[row // 128, col // 128] = s[0]
                record(x, q * s[:, None])
    elif kind == "grouped_fp16":
        size = 32 if bits == 8 else 64
        for row in range(n):
            for i in range(scales.shape[1]):
                group = slice(i * size, (i + 1) * size)
                x = checked(weight[row, group])
                buf = np.zeros(size, np.float64)
                buf[: len(x)] = x.numpy()
                b, s = _group_search(buf, bits)
                codes[row, group] = torch.from_numpy(b)
                scales[row, i] = float(s)
                record(x[None], codes[row, group][: len(x)].float()[None] * float(s))
    else:
        size = {"fp4_g256": 256, "mxfp8": 32, "stored_scale": 16}.get(kind, k)
        values = weight.view(-1, size)
        chunk = 1024 if kind == "stored_scale" else max(1, (1 << 20) // size)
        if h is not None:
            h = h.double()
        for start in range(0, len(values), chunk):
            part = slice(start, start + chunk)
            x = checked(values[part])
            index = torch.arange(start, start + len(x))
            if kind == "fp4_g256":
                weights = 1 if h is None else h.view(-1, 256)[index % (k // 256)]
                extra = None if src is None else src.view(-1, 8)[part]
                b, s, q = _fp4(x, weights, extra, flags, lp, alpha, steps, refine)
            elif kind == "fp8_row":
                b, s, q = _fp8(x, phase, None if src is None else src[index // block_rows])
            elif kind == "mxfp8":
                b, s, q = _fp8(x, 1, None, mx=True)
            elif kind == "stored_scale":
                d = (
                    divisor
                    if src is None
                    else src[index // (n * k // 16)].double().numpy()[:, None]
                )
                b, s, y = _stored_search(x, d, flags & NF4)
            else:
                b, s, q = _integer(
                    x,
                    1 if h is None else h,
                    kind == "int4_row",
                    flags,
                    lp,
                    alpha,
                    steps,
                    refine,
                )
            codes.view(len(values), -1)[part] = b
            if kind != "stored_scale":
                y = q * s[:, None]
            if kind == "mxfp8":
                s = s.clamp_min(2.0**-127).log2() + 127
            scales.view(-1)[part] = s
            record(x, y)
    if threshold >= 0:
        return _diagnostics(totals, threshold, torch.cat(etas), torch.cat(chops), percentiles)
