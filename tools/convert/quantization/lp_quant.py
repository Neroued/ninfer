"""Standalone quantizer ABI, device dispatch and portable mathematical reference."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import importlib
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import warnings

import torch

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


def _build(compiler: str, arch: str | None) -> Path:
    cuda = arch is not None
    source = _ROOT / ("lp_quant.cu" if cuda else "lp_quant.cpp")
    options = ["-O3", "-std=c++17", "-shared"]
    if cuda:
        # Keep subnormal input, scale and reciprocal semantics despite fast math.
        options += ["--use_fast_math", "--ftz=false", f"-arch=sm_{arch}", "-Xcompiler", "-fPIC"]
        target = arch
    else:
        options += [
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
    key.update(source.read_bytes())
    key.update((_ROOT / "lp_quant_abi.h").read_bytes())
    cache = Path.home() / ".cache/ninfer/quant_backends"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"lp_quant_{arch or 'cpu'}_{key.hexdigest()[:24]}.so"
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            output = Path(temp) / path.name
            subprocess.run([compiler, *options, str(source), "-o", str(output)], check=True)
            output.replace(path)
    return path


def _bind(path, cuda):
    lib = ct.CDLL(str(path))
    for name, result in (
        ("abi_version", ct.c_uint32),
        ("memory_space", ct.c_int32),
        ("backend_name", ct.c_char_p),
    ):
        fn = getattr(lib, "ninfer_lp_quant_" + name)
        fn.argtypes, fn.restype = [], result
        if name == "abi_version" and fn() != 1:
            raise RuntimeError(f"{path} requires quantization ABI version 1")
    if lib.ninfer_lp_quant_memory_space() != int(cuda):
        raise RuntimeError(f"{path} has incompatible quantization memory space")
    ptr, i, f, size = ct.c_void_p, ct.c_int32, ct.c_float, ct.c_int64
    for name, args in {
        "fp4_g256": [ptr, ptr, f, f, i, i],
        "int4_row": [ptr, f, f, i, i],
        "int8_row": [],
        "fp8_row": [i, ptr, i, i],
    }.items():
        fn = getattr(lib, "ninfer_quant_" + name)
        fn.argtypes = [ptr, i, size, size, *args, i, ptr, ptr, ct.POINTER(_Buffers), ptr]
        fn.restype = i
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
    warnings.warn(f"No native compiler for {device}, using PyTorch", RuntimeWarning)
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
    moments_only=False,
    top01_threshold=None,
    compute_percentiles=True,
):
    """Run the ABI on the input device. Return codes, scales and optional statistics."""
    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.ndim != 2:
        raise TypeError(f"{kind} source must be a rank-two BF16 or FP32 tensor")
    n, k = weight.shape
    alignment = {"fp4_g256": 256, "int4_row": 2, "int8_row": 1, "fp8_row": 1}[kind]
    if n <= 0 or k <= 0 or k % alignment:
        raise ValueError(f"{kind} requires positive N and K divisible by {alignment}")
    if not math.isfinite(lp) or not math.isfinite(min_alpha) or min_alpha > 1:
        raise ValueError("lp and min_alpha must be finite and min_alpha <= 1")
    x = weight.detach().contiguous()
    dev = x.device
    h = _aux(channel_weights, (k,), dev, "channel_weights", positive=True)
    src = None
    phase = 0
    if kind == "fp4_g256":
        src = _aux(source_scales, (n, k // 32), dev, "source_scales")
        args = [_ptr(src), _ptr(h), lp, min_alpha, grid_steps, refine_steps]
    elif kind == "int4_row":
        args = [_ptr(h), lp, min_alpha, grid_steps, refine_steps]
    elif kind == "int8_row":
        args = []
    else:
        if phase_mode not in PHASES:
            raise ValueError(f"unknown FP8 phase_mode {phase_mode}")
        phase = PHASES[phase_mode]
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

    if return_diagnostics:
        if top01_threshold is None:
            threshold = estimate_top01_threshold(x)
        else:
            threshold = float(top01_threshold)
            if not math.isfinite(threshold) or threshold < 0.0:
                raise ValueError("top01_threshold must be nonnegative and finite")
    else:
        threshold = -1.0
    backend = get_backend(dev)
    if backend is None:
        return _portable(
            kind,
            x,
            h,
            src,
            flags,
            lp,
            min_alpha,
            grid_steps,
            refine_steps,
            phase,
            src_block_rows,
            threshold,
            return_diagnostics,
            moments_only,
            compute_percentiles,
        )
    codes = torch.empty(
        (n, k // 2 if alignment > 1 else k),
        device=dev,
        dtype=torch.int8 if kind == "int8_row" else torch.uint8,
    )
    scales = torch.empty(
        (n, k // 256) if kind == "fp4_g256" else (n,),
        device=dev,
        dtype=torch.bfloat16 if kind == "fp8_row" else torch.float32,
    )
    buffers = None
    if return_diagnostics or moments_only:
        moments = _Moments()
        eta = chop = None
        if return_diagnostics:
            eta = torch.empty(scales.numel(), device=dev, dtype=torch.float32)
            chop = torch.empty_like(eta)
        buffers = _Buffers(ct.pointer(moments), _ptr(eta), _ptr(chop), threshold)

    fn = getattr(backend, "ninfer_quant_" + kind)
    params = [
        x.data_ptr(),
        int(x.dtype == torch.bfloat16),
        n,
        k,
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
    if status:
        raise RuntimeError(
            f"{backend.ninfer_lp_quant_backend_name().decode()} {kind} failed ({status})"
        )
    stats = None
    if buffers is not None:
        values = tuple(getattr(moments, field) for field, _ in moments._fields_)
        stats = (
            QuantDiagnostics(
                *values,
                threshold,
                eta,
                chop,
                _p95(eta) if compute_percentiles else 0.0,
                _p95(chop) if compute_percentiles else 0.0,
            )
            if return_diagnostics
            else values[:5]
        )
    return codes, scales, stats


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
        s = torch.where(cost < err, -neg, s)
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


def _fp8(x, phase, src):
    peak = x.abs().amax(1)
    raw = peak.double() / 448.0
    safe = raw.clamp_min(2.0**-126)
    pow2 = torch.exp2(safe.log2().ceil()).float()

    def quant(s):
        return (x / s[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)

    if not phase:
        s = raw.float().bfloat16().float().clamp_min(2.0**-133)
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
    return b, torch.where(peak == 0, 0.0, s).bfloat16(), b.view(torch.float8_e4m3fn).float()


def _portable(
    kind,
    weight,
    h,
    src,
    flags,
    lp,
    alpha,
    steps,
    refine,
    phase,
    block_rows,
    threshold,
    diagnostics,
    moments_only,
    compute_percentiles=True,
):
    n, k = weight.shape
    fp4 = kind == "fp4_g256"
    values = weight.view(-1, 256 if fp4 else k)
    chunk = max(1, (1 << 20) // values.size(1))
    if h is not None:
        h = h.double()
    codes, scales, etas, chops = [], [], [], []
    totals = [0.0] * 7
    for start in range(0, len(values), chunk):
        x = values[start : start + chunk].float()
        if not bool(torch.isfinite(x).all()):
            raise ValueError(f"{kind} source contains NaN or infinity")
        index = torch.arange(start, start + len(x), device=x.device)
        if fp4:
            weights = 1 if h is None else h.reshape(-1, 256)[index % (k // 256)]
            extra = None if src is None else src.view(-1, 8)[start : start + len(x)]
            b, s, q = _fp4(x, weights, extra, flags, lp, alpha, steps, refine)
        elif kind == "fp8_row":
            b, s, q = _fp8(x, phase, None if src is None else src[index // block_rows])
        else:
            b, s, q = _integer(
                x, 1 if h is None else h, kind == "int4_row", flags, lp, alpha, steps, refine
            )
        codes.append(b)
        scales.append(s)
        if diagnostics or moments_only:
            y = (q * s.float()[:, None]).double()
            v = x.double()
            err = (v - y).square()
            relative = torch.where(v != 0, ((v - y) / v).abs(), 0.0)
            top = (v.abs() >= threshold) & (threshold >= 0)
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
            if diagnostics:
                etas.append(_eta(x))
                chops.append(
                    relative.gather(1, x.abs().argmax(1, keepdim=True)).flatten().float()
                )
    result = tuple(totals[:5]) if moments_only else None
    if diagnostics:
        eta, chop = torch.cat(etas), torch.cat(chops)
        result = QuantDiagnostics(
            *totals,
            threshold,
            eta,
            chop,
            _p95(eta) if compute_percentiles else 0.0,
            _p95(chop) if compute_percentiles else 0.0,
        )
    return (
        torch.cat(codes).view(n, -1),
        torch.cat(scales).view((n, -1) if fp4 else (n,)),
        result,
    )
