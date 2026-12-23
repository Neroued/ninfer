"""Max-abs and least-squares E2M1 quantization with one FP32 scale per 256-element K group."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import warnings

import torch


@dataclass(frozen=True, slots=True)
class Fp4G256Words:
    codes: torch.Tensor
    scales: torch.Tensor
    # Optional native reductions: signal, noise, reconstructed power, dot, max relative error.
    moments: tuple[float, float, float, float, float] | None = None


# Midpoints between E2M1 magnitudes {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}.
_E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _validate(weight: torch.Tensor) -> None:
    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.dim() != 2:
        raise TypeError("FP4 G256 source must be a rank-two BF16 or FP32 tensor")
    n, k = weight.shape
    if n <= 0 or k <= 0 or k % 256:
        raise ValueError("FP4 G256 source requires positive N and K divisible by 256")


def quantize_fp4_g256_maxabs(weight: torch.Tensor) -> Fp4G256Words:
    """Quantize a 2D [N, K] BF16/FP32 matrix into packed E2M1 codes and FP32 K256 scales."""

    _validate(weight)
    n, k = weight.shape
    groups = weight.detach().float().reshape(n, k // 256, 256)
    amax = groups.abs().amax(dim=-1)
    scales = amax / 6.0
    inv_scale = torch.where(scales > 0.0, 1.0 / scales, torch.zeros_like(scales))
    norm = groups * inv_scale.unsqueeze(-1)
    sign_bit = (norm < 0.0).to(torch.uint8) << 3
    mag = norm.abs()
    idx = torch.zeros(mag.shape, dtype=torch.uint8, device=mag.device)
    for t in _E2M1_THRESHOLDS:
        idx += (mag > t).to(torch.uint8)
    nibbles = (sign_bit | idx).reshape(n, k // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous().cpu()
    return Fp4G256Words(packed, scales.to(torch.float32).contiguous().cpu())


@lru_cache(maxsize=1)
def _cpu_module():
    try:
        from torch.utils.cpp_extension import load

        return load(
            name="ninfer_fp4_g256_mse",
            sources=[str(Path(__file__).with_name("fp4_g256_mse.cpp"))],
            extra_cflags=["-O3", "-fopenmp", "-march=native", "-ffp-contract=off"],
            extra_ldflags=["-fopenmp"],
            with_cuda=False,
            verbose=False,
        )
    except (ImportError, OSError, RuntimeError) as error:
        warnings.warn(
            f"FP4 G256 OpenMP unavailable, using PyTorch: {error}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


def quantize_fp4_g256(
    weight: torch.Tensor,
    source_scales: torch.Tensor | None = None,
    *,
    channel_weights: torch.Tensor | None = None,
) -> Fp4G256Words:
    """Fit E2M1 with eight decoded G32 multipliers per group.

    If no original scales are available, use each G32 peak divided by six.
    """
    if source_scales is None:
        _validate(weight)
        groups = weight.detach().float().reshape(weight.shape[0], -1, 32)
        source_scales = groups.abs().amax(-1) / 6
    return quantize_fp4_g256_mse(
        weight, source_scales=source_scales, channel_weights=channel_weights
    )


def quantize_fp4_g256_mse(
    weight: torch.Tensor,
    *,
    channel_weights: torch.Tensor | None = None,
    source_scales: torch.Tensor | None = None,
) -> Fp4G256Words:
    """Minimize weighted L2 over clipped peaks, optional G32 scales and six refinements."""
    _validate(weight)
    if source_scales is not None:
        n, k = weight.shape
        if source_scales.shape != (n, k // 32) or not source_scales.is_floating_point():
            raise ValueError("source_scales requires decoded [N,K/32] multipliers")
        source_scales = source_scales.detach().to(weight.device, torch.float32).contiguous()
        if not bool((torch.isfinite(source_scales) & (source_scales >= 0)).all()):
            raise ValueError("source_scales must be nonnegative and finite")
    if channel_weights is not None:
        if channel_weights.dtype != torch.float32 or channel_weights.shape != (
            weight.shape[1],
        ):
            raise TypeError("channel_weights must be a rank-one FP32 tensor of length K")
        channel_weights = channel_weights.detach().to(weight.device).contiguous()
        if not bool((torch.isfinite(channel_weights) & (channel_weights > 0)).all()):
            raise ValueError("channel_weights must be positive and finite")

    weight = weight.detach().float().contiguous()
    if weight.device.type == "cpu" and (module := _cpu_module()) is not None:
        return Fp4G256Words(*module.quantize(weight, channel_weights, source_scales))
    return _quantize_mse_torch(weight, channel_weights, source_scales)


def _quantize_mse_torch(weight, channel_weights, source_scales):
    min_alpha, grid_steps, refine_steps = 0.45, 16, 6
    upper_ties = source_scales is None
    n, k = weight.shape
    groups = weight.reshape(-1, 256)
    codes = weight.new_empty((len(groups), 128), dtype=torch.uint8)
    scales = weight.new_empty(len(groups))
    boundaries = weight.new_tensor(_E2M1_THRESHOLDS)
    levels = weight.new_tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64
    )
    step = (1.0 - min_alpha) / (grid_steps - 1)
    grid = [1.0 - i * step for i in range(1, grid_steps - 1)] + [min_alpha]
    if source_scales is not None:
        grid.extend(i / 32 for i in range(31, 15, -1))
    if channel_weights is not None:
        channel_weights = channel_weights.reshape(-1, 256).double()

    for begin in range(0, len(groups), 4096):
        end = min(begin + 4096, len(groups))
        values = groups[begin:end]
        absolute = values.abs()
        maximum = absolute.amax(dim=-1)
        if not bool(torch.isfinite(maximum).all()):
            raise ValueError("FP4 G256 source contains NaN or infinity")
        zero = maximum == 0
        s_max = maximum / 6.0
        best = torch.where(zero, 1.0, torch.where(s_max > 0, s_max, 1e-30))
        # Leave representable AbsMax scales below the search floor in contention.
        s_min = (s_max.double() * min_alpha).float().clamp_min_(1e-30)
        upper = (s_max.double() * 1.15).float()

        h = None
        if channel_weights is not None:
            h = channel_weights[
                torch.arange(begin, end, device=weight.device) % (k // 256)
            ]
        absolute64 = absolute.double()

        def quantized(scale):
            return levels[
                torch.bucketize(absolute / scale[:, None], boundaries, right=upper_ties)
            ]

        def error(scale, q):
            residual = (absolute64 - scale.double()[:, None] * q).square_()
            if h is not None:
                residual.mul_(h)
            return residual.sum(dim=-1)

        best_err = error(best, quantized(best))
        for alpha in grid:
            candidate = (s_max.double() * alpha).float().maximum(s_min)
            candidate_err = error(candidate, quantized(candidate))
            better = ~zero & (candidate_err < best_err)
            best = torch.where(better, candidate, best)
            best_err = torch.where(better, candidate_err, best_err)

        if source_scales is not None:
            for candidate in source_scales.view(-1, 8)[begin:end].unbind(1):
                # Zero peaks supply no scale for a nonzero group.
                candidate = torch.where(candidate > 0, candidate, best)
                candidate_err = error(candidate, quantized(candidate))
                better = ~zero & (candidate_err < best_err)
                best = torch.where(better, candidate, best)
                best_err = torch.where(better, candidate_err, best_err)

        active = ~zero & (upper >= s_min)
        for _ in range(refine_steps):
            q = quantized(best)
            weighted_q = q if h is None else q * h
            denominator = (q * weighted_q).sum(dim=-1)
            candidate = ((absolute64 * weighted_q).sum(dim=-1) / denominator).float()
            candidate = candidate.clamp(min=s_min, max=upper)
            active &= denominator > 0
            candidate = torch.where(active, candidate, best)
            candidate_err = error(candidate, quantized(candidate))
            active &= candidate_err < best_err
            if not bool(active.any()):
                break
            best = torch.where(active, candidate, best)
            best_err = torch.where(active, candidate_err, best_err)

        normalized = values / best[:, None]
        sign = (normalized < 0).to(torch.uint8).bitwise_left_shift_(3)
        magnitude = torch.bucketize(
            normalized.abs_(), boundaries, out_int32=True, right=upper_ties
        ).to(torch.uint8)
        nibbles = magnitude.bitwise_or_(sign)
        codes[begin:end] = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
        scales[begin:end] = best

    return Fp4G256Words(codes.reshape(n, k // 2).cpu(), scales.reshape(n, k // 256).cpu())
