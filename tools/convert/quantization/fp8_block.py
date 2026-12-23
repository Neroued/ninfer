"""E4M3FN encoding with one BF16 or FP32 multiplier per 128-by-128 block."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .fp8_row import quantize_fp32_rows
from .lp_quant import QuantDiagnostics, _eta, _p95, estimate_top01_threshold


@dataclass(frozen=True, slots=True)
class BlockScaledFp8Words:
    codes: torch.Tensor
    scales: torch.Tensor


def _fp32_block_diagnostics(
    groups: torch.Tensor,
    words: torch.Tensor,
    scales: torch.Tensor,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> QuantDiagnostics:
    threshold = (
        estimate_top01_threshold(groups) if top01_threshold is None else float(top01_threshold)
    )
    v = groups.double()
    y = (words.view(torch.float8_e4m3fn).float() * scales[:, None]).double()
    err = (v - y).square()
    relative = torch.where(v != 0, ((v - y) / v).abs(), 0.0)
    top = (v.abs() >= threshold) & (threshold >= 0)
    eta = _eta(groups)
    chop = relative.gather(1, groups.abs().argmax(1, keepdim=True)).flatten().float()
    return QuantDiagnostics(
        signal=v.square().sum().item(),
        noise=err.sum().item(),
        reconstructed=y.square().sum().item(),
        dot=(v * y).sum().item(),
        max_relative=relative.max().item() if relative.numel() else 0.0,
        top01_ref_sq=v[top].square().sum().item(),
        top01_err_sq=err[top].sum().item(),
        top01_threshold=threshold,
        unit_eta=eta,
        unit_peak_chop=chop,
        eta_p95=_p95(eta) if compute_percentiles else 0.0,
        peak_chop_p95=_p95(chop) if compute_percentiles else 0.0,
    )


def quantize_blocks(
    weight: torch.Tensor,
    *,
    scale_format: str = "bf16",
    phase_mode: str = "maxabs",
    return_diagnostics: bool = False,
    top01_threshold: float | None = None,
    compute_percentiles: bool = True,
) -> BlockScaledFp8Words | tuple[BlockScaledFp8Words, QuantDiagnostics]:
    """Encode BF16/FP32 ``[N,K]`` values; both axes contain complete 128 tiles."""

    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.dim() != 2:
        raise TypeError("block FP8 source must be a rank-two BF16 or FP32 tensor")
    n, k = weight.shape
    if n <= 0 or k <= 0 or n % 128 or k % 128:
        raise ValueError("block FP8 source dimensions must be positive multiples of 128")
    rows, columns = n // 128, k // 128
    groups = (
        weight.detach()
        .float()
        .reshape(rows, 128, columns, 128)
        .permute(0, 2, 1, 3)
        .reshape(rows * columns, 128 * 128)
    )
    if scale_format not in ("bf16", "fp32"):
        raise ValueError("FP8 block scale_format must be bf16 or fp32")
    if phase_mode not in ("maxabs", "pow2", "pow2_zero_clip"):
        raise ValueError("FP8 block phase_mode must be maxabs or pow2")
    diag = None
    if scale_format == "fp32" and phase_mode == "maxabs":
        peak = groups.abs().amax(1)
        if not bool(torch.isfinite(peak).all()):
            raise ValueError("FP8 block source contains NaN or infinity")
        scales = torch.where(peak == 0, 0.0, (peak / 448).clamp_min(2.0**-149))
        z = groups / torch.where(scales > 0, scales, 1.0)[:, None]
        words = z.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        words[peak == 0] = 0
        if return_diagnostics:
            diag = _fp32_block_diagnostics(
                groups, words, scales, top01_threshold, compute_percentiles
            )
    else:
        encoded = quantize_fp32_rows(
            groups,
            phase_mode=phase_mode,
            return_diagnostics=return_diagnostics,
            top01_threshold=top01_threshold,
            compute_percentiles=compute_percentiles,
        )
        if return_diagnostics:
            encoded, diag = encoded
        words = encoded.codes
        scales = encoded.scales.float() if scale_format == "fp32" else encoded.scales
    codes = words.reshape(rows, columns, 128, 128).permute(0, 2, 1, 3).reshape(n, k)
    result = BlockScaledFp8Words(codes, scales.reshape(rows, columns))
    return (result, diag) if return_diagnostics else result
