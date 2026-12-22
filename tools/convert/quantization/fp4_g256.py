"""Least-squares E2M1 quantization with one FP32 scale per 256-element K group."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Fp4G256Words:
    codes: torch.Tensor
    scales: torch.Tensor


def quantize_fp4_g256(
    weight: torch.Tensor,
    source_scales: torch.Tensor | None = None,
) -> Fp4G256Words:
    """Minimize reconstruction error over clipped peaks and optional MXFP4 scales.

    source_scales contains decoded multipliers [N,K/32], not UE8M0 words.
    With no stored scales, each G32 peak supplies its own max-abs candidate.
    Ties between E2M1 codes select the lower magnitude as in the original packer.
    """
    if weight.dtype not in (torch.bfloat16, torch.float32) or weight.dim() != 2:
        raise TypeError("FP4 G256 source must be a rank-two BF16 or FP32 tensor")
    n, k = weight.shape
    if n <= 0 or k <= 0 or k % 256:
        raise ValueError("FP4 G256 source requires positive N and K divisible by 256")
    device = weight.device
    groups = weight.detach().float().reshape(-1, 256)
    if source_scales is not None:
        if source_scales.shape != (n, k // 32) or not source_scales.is_floating_point():
            raise ValueError("MXFP4 source scales require decoded [N,K/32] multipliers")
        source_scales = source_scales.to(device=device, dtype=torch.float32).reshape(-1, 8)

    levels = groups.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    thresholds = (levels[1:] + levels[:-1]) * 0.5
    grid = torch.arange(32, 15, -1, device=device, dtype=torch.float32) / 32
    scales = groups.new_empty(groups.size(0))
    codes = torch.empty_like(groups, dtype=torch.uint8)
    # For adjacent levels a,b the squared-error reduction on crossing the
    # midpoint t = s*(a+b)/2 is 2*s*(b-a)*max(x-t,0). Sum the seven reductions
    # from the zero reconstruction using sorted magnitudes and prefix sums.
    # Only the winning candidate needs a full set of 256 codes.
    delta = levels.diff()
    for begin in range(0, groups.size(0), 4096):
        block = groups[begin : begin + 4096]
        mag = block.abs()
        peaks = mag.reshape(-1, 8, 32).amax(-1) / 6
        extra = peaks if source_scales is None else source_scales[begin : begin + len(block)]
        candidates = torch.cat((peaks.amax(-1, keepdim=True) * grid, extra), dim=1)
        ordered = mag.sort(dim=1).values
        prefix = torch.nn.functional.pad(ordered.cumsum(1, dtype=torch.float64), (1, 0))
        edges = candidates.unsqueeze(-1) * thresholds
        indices = torch.searchsorted(ordered, edges.flatten(1), right=True)
        tail = (prefix[:, -1:] - prefix.gather(1, indices)).reshape_as(edges)
        excess = tail - (256 - indices.reshape_as(edges)) * edges.double()
        gain = (excess * delta).sum(-1) * candidates
        best = candidates.gather(1, gain.argmax(1, keepdim=True))
        scales[begin : begin + len(block)] = best.squeeze(1)
        norm = mag / torch.where(best > 0, best, 1.0)
        digits = torch.bucketize(norm, thresholds).byte()
        codes[begin : begin + len(block)] = digits | ((block < 0).byte() << 3)
    nibbles = codes.reshape(n, k // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous().cpu()
    return Fp4G256Words(packed, scales.reshape(n, k // 256).cpu())
