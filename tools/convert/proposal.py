"""Quantized proposal heads with full or frequency-selected vocabulary domains."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import Parameter
from .recipe import Recipe
from .sources.logical import array_source, gather_source


def select_shortlist(total: np.ndarray, n: int, force_include=()) -> np.ndarray:
    counts = np.asarray(total, dtype=np.int64)
    if counts.ndim != 1 or not 0 < n <= counts.size:
        raise ValueError("shortlist size is outside the frequency domain")
    order = np.argsort(-counts, kind="stable")
    forced = np.array(
        sorted({int(i) for i in force_include if 0 <= int(i) < counts.size}),
        dtype=np.int64,
    )
    if forced.size >= n:
        return np.ascontiguousarray(
            forced[np.argsort(-counts[forced], kind="stable")][:n]
        )
    forced_set = set(forced.tolist())
    wanted = n - forced.size
    picked = []
    for token_id in order.tolist():
        if token_id not in forced_set:
            picked.append(token_id)
            if len(picked) == wanted:
                break
    selected = np.concatenate((np.asarray(picked, dtype=np.int64), forced))
    return np.ascontiguousarray(selected[np.argsort(-counts[selected], kind="stable")])


def add_proposal(
    recipe: Recipe,
    *,
    ranking: str | Path | None = None,
    rows: int | None = 131072,
    source=None,
    format="q4_g64_fp16",
) -> None:
    """Use all rows when rows is None, or select a shortlist from explicit counts."""
    model = recipe.model
    if "proposal/head" in model.parameters:
        raise ValueError("proposal head already configured")
    inputs = tuple(
        component + "/final_hidden"
        for component in ("mtp", "dflash", "dflash2", "dspark")
        if component in model.components
    )
    if not inputs:
        raise ValueError("proposal head requires mtp, dflash, dflash2 or dspark")
    if source is None:
        selections = recipe.selections["text/output_head"]
        if len(selections) != 1:
            raise ValueError(
                "provide a proposal source when the main head uses split sources"
            )
        source = selections[0].source
    ids = None
    if rows is not None:
        if ranking is None:
            raise ValueError("indexed proposal requires --ranking PATH with int64 vocabulary counts")
        ranking = Path(ranking)
        if not ranking.is_file():
            raise ValueError(f"indexed proposal requires an existing --ranking file: {ranking}")
        vocab = model.config["vocab_size"]
        size = ranking.stat().st_size
        if size == 0 or size % (vocab * 8):
            raise ValueError("ranking must contain complete int64 vocabulary rows")
        total = np.fromfile(ranking, dtype="<i8", count=vocab)
        selected = select_shortlist(
            total[: model.token_count], rows, model.special_token_ids
        )
        ids = torch.from_numpy(selected).to(torch.int32)
    head = source if ids is None else gather_source(source, ids)
    model.components["text"]["proposal"] = (
        {"domain": "full"} if ids is None else {"domain": "indexed", "rows": rows}
    )
    model.add(
        Parameter(
            "proposal/head", head.shape, head, inputs=inputs, residency="proposal"
        )
    )
    recipe.add_parameter("proposal/head")
    row_fp8 = format == "fp8_e4m3fn_row_bf16"
    recipe.assign(
        "proposal/head",
        format=format,
        method="quantize_fp8_row" if row_fp8 else "quantize_grouped",
        activation_policy="AllowA8" if row_fp8 else "A16Only",
    )
    if ids is not None:
        model.add(
            Parameter(
                "proposal/token_ids",
                (rows,),
                array_source(ids, f"shortlist({ranking})"),
                direct_format="int32",
                residency="proposal",
            )
        )
        recipe.add_parameter("proposal/token_ids")


def add_official_proposal(
    recipe: Recipe, *, ranking: str | Path | None = None, rows: int | None = 131072
) -> None:
    if recipe.model.proposal_domain == "full":
        rows = None
    elif recipe.model.proposal_domain == "indexed":
        if rows is None:
            raise ValueError("indexed proposal requires a shortlist size")
    else:
        raise ValueError("unknown architecture proposal domain")
    add_proposal(
        recipe,
        ranking=ranking,
        rows=rows,
        source=recipe.model.parameters["text/output_head"].source,
        format=recipe.provenance.get("default_proposal_format", "q4_g64_fp16"),
    )
