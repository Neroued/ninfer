"""Ordered recipe assignment, explicit sharing, and finite parent packing."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from math import prod
from typing import Mapping, Sequence

import torch

from tools.artifact.layouts import BATCHED_BLOCK_SCALE_K16_M128X4_V1, encoded_size
from tools.artifact.formats import (
    DirectFormat,
    Fp8BlockFormat,
    Fp8RowFormat,
    IntRowFormat,
    Nvfp4Format,
    Nf4Format,
    get_format,
)
from tools.artifact.schema import ACTIVATION_POLICIES, TensorSpec
from .methods import (
    SOURCE_CACHE_BYTES,
    AuxiliaryValue,
    MethodInput,
    PrepareRequest,
    PreparedMethod,
    METHODS,
    cast_direct,
    import_encoded,
    quantize_stored_scale,
)
from .model import Model
from .sources.logical import LogicalSource, select_rows


@dataclass(frozen=True, slots=True)
class Selection:
    begin: int
    end: int
    format: str
    layout: str | None
    method: object
    source: LogicalSource
    parameters: dict
    source_origin: int = 0


@dataclass(frozen=True, slots=True)
class WeightJob:
    spec: TensorSpec
    prepared: PreparedMethod
    parameters: tuple[str, ...]
    sources: tuple[str, ...]
    method_name: str
    method_parameters: dict
    placement: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class AuxiliaryReference:
    tensor: str
    begin: int
    end: int


@dataclass(frozen=True, slots=True)
class PreparedRecipe:
    weights: tuple[WeightJob, ...]
    bindings: dict
    uses: tuple[dict, ...]
    auxiliaries: tuple[tuple[TensorSpec, bytes], ...]


def default_layout(format: str, shape: tuple[int, ...] = ()) -> str:
    if format in ("mxfp8", "fp4_e2m1_g256_fp32"):
        return "row_group_scale_v1"
    kind = get_format(format)
    if isinstance(kind, DirectFormat):
        return "contiguous_le_v1"
    if isinstance(kind, (Fp8RowFormat, IntRowFormat)):
        return "row_scale_v1"
    if isinstance(kind, Fp8BlockFormat):
        return "block_scale_m128_k128_v1"
    if isinstance(kind, Nvfp4Format):
        if len(shape) == 3:
            return BATCHED_BLOCK_SCALE_K16_M128X4_V1.name
        return "block_scale_k16_m128x4_v1"
    if isinstance(kind, Nf4Format):
        return "row_paged_g16_4k_v1"
    return "row_split_k128_v1"


def _slice_source(source: LogicalSource, begin: int, end: int) -> LogicalSource:
    if begin == 0 and end == prod(source.shape):
        return source
    width = prod(source.shape[1:]) if source.shape else 1
    if begin % width or end % width or not source.shape:
        raise ValueError("recipe subregions must contain complete leading-axis rows")
    if len(source.shape) == 2:
        return select_rows(source, ((begin // width, end // width),))
    shape = ((end - begin) // width, *source.shape[1:])
    return LogicalSource(
        shape,
        source.label,
        lambda a, b: source.values(begin + a, begin + b),
        encoded_format=source.encoded_format,
        matrix_sources=source.matrix_sources[begin // width : end // width],
    )


def _normalize_parameters(parameters: Mapping[str, object] | None) -> dict:
    if not parameters:
        return {}
    normalized = {}
    for key, value in parameters.items():
        if isinstance(value, torch.Tensor):
            normalized[key] = value.detach().cpu().float().tolist()
        elif isinstance(value, tuple):
            normalized[key] = list(value)
        else:
            normalized[key] = deepcopy(value)
    return normalized


class Recipe:
    """Configuration remains ordinary Python; prepared output contains only data and jobs."""

    def __init__(self, model: Model):
        self.model = model
        self.provenance = {}
        self.selections: dict[str, list[Selection]] = {}
        self.policies = {}
        self.auxiliary_overrides = {}
        self.aliases: dict[str, str] = {}
        self.separate_parameters: set[str] = set()
        self.explicit_groups: list[tuple[tuple[str, ...], tuple[int, ...] | None]] = []
        self.explicit_parents = []
        self.placements = {}
        self.auxiliary_tensors = {}
        self.auxiliary_references = {}
        for parameter in model.parameters.values():
            self.add_parameter(parameter.name)

    def add_parameter(self, name: str) -> None:
        parameter = self.model.parameters[name]
        if name in self.selections:
            raise ValueError(f"recipe already contains {name}")
        self.selections[name] = [
            Selection(
                0,
                prod(parameter.shape),
                parameter.direct_format,
                None,
                cast_direct,
                parameter.source,
                {},
            )
        ]
        for input_name in parameter.inputs:
            self.policies[(name, input_name)] = "A16Only"

    def match(self, selectors: str | Sequence[str]) -> tuple[str, ...]:
        if isinstance(selectors, str):
            selectors = (selectors,)
        if not selectors:
            raise ValueError("recipe selectors must not be empty")
        names = []
        seen = set()
        for selector in selectors:
            matched = (
                [selector]
                if selector in self.selections
                else [name for name in self.selections if fnmatchcase(name, selector)]
            )
            if not matched:
                raise ValueError(
                    f"recipe selector matched no logical parameter: {selector!r}"
                )
            for name in matched:
                if name not in seen:
                    seen.add(name)
                    names.append(name)
        return tuple(names)

    def assign(
        self,
        selectors,
        *,
        format=None,
        layout=None,
        method=None,
        source=None,
        parameters=None,
        activation_policy=None,
        rows=None,
    ) -> None:
        if isinstance(method, str):
            try:
                method = METHODS[method]
            except KeyError as error:
                raise ValueError(f"unknown conversion method {method!r}") from error
        if method is not None and not callable(method):
            raise TypeError("method must be a conversion function")
        for name in self.match(selectors):
            parameter = self.model.parameters[name]
            if source is not None and tuple(source.shape) != parameter.shape:
                raise ValueError(
                    f"{name}: override source shape differs from logical parameter"
                )
            size = prod(parameter.shape)
            begin, end = 0, size
            if rows is not None:
                if len(rows) != 2 or not parameter.shape:
                    raise ValueError(
                        f"{name}: rows requires two bounds and a nonscalar parameter"
                    )
                first, last = rows
                if (
                    type(first) is not int
                    or type(last) is not int
                    or not 0 <= first < last <= parameter.shape[0]
                ):
                    raise ValueError(f"{name}: row range {rows} is invalid")
                width = prod(parameter.shape[1:])
                begin, end = first * width, last * width
            physical = any(
                value is not None
                for value in (format, layout, method, source, parameters)
            )
            if physical:
                self.aliases.pop(name, None)
                updated = []
                for previous in self.selections[name]:
                    low, high = max(begin, previous.begin), min(end, previous.end)
                    if low >= high:
                        updated.append(previous)
                        continue
                    if previous.begin < low:
                        updated.append(replace(previous, end=low))
                    changes = {"begin": low, "end": high}
                    if source is not None:
                        changes["source_origin"] = 0
                    for key, value in (
                        ("format", format),
                        ("layout", layout),
                        ("method", method),
                        ("source", source),
                        ("parameters", parameters),
                    ):
                        if value is not None:
                            changes[key] = (
                                None
                                if key == "layout" and value == "auto"
                                else _normalize_parameters(value) if key == "parameters" else value
                            )
                    updated.append(replace(previous, **changes))
                    if high < previous.end:
                        updated.append(replace(previous, begin=high))
                self.selections[name] = updated
            if activation_policy is not None:
                for input_name in parameter.inputs:
                    self.use(name, input_name, activation_policy=activation_policy)

    def use(
        self,
        parameter: str,
        input_name: str,
        *,
        activation_policy=None,
        auxiliaries=None,
    ):
        key = (parameter, input_name)
        if key not in self.policies:
            raise ValueError(f"{parameter}@{input_name}: unknown mathematical use")
        if activation_policy is not None:
            if activation_policy not in ACTIVATION_POLICIES:
                raise ValueError(f"unknown activation policy {activation_policy!r}")
            self.policies[key] = activation_policy
        if auxiliaries is not None:
            for role, value in auxiliaries.items():
                if isinstance(value, AuxiliaryReference):
                    tensor = self.auxiliary_tensors[value.tensor]
                    if (
                        tensor.format != "fp32"
                        or not 0 <= value.begin < value.end <= prod(tensor.shape)
                    ):
                        raise ValueError(
                            "auxiliary reference requires a nonempty FP32 range"
                        )
                    self.auxiliary_references[(*key, role)] = value
                    count = value.end - value.begin
                    value = AuxiliaryValue(
                        "fp32",
                        () if count == 1 else (count,),
                        tensor.data[value.begin * 4 : value.end * 4],
                    )
                else:
                    self.auxiliary_references.pop((*key, role), None)
                if not isinstance(value, AuxiliaryValue):
                    if role not in (
                        "activation_input_divisor",
                        "activation_input_multiplier",
                    ):
                        raise TypeError("provide an AuxiliaryValue for this role")
                    value = AuxiliaryValue.activation_scale(value)
                self.auxiliary_overrides[(*key, role)] = value

    def auxiliary_tensor(self, name: str, value: AuxiliaryValue) -> None:
        if name in self.auxiliary_tensors:
            raise ValueError(f"duplicate auxiliary tensor {name}")
        if len(value.data) != encoded_size(
            default_layout(value.format), value.format, value.shape
        ):
            raise ValueError("auxiliary tensor size differs from its representation")
        self.auxiliary_tensors[name] = value

    def place(self, selectors, order: tuple[int, ...]) -> None:
        for name in self.match(selectors):
            self.placements[name] = tuple(order)

    def parent(
        self, parts, *, shape, format, method, layout=None, parameters=None, order=()
    ):
        """Place exact logical regions into one parent, with explicit fragment sources."""
        if isinstance(method, str):
            method = METHODS[method]
        regions = []
        for name, begin, end, source in parts:
            if name not in self.selections or name in self.aliases:
                raise ValueError(f"invalid parent parameter {name}")
            if (
                not 0 <= begin < end <= prod(self.model.parameters[name].shape)
                or prod(source.shape) != end - begin
            ):
                raise ValueError(f"{name}: parent fragment has invalid coverage")
            updated = []
            for previous in self.selections[name]:
                low, high = max(begin, previous.begin), min(end, previous.end)
                if low >= high:
                    updated.append(previous)
                    continue
                if previous.begin < low:
                    updated.append(replace(previous, end=low))
                if high < previous.end:
                    updated.append(replace(previous, begin=high))
            updated.append(
                Selection(
                    begin,
                    end,
                    format,
                    layout,
                    method,
                    source,
                    _normalize_parameters(parameters),
                    begin,
                )
            )
            self.selections[name] = sorted(updated, key=lambda s: s.begin)
            regions.append((name, begin, end))
        self.explicit_parents.append((tuple(regions), tuple(shape), tuple(order)))

    def separate(self, selectors) -> None:
        self.separate_parameters.update(self.match(selectors))

    def group(self, selectors, *, shape=None) -> None:
        names = self.match(selectors)
        self.explicit_groups.append((names, None if shape is None else tuple(shape)))

    def share(self, parameter: str, target: str) -> None:
        if parameter not in self.selections or target not in self.selections:
            raise ValueError("shared parameters must exist")
        if (
            self.model.parameters[parameter].shape
            != self.model.parameters[target].shape
        ):
            raise ValueError("shared parameters must have equal logical shapes")
        current = target
        visited = {parameter}
        while current in self.aliases:
            if current in visited:
                raise ValueError("cyclic weight sharing")
            visited.add(current)
            current = self.aliases[current]
        if current in visited:
            raise ValueError("cyclic weight sharing")
        self.aliases[parameter] = target
        self.selections[parameter] = list(self.selections[target])

    def prepare(
        self,
        *,
        device="cuda",
        rows_per_chunk=None,
        source_cache_bytes=SOURCE_CACHE_BYTES,
        reader=None,
        writer=None,
    ) -> PreparedRecipe:
        weights = []
        fragments = {name: [] for name in self.selections}
        auxiliary_values = dict(self.auxiliary_overrides)
        used = set()

        def compatible(items):
            first = items[0][1]
            return all(
                (value.format, value.layout, value.method, value.parameters)
                == (first.format, first.layout, first.method, first.parameters)
                for _, value in items
            )

        def parent_shape(items, chosen):
            sources = [
                _slice_source(
                    value.source,
                    value.begin - value.source_origin,
                    value.end - value.source_origin,
                )
                for _, value in items
            ]
            sources = [
                (
                    source.reshape((prod(source.shape[:-1]), source.shape[-1]))
                    if source.encoding() is not None
                    and len(source.shape) > 2
                    and not source.matrix_sources
                    else source
                )
                for source in sources
            ]
            size = sum(prod(source.shape) for source in sources)
            if chosen is not None:
                if prod(chosen) != size:
                    raise ValueError("explicit parent shape changes its element count")
                return chosen, sources
            first = sources[0].shape
            selection = items[0][1]
            direct = isinstance(get_format(selection.format), DirectFormat)
            if len(sources) == 1:
                batched = selection.layout == BATCHED_BLOCK_SCALE_K16_M128X4_V1.name or (
                    selection.layout is None and len(first) == 3
                    and isinstance(get_format(selection.format), Nvfp4Format)
                )
                if direct or len(first) == 2 or batched:
                    return first, sources
                return (prod(first[:-1]), first[-1]) if first else (1, 1), sources
            if all(len(source.shape) == 1 for source in sources):
                return (size,) if direct else (1, size), sources
            if all(
                len(source.shape) == 2 and source.shape[1] == first[1]
                for source in sources
            ):
                return (sum(source.shape[0] for source in sources), first[1]), sources
            raise ValueError(
                "grouped inputs need compatible rows or an explicit parent shape"
            )

        def emit(items, chosen=None, order=None):
            if len({self.model.parameters[name].residency for name, _ in items}) > 1:
                raise ValueError(
                    "grouping crosses independently selected private weights"
                )
            if not compatible(items):
                raise ValueError(
                    "explicit grouping has incompatible formats, layouts or methods"
                )
            dims, sources = parent_shape(items, chosen)
            selection = items[0][1]
            native = [source.native_planes for source in sources]
            inherit_native = (
                selection.method is import_encoded
                and native[0] is not None
                and all(
                    plane is not None
                    and plane.layout == native[0].layout
                    and source.encoding() == selection.format
                    for plane, source in zip(native, sources)
                )
            )
            layout = selection.layout or (
                native[0].layout
                if inherit_native
                else default_layout(selection.format, dims)
            )
            layout_parameters = None
            if layout == "csf_32x2_v1":
                if any(value is None or value.layout != layout for value in native):
                    raise ValueError(
                        "CSF parent requires native planes for every input"
                    )
                layout_parameters = {
                    "exception_count": sum(value.exception_count for value in native)
                }
            encoded_size(layout, selection.format, dims, layout_parameters)
            spec = TensorSpec(
                f"weight/{len(weights):06d}",
                dims,
                selection.format,
                layout,
                layout_parameters,
            )
            inputs = tuple(
                MethodInput(
                    name,
                    source,
                    tuple(
                        (name, value) for value in self.model.parameters[name].inputs
                    ),
                )
                for (name, _), source in zip(items, sources)
            )
            request = PrepareRequest(
                target=spec,
                inputs=inputs,
                policies=self.policies,
                parameters=selection.parameters,
                device=device,
                rows_per_chunk=rows_per_chunk,
                auxiliary_overrides=self.auxiliary_overrides,
                source_cache_bytes=source_cache_bytes,
                reader=reader,
                writer=writer,
            )
            try:
                prepared = selection.method(request)
            except Exception as error:
                raise ValueError(
                    f"{','.join(name for name, _ in items)}: {error}"
                ) from error
            if not isinstance(prepared, PreparedMethod):
                raise TypeError("conversion method must return request.job(...)")
            for key, value in prepared.auxiliaries.items():
                if key in auxiliary_values and auxiliary_values[key] != value:
                    raise ValueError(
                        f"{key}: conflicting auxiliary values across physical parts"
                    )
                auxiliary_values[key] = value
            weights.append(
                WeightJob(
                    spec,
                    prepared,
                    tuple(name for name, _ in items),
                    tuple(source.label for source in sources),
                    getattr(
                        selection.method, "__name__", type(selection.method).__name__
                    ),
                    dict(selection.parameters),
                    (
                        min((self.placements.get(name, ()) for name, _ in items))
                        if order is None
                        else order
                    ),
                )
            )
            cursor = 0
            for name, value in items:
                count = value.end - value.begin
                fragments[name].append((value.begin, spec.id, cursor, cursor + count))
                cursor += count

        covered = {name: [] for name in self.selections}
        for regions, chosen, order in self.explicit_parents:
            items = []
            for name, begin, end in regions:
                choices = [
                    s
                    for s in self.selections[name]
                    if s.begin <= begin and s.end >= end
                ]
                if len(choices) != 1 or any(
                    begin < b and end > a for a, b in covered[name]
                ):
                    raise ValueError(
                        f"{name}: explicit parent overlaps or crosses selections"
                    )
                covered[name].append((begin, end))
                items.append((name, replace(choices[0], begin=begin, end=end)))
            emit(items, chosen, order)
        for name, spans in covered.items():
            if spans:
                spans.sort()
                cursor = 0
                for begin, end in spans:
                    if begin != cursor:
                        raise ValueError(
                            f"{name}: explicit parents must cover the whole parameter"
                        )
                    cursor = end
                if cursor != prod(self.model.parameters[name].shape):
                    raise ValueError(f"{name}: incomplete explicit parent coverage")
                used.add(name)

        for names, chosen in self.explicit_groups:
            if any(name in used or name in self.aliases for name in names):
                raise ValueError("explicit groups overlap or include a shared alias")
            if any(len(self.selections[name]) != 1 for name in names):
                raise ValueError(
                    "explicit grouping requires unsplit logical selections"
                )
            emit([(name, self.selections[name][0]) for name in names], chosen)
            used.update(names)
        # Stored-scale quantization chooses a scalar per matrix. Combining
        # independent weights would change both the search grid and the result.
        standard = tuple(method for method in METHODS.values() if method is not quantize_stored_scale)
        for names in self.model.packing_groups:
            if any(
                name in used or name in self.aliases or name in self.separate_parameters
                for name in names
            ):
                continue
            if any(len(self.selections[name]) != 1 for name in names):
                continue
            items = [(name, self.selections[name][0]) for name in names]
            if not compatible(items) or items[0][1].method not in standard:
                continue
            if (
                items[0][1].format in ("nvfp4", "nvfp4_mul")
                and items[0][1].method is import_encoded
            ):
                matrix_scales = [
                    (
                        value.source.weight_scale()
                        if value.source.weight_scale is not None
                        else None
                    )
                    for _, value in items
                ]
                if None in matrix_scales or len(set(matrix_scales)) != 1:
                    continue
            emit(items)
            used.update(names)
        for name, choices in self.selections.items():
            if name not in used and name not in self.aliases:
                for choice in choices:
                    emit([(name, choice)])

        specs = {weight.spec.id: weight.spec for weight in weights}
        bindings = {}
        for name, parts in fragments.items():
            if name in self.aliases:
                continue
            parts.sort()
            count = 0
            for begin, _, first, last in parts:
                if begin != count:
                    raise ValueError(f"{name}: incomplete logical coverage")
                count += last - first
            if count != prod(self.model.parameters[name].shape):
                raise ValueError(f"{name}: logical coverage size is incorrect")
            _, parent, first, last = parts[0]
            if (
                len(parts) == 1
                and first == 0
                and specs[parent].shape == self.model.parameters[name].shape
                and last == prod(specs[parent].shape)
            ):
                bindings[name] = {"object": parent}
            else:
                bindings[name] = {
                    "parts": [
                        {"object": parent, "range": [first, last]}
                        for _, parent, first, last in parts
                    ]
                }
        for name in self.aliases:
            target = self.aliases[name]
            while target in self.aliases:
                target = self.aliases[target]
            bindings[name] = deepcopy(bindings[target])

        uses = []
        auxiliary_outputs = [
            (
                TensorSpec(
                    f"auxiliary/shared/{name}",
                    value.shape,
                    value.format,
                    default_layout(value.format),
                ),
                value.data,
            )
            for name, value in self.auxiliary_tensors.items()
        ]
        for (name, input_name), policy in self.policies.items():
            # Explicitly shared weights retain independent Use and calibration records.
            target = name
            while target in self.aliases:
                target = self.aliases[target]
            calibration_role = (
                "activation_input_multiplier"
                if any(s.format == "nvfp4_mul" for s in self.selections[target])
                else "activation_input_divisor"
            )
            key = (name, input_name, calibration_role)
            if (
                name in self.aliases
                and policy == "AllowA4"
                and any(
                    s.format in ("nvfp4", "nvfp4_mul") for s in self.selections[target]
                )
                and key not in auxiliary_values
            ):
                scale = (
                    "multiplier"
                    if calibration_role.endswith("multiplier")
                    else "divisor"
                )
                raise ValueError(f"{name}: provide its independent activation {scale}")
            use = {"parameter": name, "input": input_name, "activation_policy": policy}
            referenced = {}
            for (parameter, source_input, role), value in auxiliary_values.items():
                if (parameter, source_input) != (name, input_name):
                    continue
                if role == "activation_input_multiplier":
                    if value.format != "fp32" or len(value.shape) > 1:
                        raise ValueError(
                            f"{name}: activation multiplier must be FP32 scalar or vector"
                        )
                    for offset in range(0, len(value.data), 4):
                        AuxiliaryValue.activation_scale(value.data[offset : offset + 4])
                elif role == "activation_input_divisor":
                    if value.format != "fp32" or value.shape != ():
                        raise ValueError(
                            f"{name}: activation divisor must be an FP32 scalar"
                        )
                    AuxiliaryValue.activation_scale(value.data)
                layout = default_layout(value.format)
                if len(value.data) != encoded_size(layout, value.format, value.shape):
                    raise ValueError(f"{name}/{role}: auxiliary data length is invalid")
                reference = self.auxiliary_references.get(
                    (parameter, source_input, role)
                )
                if reference is not None:
                    referenced[role] = {
                        "parts": [
                            {
                                "object": f"auxiliary/shared/{reference.tensor}",
                                "range": [reference.begin, reference.end],
                            }
                        ]
                    }
                    continue
                spec = TensorSpec(
                    f"auxiliary/{len(auxiliary_outputs):06d}",
                    value.shape,
                    value.format,
                    layout,
                )
                auxiliary_outputs.append((spec, value.data))
                referenced[role] = {"object": spec.id}
            if referenced:
                use["auxiliaries"] = referenced
            uses.append(use)
        known_uses = set(self.policies)
        if any((key[0], key[1]) not in known_uses for key in auxiliary_values):
            raise ValueError("method returned an auxiliary for an unknown Use")
        return PreparedRecipe(
            tuple(sorted(weights, key=lambda job: job.placement)),
            bindings,
            tuple(uses),
            tuple(auxiliary_outputs),
        )
