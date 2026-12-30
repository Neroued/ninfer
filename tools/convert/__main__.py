"""Convert explicitly selected local weights into a NInfer v3 artifact."""

from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
from collections.abc import Mapping

DEFAULT_SOURCE_CACHE_MIB = 2048


def _official_recipe_names() -> list[str]:
    """Read RECIPES keys from official_recipes.py without requiring torch at CLI help time."""
    recipes_file = Path(__file__).with_name("official_recipes.py")
    tree = ast.parse(recipes_file.read_text(encoding="utf-8"), filename=str(recipes_file))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "RECIPES" for t in node.targets):
                if isinstance(node.value, ast.Dict):
                    names = [
                        k.value
                        for k in node.value.keys
                        if isinstance(k, ast.Constant) and isinstance(k.value, str)
                    ]
                    return sorted(names)
    raise RuntimeError("RECIPES mapping not found in official_recipes.py")


class SourceInputs(Mapping):
    """Named optional sources are opened only when a recipe or component requests one."""

    def __init__(self, base, paths, stack):
        self._sources = {"base": base}
        self._paths = dict(paths)
        self._stack = stack

    def __getitem__(self, name):
        if name not in self._sources:
            if name not in self._paths:
                raise ValueError(
                    f"selected recipe requires source {name!r}; provide --source {name}=PATH"
                )
            from .sources.safetensors import SafetensorsSource

            self._sources[name] = self._stack.enter_context(
                SafetensorsSource(self._paths[name])
            )
        return self._sources[name]

    def __iter__(self):
        return iter(dict.fromkeys((*self._sources, *self._paths)))

    def __len__(self):
        return len(set(self._sources) | set(self._paths))

    def provenance(self):
        result = {}
        for name, source in self._sources.items():
            record = {"path": str(source.path)}
            manifest = source.root / "source-manifest.json"
            if manifest.is_file():
                data = json.loads(manifest.read_text())
                record.update(
                    {
                        key: data[key]
                        for key in ("repository", "revision")
                        if key in data
                    }
                )
            result[name] = record
        return result


def _pairs(values, label):
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError(f"{label} requires unique NAME=PATH entries")
        result[name] = Path(path)
    return result


def _function(value: str, recipes: Mapping):
    if value in recipes:
        return recipes[value]
    filename, separator, function = value.rpartition(":")
    if not separator:
        filename, function = value, "configure"
    path = Path(filename).resolve()
    spec = importlib.util.spec_from_file_location("ninfer_user_recipe", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load recipe file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    result = getattr(module, function)
    if not callable(result):
        raise TypeError(f"{value}: recipe entry must be callable")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list-recipes",
        action="store_true",
        help="print built-in official recipe names and exit",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="primary checkpoint/config and default resources",
    )
    parser.add_argument(
        "--recipe",
        help="official name (see --list-recipes) or Python file[:function]; defaults to configure in a file",
    )
    parser.add_argument(
        "--override",
        help="Python configuration applied after the selected recipe and proposal",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named source such as exl3, quantized, dflash or dflash2",
    )
    parser.add_argument(
        "--components",
        help="comma-separated text,vision,audio,tts,mtp,dflash,dflash2,dspark or standalone ngram_table "
             "(default: text, or text,vision,dspark for DeepSeek V4.1)",
    )
    parser.add_argument(
        "--voice",
        action="append",
        default=[],
        metavar="NAME=WAV",
        help="override reference voice WAV(s) embedded into the tts component",
    )
    parser.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="override a final frontend resource",
    )
    parser.add_argument(
        "--chat-template", type=Path, help="override chat_template.jinja"
    )
    parser.add_argument(
        "--proposal",
        action="store_true",
        help="include the architecture's dedicated proposal head",
    )
    parser.add_argument("--proposal-rows", type=int, default=131072)
    parser.add_argument(
        "--ranking",
        type=Path,
        help="int64 vocabulary counts required for indexed proposals, unused for full proposals",
    )
    parser.add_argument("--name", help="public instance name saved in metadata")
    parser.add_argument("--out", type=Path, help="output .ninfer artifact path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--rows-per-chunk",
        type=int,
        help="override row batching (default: bounded batches sized in bytes)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=1,
        help="CPU tensor worker threads (default: 1)",
    )
    parser.add_argument(
        "--source-cache-mib",
        type=int,
        default=DEFAULT_SOURCE_CACHE_MIB,
        help="maximum cached FP32 source for multi-pass methods; 0 streams both passes (default: %(default)s)",
    )
    parser.add_argument(
        "--max-file-bytes",
        type=int,
        default=None,
        help="strict per-file byte ceiling (default: 32GB target, merging trailing parts <30%% up to 50GB)",
    )
    args = parser.parse_args(argv)
    if args.list_recipes:
        for name in _official_recipe_names():
            print(name)
        return
    missing = [
        flag
        for flag, value in (("--model", args.model), ("--recipe", args.recipe), ("--out", args.out))
        if value is None
    ]
    if missing:
        parser.error("the following arguments are required: " + ", ".join(missing))
    if args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive")
    import torch

    from . import deepseek_v41
    from .glm5next import build_model as build_glm5next
    from .official_recipes import RECIPES
    from .pipeline import convert
    from .proposal import add_official_proposal
    from .qwen3_5 import build_model as build_qwen3_5
    from .qwen4 import (
        build_model as build_qwen4,
        build_ngram_table_model as build_qwen4_ngram_table,
    )
    from .recipe import Recipe
    from .sources.safetensors import SafetensorsSource

    torch.set_num_threads(args.cpu_threads)
    paths = _pairs(args.source, "source")
    if "base" in paths:
        raise ValueError("select the base source with --model")
    overrides = _pairs(args.resource, "resource")
    voices = _pairs(args.voice, "voice")
    if args.chat_template is not None:
        if "chat_template.jinja" in overrides:
            parser.error("provide only one chat_template.jinja override")
        overrides["chat_template.jinja"] = args.chat_template
    with ExitStack() as stack:
        base = stack.enter_context(SafetensorsSource(args.model))
        sources = SourceInputs(base, paths, stack)
        architectures = base.config.get("architectures", [])
        if args.components is None:
            components = deepseek_v41.COMPONENTS if architectures == [deepseek_v41.ARCH] else ("text",)
        else:
            components = tuple(args.components.split(","))
        if len(components) != len(set(components)):
            raise ValueError("components must not repeat")
        companions = {
            key: sources[key] for key in ("dflash", "dflash2") if key in components
        }
        if "ngram_table" in components:
            if components != ("ngram_table",):
                raise ValueError(
                    "ngram_table is a standalone override component and cannot be combined with others"
                )
            if args.proposal or overrides:
                raise ValueError(
                    "ngram_table overrides do not accept --proposal, --chat-template, or --resource"
                )
            ngram_adapters = {
                "Qwen4ForCausalLM": build_qwen4_ngram_table,
                "Qwen4ForConditionalGeneration": build_qwen4_ngram_table,
                "Qwen4MoeForCausalLM": build_qwen4_ngram_table,
                "Qwen4MoeForConditionalGeneration": build_qwen4_ngram_table,
                "Qwen4ExpForCausalLM": build_qwen4_ngram_table,
                "Qwen4ExpForConditionalGeneration": build_qwen4_ngram_table,
            }
            if len(architectures) != 1 or architectures[0] not in ngram_adapters:
                raise ValueError(
                    f"unsupported source architecture for ngram_table override: {architectures!r}"
                )
            model = ngram_adapters[architectures[0]](base)
        else:
            adapters = {
                deepseek_v41.ARCH: deepseek_v41.build_model,
                "Glm5NextForCausalLM": build_glm5next,
                "Glm5NextForConditionalGeneration": build_glm5next,
                "MiniCPMO": build_qwen3_5,
                "Qwen3_5ForCausalLM": build_qwen3_5,
                "Qwen3_5ForConditionalGeneration": build_qwen3_5,
                "Qwen3_5MoeForCausalLM": build_qwen3_5,
                "Qwen3_5MoeForConditionalGeneration": build_qwen3_5,
                "Qwen4ForCausalLM": build_qwen4,
                "Qwen4ForConditionalGeneration": build_qwen4,
                "Qwen4MoeForCausalLM": build_qwen4,
                "Qwen4MoeForConditionalGeneration": build_qwen4,
                "Qwen4ExpForCausalLM": build_qwen4,
                "Qwen4ExpForConditionalGeneration": build_qwen4,
            }
            if len(architectures) != 1 or architectures[0] not in adapters:
                raise ValueError(f"unsupported source architectures: {architectures!r}")
            build_model = adapters[architectures[0]]
            build_kwargs = {
                "components": components,
                "companions": companions,
                "resource_overrides": overrides,
            }
            if voices:
                build_kwargs["voice_overrides"] = voices
            model = build_model(base, **build_kwargs)
        recipe = Recipe(model)
        _function(args.recipe, RECIPES)(model, recipe, sources)
        if args.proposal and "proposal" not in model.components["text"]:
            add_official_proposal(
                recipe,
                ranking=args.ranking,
                rows=args.proposal_rows,
            )
        if args.override:
            _function(args.override, RECIPES)(model, recipe, sources)

        def progress(index, total, job):
            label = job.parameters[0]
            if len(job.parameters) > 1:
                label += f" (+{len(job.parameters)-1})"
            print(
                f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape}",
                flush=True,
            )

        provenance = {
            "converter": "ninfer-v3",
            "recipe": args.recipe,
            "sources": sources.provenance(),
        }
        if args.override:
            provenance["override"] = args.override
        if (
            args.proposal
            and args.ranking is not None
            and model.components["text"]["proposal"]["domain"] == "indexed"
        ):
            provenance["ranking"] = str(args.ranking)
        report = convert(
            model,
            recipe,
            args.out,
            name=args.name,
            provenance=provenance,
            device=args.device,
            rows_per_chunk=args.rows_per_chunk,
            source_cache_bytes=args.source_cache_mib * 1024 * 1024,
            max_file_bytes=args.max_file_bytes,
            progress=progress,
        )
        print(
            f"wrote {args.out}: {report['objects']} objects, {len(report['files'])} files, {report['seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
