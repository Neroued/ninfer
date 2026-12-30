"""Qwen text and processor resource binding."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .resources import TEXT_RESOURCES, TOKENIZER_RESOURCES, load_resources

VISION_RESOURCES = ("preprocessor_config.json", "video_preprocessor_config.json")
MINICPM_VISION_RESOURCES = ("preprocessor_config.json",)


def load_qwen_resources(
    model_dir: Path,
    *,
    vocab_size: int,
    vision_config: Mapping[str, object] | None,
    overrides: Mapping[str, str | Path] | None,
    chat_template: Path | None = None,
):
    paths = dict(overrides or {})
    compat = model_dir / "tokenizer-compat"
    use_compat = not (model_dir / "tokenizer.json").is_file() and all(
        (compat / role).is_file() for role in TOKENIZER_RESOURCES
    )
    if use_compat:
        for role in TOKENIZER_RESOURCES:
            paths.setdefault(role, compat / role)
    if chat_template is not None:
        paths.setdefault("chat_template.jinja", chat_template)
    roles = {"text": TEXT_RESOURCES}
    minicpm_vision = (
        vision_config is not None
        and vision_config.get("model_type") == "minicpmv4_7_vision"
    )
    if vision_config is not None:
        roles["vision"] = (
            MINICPM_VISION_RESOURCES if minicpm_vision else VISION_RESOURCES
        )
    result = load_resources(
        model_dir, vocab_size=vocab_size, roles=roles, overrides=paths
    )
    references, payloads, _, _ = result
    if vision_config is not None:
        if minicpm_vision:
            object_id = references["vision"]["preprocessor_config.json"]
            value = json.loads(payloads[object_id])
            if (
                type(value.get("patch_size")) is not int
                or value["patch_size"] != vision_config["patch_size"]
            ):
                raise ValueError(
                    "preprocessor_config.json: patch_size differs from Vision config"
                )
            if value.get("downsample_mode", "16x") != "16x":
                raise ValueError(
                    "preprocessor_config.json: MiniCPM Vision requires downsample_mode='16x'"
                )
            for field in ("norm_mean", "norm_std"):
                if value.get(field) != [0.5, 0.5, 0.5]:
                    raise ValueError(
                        f"preprocessor_config.json: {field} must equal [0.5, 0.5, 0.5]"
                    )
        else:
            for role, object_id in references["vision"].items():
                value = json.loads(payloads[object_id])
                for field, config_field in (
                    ("patch_size", "patch_size"),
                    ("temporal_patch_size", "temporal_patch_size"),
                    ("merge_size", "spatial_merge_size"),
                ):
                    if (
                        type(value.get(field)) is not int
                        or value[field] != vision_config[config_field]
                    ):
                        raise ValueError(f"{role}: {field} differs from Vision config")
    return result
