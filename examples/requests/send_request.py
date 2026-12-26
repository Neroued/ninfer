#!/usr/bin/env python3
"""Send a request fixture to a running ninfer-serve or ninfer-router OpenAI endpoint.

Uses only the Python standard library. Local relative image/video paths in message
fixtures are read client-side and encoded as data URIs so the server never needs
direct filesystem access to client media.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_messages_file(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    root = json.loads(path.read_text(encoding="utf-8"))
    tools = None
    if isinstance(root, dict):
        unknown = set(root) - {"messages", "tools"}
        if unknown:
            raise ValueError(f"unsupported top-level fields in {path}: {', '.join(sorted(unknown))}")
        tools = root.get("tools")
        root = root.get("messages")
        if tools is not None and not isinstance(tools, list):
            raise ValueError(f"{path}: 'tools' must be a JSON array")
    if not isinstance(root, list) or not root or not all(isinstance(item, dict) for item in root):
        raise ValueError(f"{path}: expected a non-empty JSON message array")
    return root, tools


def _extract_media_source(part: dict[str, Any], kind: str, where: str) -> str:
    direct = part.get(kind)
    if isinstance(direct, str) and direct:
        return direct
    field = f"{kind}_url"
    value = part.get(field)
    if isinstance(value, str) and value:
        return value
    if isinstance(value, dict):
        url = value.get("url")
        if isinstance(url, str) and url:
            return url
    raise ValueError(f"{where}: missing {kind} source")


def _encode_data_uri(
    source: str,
    kind: str,
    explicit_media_type: Any,
    media_root: Path,
    where: str,
) -> str:
    if source.startswith(("http://", "https://", "data:")):
        return source
    raw_path = source[7:] if source.startswith("file://") else source
    path = Path(raw_path)
    if not path.is_absolute():
        path = (media_root / path).resolve()
    payload = path.read_bytes()
    media_type = explicit_media_type if isinstance(explicit_media_type, str) else None
    if not media_type:
        media_type, _ = mimetypes.guess_type(path.name)
    if not media_type or not media_type.startswith(f"{kind}/"):
        raise ValueError(f"{where}: cannot infer {kind}/* MIME type for {path}")
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _convert_part(part: Any, media_root: Path, msg_idx: int, part_idx: int) -> dict[str, Any]:
    where = f"message[{msg_idx}].content[{part_idx}]"
    if not isinstance(part, dict):
        raise ValueError(f"{where}: expected object")
    kind = part.get("type")
    if kind == "text" or (kind is None and "text" in part):
        if not isinstance(part.get("text"), str):
            raise ValueError(f"{where}: text must be a string")
        return {"type": "text", "text": part["text"]}
    if kind in {"image", "image_url"} or "image" in part or "image_url" in part:
        src = _extract_media_source(part, "image", where)
        uri = _encode_data_uri(src, "image", part.get("media_type"), media_root, where)
        return {"type": "image_url", "image_url": {"url": uri}}
    if kind in {"video", "video_url"} or "video" in part or "video_url" in part:
        src = _extract_media_source(part, "video", where)
        uri = _encode_data_uri(src, "video", part.get("media_type"), media_root, where)
        return {"type": "video_url", "video_url": {"url": uri}}
    raise ValueError(f"{where}: unsupported content part type {kind!r}")


def convert_messages(messages: list[dict[str, Any]], media_root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages):
        converted = dict(msg)
        content = msg.get("content")
        if isinstance(content, list):
            converted["content"] = [
                _convert_part(part, media_root, msg_idx, part_idx)
                for part_idx, part in enumerate(content)
            ]
        out.append(converted)
    return out


def discover_model(base_url: str, timeout: float) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models or not isinstance(models[0], dict) or not models[0].get("id"):
        raise RuntimeError(f"no model returned by {url}; pass --model explicitly")
    return str(models[0]["id"])


def build_payload(args: argparse.Namespace, model_id: str) -> dict[str, Any]:
    fixture_path = Path(args.messages).resolve()
    media_root = Path(args.media_root).resolve() if args.media_root else fixture_path.parent
    raw_messages, tools = load_messages_file(fixture_path)
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": convert_messages(raw_messages, media_root),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": args.stream,
    }
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.no_thinking:
        payload["enable_thinking"] = False
    if tools is not None:
        payload["tools"] = tools
    return payload


def send_non_streaming(url: str, body: bytes, timeout: float) -> int:
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        reasoning = msg.get("reasoning_content")
        content = msg.get("content") or ""
        if reasoning:
            sys.stderr.write(f"[reasoning]\n{reasoning}\n[/reasoning]\n")
        if content:
            sys.stdout.write(content)
            if not content.endswith("\n"):
                sys.stdout.write("\n")
    usage = data.get("usage")
    if isinstance(usage, dict):
        sys.stderr.write(
            f"[usage] prompt={usage.get('prompt_tokens')} "
            f"completion={usage.get('completion_tokens')} "
            f"total={usage.get('total_tokens')}\n"
        )
    return 0


def send_streaming(url: str, body: bytes, timeout: float) -> int:
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )
    in_reasoning = False
    wrote_content = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            chunk = json.loads(chunk_str)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            reasoning = delta.get("reasoning_content")
            if reasoning:
                if not in_reasoning:
                    sys.stderr.write("[reasoning]\n")
                    in_reasoning = True
                sys.stderr.write(reasoning)
                sys.stderr.flush()
            content = delta.get("content")
            if content:
                if in_reasoning:
                    sys.stderr.write("\n[/reasoning]\n")
                    sys.stderr.flush()
                    in_reasoning = False
                sys.stdout.write(content)
                sys.stdout.flush()
                wrote_content = True
    if in_reasoning:
        sys.stderr.write("\n[/reasoning]\n")
    if wrote_content:
        sys.stdout.write("\n")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a local message fixture JSON to ninfer-serve / ninfer-router."
    )
    parser.add_argument("messages", help="Path to a messages JSON fixture file.")
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Server base URL (default: http://127.0.0.1:8000; use :8080 for ninfer-router).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model ID (omit to auto-discover from GET /v1/models).",
    )
    parser.add_argument("--max-tokens", type=int, default=256, help="Maximum generated tokens.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--top-p", type=float, default=None, help="Optional nucleus top-p.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable thinking/reasoning mode via enable_thinking=false.",
    )
    parser.add_argument("--stream", action="store_true", help="Stream SSE deltas live.")
    parser.add_argument(
        "--media-root",
        default=None,
        help="Override base directory for resolving relative media paths.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="HTTP request timeout in seconds (default: 300).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the converted OpenAI JSON request (redacting base64 payloads) and exit.",
    )
    return parser.parse_args(argv)


def _redact_data_uris(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _redact_data_uris(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact_data_uris(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("data:") and ";base64," in obj:
        prefix, payload = obj.split(";base64,", 1)
        return f"{prefix};base64,<{len(payload)} chars>"
    return obj


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        model_id = args.model
        if not model_id:
            if args.dry_run:
                model_id = "auto-discovered-model"
            else:
                model_id = discover_model(args.base_url, args.timeout)
        payload = build_payload(args, model_id)
        if args.dry_run:
            print(json.dumps(_redact_data_uris(payload), ensure_ascii=False, indent=2))
            return 0
        url = args.base_url.rstrip("/") + "/v1/chat/completions"
        body = json.dumps(payload).encode("utf-8")
        if args.stream:
            return send_streaming(url, body, args.timeout)
        return send_non_streaming(url, body, args.timeout)
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace")
        sys.stderr.write(f"HTTP {err.code} from server: {detail}\n")
        return 1
    except Exception as err:
        sys.stderr.write(f"error: {err}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
