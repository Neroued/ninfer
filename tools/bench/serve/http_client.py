"""Pure-stdlib async HTTP/1.1 + SSE client with monotonic chunk-level timing."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit


@dataclass
class HttpJsonResponse:
    status: int
    headers: dict[str, str]
    body_text: str
    data: Any = None
    error: str | None = None


@dataclass
class ChatStreamResult:
    http_status: int = 0
    error: str | None = None
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    ninfer_metrics: dict[str, Any] | None = None
    client_ttft_ms: float | None = None
    client_e2e_ms: float = 0.0
    chunk_itl_ms: list[float] = field(default_factory=list)
    sse_chunks: int = 0


def _parse_url(base_url: str, path: str) -> tuple[str, int, str]:
    parsed = urlsplit(base_url)
    if parsed.scheme not in ("http", ""):
        raise ValueError(f"Unsupported URL scheme in {base_url!r}; only http:// is supported")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    prefix = parsed.path.rstrip("/")
    full_path = f"{prefix}{path}" if path.startswith("/") else f"{prefix}/{path}"
    return host, port, full_path


async def _read_headers(
    reader: asyncio.StreamReader, timeout: float
) -> tuple[int, dict[str, str]]:
    status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
    if not status_line:
        raise ConnectionError("EOF while reading HTTP status line")
    parts = status_line.decode("latin-1").strip().split(" ", 2)
    if len(parts) < 2 or not parts[1].isdigit():
        raise ValueError(f"Malformed HTTP status line: {status_line!r}")
    status = int(parts[1])

    headers: dict[str, str] = {}
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not line:
            raise ConnectionError("EOF while reading HTTP headers")
        if line in (b"\r\n", b"\n"):
            break
        text = line.decode("latin-1").strip()
        if ":" in text:
            k, v = text.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers


async def _read_chunked_body(reader: asyncio.StreamReader, timeout: float) -> bytes:
    chunks: list[bytes] = []
    while True:
        size_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not size_line:
            raise ConnectionError("EOF in chunked body size line")
        size_str = size_line.decode("latin-1").strip().split(";", 1)[0]
        size = int(size_str, 16)
        if size == 0:
            while True:
                trailer = await asyncio.wait_for(reader.readline(), timeout=timeout)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        data = await asyncio.wait_for(reader.readexactly(size), timeout=timeout)
        chunks.append(data)
        await asyncio.wait_for(reader.readexactly(2), timeout=timeout)  # trailing CRLF
    return b"".join(chunks)


async def _read_body(
    reader: asyncio.StreamReader, headers: dict[str, str], timeout: float
) -> bytes:
    te = headers.get("transfer-encoding", "").lower()
    if "chunked" in te:
        return await _read_chunked_body(reader, timeout)
    cl = headers.get("content-length")
    if cl is not None and cl.isdigit():
        n = int(cl)
        return await asyncio.wait_for(reader.readexactly(n), timeout=timeout) if n > 0 else b""
    return await asyncio.wait_for(reader.read(), timeout=timeout)


async def _iter_sse_lines(
    reader: asyncio.StreamReader, headers: dict[str, str], timeout: float
):
    """Yields raw decoded lines from either chunked or identity HTTP/1.1 SSE stream."""
    te = headers.get("transfer-encoding", "").lower()
    if "chunked" in te:
        buf = bytearray()
        while True:
            size_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not size_line:
                break
            size_str = size_line.decode("latin-1").strip().split(";", 1)[0]
            if not size_str:
                continue
            size = int(size_str, 16)
            if size == 0:
                while True:
                    trailer = await asyncio.wait_for(reader.readline(), timeout=timeout)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            chunk = await asyncio.wait_for(reader.readexactly(size), timeout=timeout)
            await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
            buf.extend(chunk)
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line = bytes(buf[:nl]).rstrip(b"\r").decode("utf-8", errors="replace")
                del buf[: nl + 1]
                yield line
        if buf:
            yield bytes(buf).rstrip(b"\r").decode("utf-8", errors="replace")
        return

    cl = headers.get("content-length")
    remaining = int(cl) if (cl is not None and cl.isdigit()) else None
    while remaining is None or remaining > 0:
        line_bytes = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not line_bytes:
            break
        if remaining is not None:
            remaining -= len(line_bytes)
        yield line_bytes.rstrip(b"\r\n").decode("utf-8", errors="replace")


class AsyncHttpClient:
    """Lightweight pure-stdlib HTTP/1.1 client for NInfer serving benchmarks."""

    def __init__(self, base_url: str, timeout_s: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    async def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> HttpJsonResponse:
        to = timeout_s if timeout_s is not None else self.timeout_s
        host, port, full_path = _parse_url(self.base_url, path)
        body_bytes = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            if payload is not None
            else b""
        )
        req_headers = {
            "Host": f"{host}:{port}",
            "Connection": "close",
            "Accept": "application/json",
        }
        if payload is not None:
            req_headers["Content-Type"] = "application/json"
            req_headers["Content-Length"] = str(len(body_bytes))
        if extra_headers:
            req_headers.update(extra_headers)

        header_blob = (
            f"{method} {full_path} HTTP/1.1\r\n"
            + "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
            + "\r\n"
        ).encode("latin-1")

        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=min(to, 30.0)
            )
            writer.write(header_blob)
            if body_bytes:
                writer.write(body_bytes)
            await asyncio.wait_for(writer.drain(), timeout=to)

            status, resp_headers = await _read_headers(reader, to)
            raw_body = await _read_body(reader, resp_headers, to)
            body_text = raw_body.decode("utf-8", errors="replace")
            parsed: Any = None
            parse_err: str | None = None
            if body_text.strip():
                try:
                    parsed = json.loads(body_text)
                except json.JSONDecodeError as exc:
                    parse_err = f"JSON decode error: {exc}"
            return HttpJsonResponse(
                status=status,
                headers=resp_headers,
                body_text=body_text,
                data=parsed,
                error=parse_err,
            )
        except Exception as exc:
            return HttpJsonResponse(status=0, headers={}, body_text="", data=None, error=str(exc))
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass

    async def get_json(self, path: str, timeout_s: float = 30.0) -> HttpJsonResponse:
        return await self.request_json("GET", path, payload=None, timeout_s=timeout_s)

    async def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> HttpJsonResponse:
        return await self.request_json(
            "POST", path, payload=payload, extra_headers=extra_headers, timeout_s=timeout_s
        )

    async def stream_chat_completion(
        self,
        payload: dict[str, Any],
        timeout_s: float | None = None,
        request_metrics: bool = True,
    ) -> ChatStreamResult:
        """Executes streaming /v1/chat/completions with monotonic TTFT & chunk ITL timing."""
        to = timeout_s if timeout_s is not None else self.timeout_s
        host, port, full_path = _parse_url(self.base_url, "/v1/chat/completions")

        req_payload = dict(payload)
        req_payload["stream"] = True
        stream_opts = dict(req_payload.get("stream_options") or {})
        stream_opts["include_usage"] = True
        req_payload["stream_options"] = stream_opts

        body_bytes = json.dumps(
            req_payload, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")

        req_headers = {
            "Host": f"{host}:{port}",
            "Connection": "close",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Content-Length": str(len(body_bytes)),
        }
        if request_metrics:
            req_headers["X-NInfer-Metrics"] = "1"

        header_blob = (
            f"POST {full_path} HTTP/1.1\r\n"
            + "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
            + "\r\n"
        ).encode("latin-1")

        result = ChatStreamResult()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}

        writer: asyncio.StreamWriter | None = None
        t_start_ns = time.perf_counter_ns()
        t_first_ns: int | None = None
        t_prev_ns: int | None = None

        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), timeout=min(to, 30.0)
            )
            t_start_ns = time.perf_counter_ns()
            writer.write(header_blob)
            writer.write(body_bytes)
            await asyncio.wait_for(writer.drain(), timeout=to)

            status, resp_headers = await _read_headers(reader, to)
            result.http_status = status

            if status != 200:
                raw_err = await _read_body(reader, resp_headers, to)
                result.error = f"HTTP {status}: {raw_err.decode('utf-8', errors='replace')[:400]}"
                result.client_e2e_ms = (time.perf_counter_ns() - t_start_ns) / 1e6
                return result

            async for line in _iter_sse_lines(reader, resp_headers, to):
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break
                now_ns = time.perf_counter_ns()
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError as exc:
                    result.error = f"Malformed SSE JSON: {exc}"
                    continue

                if isinstance(evt, dict) and "error" in evt:
                    result.error = f"SSE error payload: {evt['error']}"
                    break

                result.sse_chunks += 1
                if isinstance(evt.get("usage"), dict):
                    result.usage = evt["usage"]
                if isinstance(evt.get("ninfer_metrics"), dict):
                    result.ninfer_metrics = evt["ninfer_metrics"]

                kind = evt.get("type")
                if kind == "message_stop":
                    break
                if kind == "message_delta":
                    # The final Messages usage and ninfer_metrics are siblings of delta.
                    result.finish_reason = (evt.get("delta") or {}).get("stop_reason")
                    continue
                if kind == "content_block_delta":
                    delta = evt.get("delta") or {}
                    c_delta = delta.get("text")
                    r_delta = delta.get("thinking")
                else:
                    choices = evt.get("choices") or []
                    if not choices:
                        continue
                    ch0 = choices[0]
                    if ch0.get("finish_reason") is not None:
                        result.finish_reason = ch0["finish_reason"]
                    delta = ch0.get("delta") or {}
                    c_delta = delta.get("content")
                    r_delta = delta.get("reasoning_content") or delta.get("reasoning")
                has_output = False
                if c_delta:
                    content_parts.append(c_delta)
                    has_output = True
                if r_delta:
                    reasoning_parts.append(r_delta)
                    has_output = True

                tc_deltas = delta.get("tool_calls") or []
                for tc in tc_deltas:
                    idx = int(tc.get("index", 0))
                    entry = tool_acc.setdefault(
                        idx,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                        has_output = True
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
                        has_output = True

                if has_output:
                    if t_first_ns is None:
                        t_first_ns = now_ns
                    elif t_prev_ns is not None:
                        result.chunk_itl_ms.append((now_ns - t_prev_ns) / 1e6)
                    t_prev_ns = now_ns

            t_end_ns = time.perf_counter_ns()
            result.content = "".join(content_parts)
            result.reasoning = "".join(reasoning_parts)
            result.tool_calls = [tool_acc[k] for k in sorted(tool_acc)]
            result.client_e2e_ms = (t_end_ns - t_start_ns) / 1e6
            if t_first_ns is not None:
                result.client_ttft_ms = (t_first_ns - t_start_ns) / 1e6
            return result
        except Exception as exc:
            result.error = str(exc)
            result.client_e2e_ms = (time.perf_counter_ns() - t_start_ns) / 1e6
            return result
        finally:
            if writer is not None:
                writer.close()
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
