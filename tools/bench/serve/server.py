"""Server lifecycle manager, pre-flight VRAM guard, hardware snapshot, and /stats delta."""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .http_client import AsyncHttpClient


MIN_DISCRETE_FREE_BYTES = 512 * 1024 * 1024  # 512 MiB anti-Sysmem-Fallback guard


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def collect_git_metadata(repo_root: Path) -> dict[str, Any]:
    def _git(*args: str) -> str | None:
        try:
            cp = subprocess.run(
                ["git", *args],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return cp.stdout.strip() if cp.returncode == 0 else None
        except Exception:
            return None

    head = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    porcelain = _git("status", "--porcelain")
    return {
        "commit": head,
        "branch": branch,
        "dirty": bool(porcelain),
    }


def collect_gpu_snapshot(device_id: int = 0) -> dict[str, Any] | None:
    try:
        cp = subprocess.run(
            [
                "nvidia-smi",
                f"--id={device_id}",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,"
                "clocks.sm,clocks.mem,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if cp.returncode != 0 or not cp.stdout.strip():
            return None
        parts = [p.strip() for p in cp.stdout.strip().splitlines()[0].split(",")]
        if len(parts) < 9:
            return {"raw": cp.stdout.strip()}
        return {
            "device_id": device_id,
            "name": parts[0],
            "driver_version": parts[1],
            "memory_total_mib": parts[2],
            "memory_used_mib": parts[3],
            "memory_free_mib": parts[4],
            "sm_clock_mhz": parts[5],
            "mem_clock_mhz": parts[6],
            "temperature_c": parts[7],
            "power_draw_w": parts[8],
        }
    except Exception:
        return None


def check_vram_headroom(
    boot_info: dict[str, Any], *, allow_low_vram: bool = False
) -> dict[str, Any]:
    hw = boot_info.get("hardware") or {}
    mem = boot_info.get("memory") or {}
    unified = bool(hw.get("unified_memory", False))
    free_bytes = int(mem.get("device_free_post_boot_bytes", 0))
    free_mib = free_bytes / (1024.0 * 1024.0)
    low_headroom = (not unified) and (free_bytes < MIN_DISCRETE_FREE_BYTES)
    status = {
        "unified_memory": unified,
        "device_free_post_boot_bytes": free_bytes,
        "device_free_post_boot_mib": round(free_mib, 1),
        "low_vram_headroom": low_headroom,
    }
    if low_headroom and not allow_low_vram:
        raise RuntimeError(
            f"Pre-flight VRAM guard triggered: discrete GPU has only {free_mib:.1f} MiB free "
            f"after warmup (< 512 MiB threshold), risking WDDM/driver sysmem fallback and half-speed "
            f"results. Pass --device-headroom 4G (or --allow-low-vram-headroom to override)."
        )
    return status


def _bucket_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    b = before or {}
    a = after or {}

    def _d(key: str) -> int:
        return max(0, int(a.get(key, 0)) - int(b.get(key, 0)))

    def _ns_total(bucket: dict[str, Any], raw_key: str, mean_ms_key: str) -> int:
        if raw_key in bucket and bucket[raw_key] is not None:
            return int(bucket[raw_key])
        steps_val = int(bucket.get("steps", 0))
        mean_ms = float(bucket.get(mean_ms_key, 0.0))
        return int(round(mean_ms * steps_val * 1e6))

    steps = _d("steps")
    rows = _d("rows")
    input_tokens = _d("input_tokens")
    committed_tokens = _d("committed_tokens")
    drafted_tokens = _d("drafted_tokens")
    accepted_tokens = _d("accepted_tokens")
    total_latency_ns = max(
        0,
        _ns_total(a, "total_latency_ns", "latency_mean_ms")
        - _ns_total(b, "total_latency_ns", "latency_mean_ms"),
    )
    busy_cadence_ns = max(
        0,
        _ns_total(a, "busy_cadence_ns", "cadence_ms")
        - _ns_total(b, "busy_cadence_ns", "cadence_ms"),
    )
    steady_steps = _d("steady_steps")
    steady_tokens = _d("steady_tokens")
    steady_ns = _d("steady_ns")

    return {
        "steps": steps,
        "rows": rows,
        "input_tokens": input_tokens,
        "committed_tokens": committed_tokens,
        "drafted_tokens": drafted_tokens,
        "accepted_tokens": accepted_tokens,
        "total_latency_ns": total_latency_ns,
        "busy_cadence_ns": busy_cadence_ns,
        "step_latency_mean_ms": (total_latency_ns / 1e6 / steps) if steps > 0 else None,
        "step_cadence_ms": (busy_cadence_ns / 1e6 / steps) if steps > 0 else None,
        "steady_steps": steady_steps,
        "steady_tokens": steady_tokens,
        "steady_seconds": steady_ns / 1e9,
        "steady_cadence_ms": (steady_ns / 1e6 / steady_steps) if steady_steps > 0 else None,
        "steady_decode_tokens_per_second": (
            (steady_tokens * 1e9 / steady_ns) if steady_ns > 0 else None
        ),
        "speculative_acceptance_rate": (accepted_tokens / drafted_tokens) if drafted_tokens > 0 else None,
    }


def compute_stats_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Computes exact monotonic counter deltas between two GET /stats snapshots."""
    bt = before.get("totals") or {}
    at = after.get("totals") or {}

    def _dt(key: str) -> int:
        return max(0, int(at.get(key, 0)) - int(bt.get(key, 0)))

    bs = before.get("steps") or {}
    as_ = after.get("steps") or {}

    before_by_b = {
        int(item["batch"]): item for item in (bs.get("decode_by_batch") or []) if "batch" in item
    }
    after_by_b = {
        int(item["batch"]): item for item in (as_.get("decode_by_batch") or []) if "batch" in item
    }
    by_batch: dict[str, dict[str, Any]] = {}
    for batch_sz in sorted(after_by_b.keys()):
        delta = _bucket_delta(before_by_b.get(batch_sz), after_by_b[batch_sz])
        if delta["steps"] > 0:
            by_batch[str(batch_sz)] = delta

    drafted = _dt("speculative_drafts_proposed")
    accepted = _dt("speculative_drafts_accepted")
    computed_prefill = _dt("computed_prefill_tokens")
    reused_prompt = _dt("reused_prompt_tokens")
    committed_decode = _dt("committed_decode_tokens")
    decode_rounds = _dt("decode_rounds")
    decode_row_rounds = _dt("decode_row_rounds")

    amem = after.get("memory") or {}
    return {
        "totals": {
            "computed_prefill_tokens": computed_prefill,
            "reused_prompt_tokens": reused_prompt,
            "committed_decode_tokens": committed_decode,
            "decode_rounds": decode_rounds,
            "decode_row_rounds": decode_row_rounds,
            "speculative_drafts_proposed": drafted,
            "speculative_drafts_accepted": accepted,
            "speculative_acceptance_rate": (accepted / drafted) if drafted > 0 else None,
            "preemptions": _dt("preemptions"),
            "optimistic_rollbacks": _dt("optimistic_rollbacks"),
            "average_batch": (decode_row_rounds / decode_rounds) if decode_rounds > 0 else None,
        },
        "steps": {
            "prefill": _bucket_delta(bs.get("prefill"), as_.get("prefill")),
            "decode": _bucket_delta(bs.get("decode"), as_.get("decode")),
            "speculative_verify": _bucket_delta(
                bs.get("speculative_verify"), as_.get("speculative_verify")
            ),
            "decode_by_batch": by_batch,
        },
        "peak_kv_utilization": float(amem.get("peak_kv_utilization", 0.0)),
    }


async def wait_server_drained(client: AsyncHttpClient, timeout_s: float = 30.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_stats: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = await client.get_json("/stats", timeout_s=10.0)
        if resp.status == 200 and isinstance(resp.data, dict):
            last_stats = resp.data
            reqs = resp.data.get("requests") or {}
            active = int(reqs.get("active", 0))
            queued = int(reqs.get("queued", 0))
            if active == 0 and queued == 0:
                return last_stats
        await asyncio.sleep(0.05)
    return last_stats


class ManagedServer:
    """Async context manager that launches and cleanly tears down one ninfer-serve instance."""

    def __init__(
        self,
        cmd: list[str],
        port: int,
        log_path: Path,
        *,
        ready_timeout_s: float = 180.0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.cmd = cmd
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        self.ready_timeout_s = ready_timeout_s
        self.env = env
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_fp: Any = None
        self.boot_info: dict[str, Any] = {}

    async def __aenter__(self) -> ManagedServer:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = open(self.log_path, "wb")
        full_env = dict(os.environ)
        if self.env:
            full_env.update(self.env)
        self._proc = subprocess.Popen(
            self.cmd,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
            env=full_env,
            start_new_session=True,
        )
        client = AsyncHttpClient(self.base_url, timeout_s=10.0)
        deadline = time.monotonic() + self.ready_timeout_s
        try:
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    tail = self._read_log_tail()
                    raise RuntimeError(
                        f"ninfer-serve exited early (code={self._proc.returncode}). "
                        f"Log tail ({self.log_path}):\n{tail}"
                    )
                resp = await client.get_json("/health", timeout_s=2.0)
                if resp.status == 200:
                    info = await client.get_json("/v1/system/info", timeout_s=5.0)
                    if info.status == 200 and isinstance(info.data, dict):
                        self.boot_info = info.data
                    return self
                await asyncio.sleep(0.25)
            tail = self._read_log_tail()
            raise TimeoutError(
                f"Timed out waiting {self.ready_timeout_s:.0f}s for ninfer-serve on {self.base_url}. "
                f"Log tail ({self.log_path}):\n{tail}"
            )
        except Exception:
            await self.stop()
            raise

    def _read_log_tail(self, lines: int = 30) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
            return "\n".join(text.splitlines()[-lines:])
        except Exception:
            return "<log unavailable>"

    async def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 10.0
            while self._proc.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
            if self._proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self._proc.wait(timeout=5)
        self._proc = None
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()
