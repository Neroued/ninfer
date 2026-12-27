"""Server lifecycle manager, VRAM guard, runtime GPU telemetry, and DP-aware /stats delta."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import socket
import statistics
import subprocess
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


def _parse_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or s.upper() in ("N/A", "[N/A]", "[NOT SUPPORTED]", "NA", "-"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _resolve_nvidia_smi() -> str | None:
    """Finds nvidia-smi on native Linux or WSL2 (/usr/lib/wsl/lib/nvidia-smi)."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    wsl_path = Path("/usr/lib/wsl/lib/nvidia-smi")
    if wsl_path.is_file():
        return str(wsl_path)
    return None


def collect_gpu_snapshot(device_id: int = 0) -> dict[str, Any] | None:
    """Captures one instantaneous GPU snapshot via nvidia-smi (or None if unavailable)."""
    smi = _resolve_nvidia_smi()
    if not smi:
        return None
    try:
        cp = subprocess.run(
            [
                smi,
                f"--id={device_id}",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,"
                "clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu",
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
            "gpu_util_pct": parts[9] if len(parts) >= 10 else "[N/A]",
        }
    except Exception:
        return None


def _summarize_series(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    s = sorted(values)
    return {
        "min": round(s[0], 1),
        "median": round(statistics.median(s), 1),
        "max": round(s[-1], 1),
    }


class GpuTelemetrySampler:
    """Lightweight async background sampler recording under-load GPU clocks, temp, and power."""

    def __init__(
        self,
        *,
        device_id: int = 0,
        interval_s: float = 2.0,
        enabled: bool = True,
    ) -> None:
        self.device_id = device_id
        self.interval_s = max(0.5, float(interval_s))
        self.enabled = enabled
        self._samples: list[dict[str, Any]] = []
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            snap = await asyncio.to_thread(collect_gpu_snapshot, self.device_id)
            if snap is None:
                # GPU CLI unavailable on this host; stop polling quietly.
                return
            self._samples.append(snap)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                continue

    async def __aenter__(self) -> GpuTelemetrySampler:
        if self.enabled:
            self._stop_event.clear()
            self._task = asyncio.create_task(self._poll_loop())
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._task is not None:
            self._stop_event.set()
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except Exception:
                self._task.cancel()
            self._task = None

    def summary(self) -> dict[str, Any] | None:
        if not self._samples:
            return None
        sm_vals = [v for s in self._samples if (v := _parse_float(str(s.get("sm_clock_mhz", "")))) is not None]
        mem_vals = [v for s in self._samples if (v := _parse_float(str(s.get("mem_clock_mhz", "")))) is not None]
        temp_vals = [v for s in self._samples if (v := _parse_float(str(s.get("temperature_c", "")))) is not None]
        pwr_vals = [v for s in self._samples if (v := _parse_float(str(s.get("power_draw_w", "")))) is not None]

        # Separate actively loaded samples: prefer utilization.gpu >= 50% (avoids WSL2 desktop
        # mid-clock P-states ~1100 MHz during model loading triggering false throttle alarms),
        # falling back to SM clock > 500 MHz when utilization.gpu is unsupported.
        has_util = any(_parse_float(str(s.get("gpu_util_pct", ""))) is not None for s in self._samples)
        loaded_sm: list[float] = []
        loaded_pwr: list[float] = []
        loaded_temp: list[float] = []
        for s in self._samples:
            sm_v = _parse_float(str(s.get("sm_clock_mhz", "")))
            util_v = _parse_float(str(s.get("gpu_util_pct", "")))
            is_loaded = (util_v is not None and util_v >= 50.0) if has_util else (sm_v is not None and sm_v > 500.0)
            if is_loaded:
                if sm_v is not None:
                    loaded_sm.append(sm_v)
                if (pv := _parse_float(str(s.get("power_draw_w", "")))) is not None:
                    loaded_pwr.append(pv)
                if (tv := _parse_float(str(s.get("temperature_c", "")))) is not None:
                    loaded_temp.append(tv)

        active_sm = loaded_sm if loaded_sm else sm_vals
        active_pwr = loaded_pwr if loaded_pwr else pwr_vals
        active_temp = loaded_temp if loaded_temp else temp_vals
        throttle_warn = False
        if len(loaded_sm) >= 3 and max(loaded_sm) > 0.0:
            if min(loaded_sm) < 0.85 * max(loaded_sm):
                throttle_warn = True

        return {
            "device_id": self.device_id,
            "samples": len(self._samples),
            "loaded_samples": len(loaded_sm),
            "sm_clock_mhz": _summarize_series(active_sm),
            "mem_clock_mhz": _summarize_series(mem_vals),
            "temperature_c": _summarize_series(active_temp),
            "power_draw_w": _summarize_series(active_pwr),
            "clock_throttle_warning": throttle_warn,
        }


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

    step_lat_ms = (total_latency_ns / 1e6 / steps) if steps > 0 else None
    step_cad_ms = (busy_cadence_ns / 1e6 / steps) if steps > 0 else None
    steady_cad_ms = (steady_ns / 1e6 / steady_steps) if steady_steps > 0 else None

    return {
        "steps": steps,
        "rows": rows,
        "input_tokens": input_tokens,
        "committed_tokens": committed_tokens,
        "drafted_tokens": drafted_tokens,
        "accepted_tokens": accepted_tokens,
        "total_latency_ns": total_latency_ns,
        "busy_cadence_ns": busy_cadence_ns,
        "step_latency_mean_ms": step_lat_ms,
        "step_cadence_ms": step_cad_ms,
        "steady_steps": steady_steps,
        "steady_tokens": steady_tokens,
        "steady_seconds": steady_ns / 1e9,
        "steady_cadence_ms": steady_cad_ms,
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


def resolve_batch_bucket(
    stats_delta: dict[str, Any],
    concurrency: int,
    *,
    dp_size: int = 1,
) -> tuple[dict[str, Any], int | None, str]:
    """Resolves the exact full-batch decode bucket for both single-replica and DP > 1 servers.

    Returns ``(bucket_dict, matched_batch_int, match_kind)`` where ``match_kind`` is one of
    ``"exact_global"``, ``"dp_local"``, or ``"missing"``. Never silently substitutes an
    unrelated batch size.
    """
    by_b = (stats_delta.get("steps") or {}).get("decode_by_batch") or {}
    g_key = str(concurrency)
    g_bucket = by_b.get(g_key)
    if isinstance(g_bucket, dict) and (g_bucket.get("steady_steps", 0) > 0 or g_bucket.get("steps", 0) > 0):
        # When dp_size > 1, check if local_b also exists and has steady_steps while global does not.
        if dp_size > 1 and g_bucket.get("steady_steps", 0) == 0 and concurrency % dp_size == 0:
            local_b = concurrency // dp_size
            l_bucket = by_b.get(str(local_b))
            if isinstance(l_bucket, dict) and l_bucket.get("steady_steps", 0) > 0:
                return l_bucket, local_b, "dp_local"
        return g_bucket, concurrency, "exact_global"

    if dp_size > 1 and concurrency % dp_size == 0:
        local_b = concurrency // dp_size
        l_bucket = by_b.get(str(local_b))
        if isinstance(l_bucket, dict) and (l_bucket.get("steady_steps", 0) > 0 or l_bucket.get("steps", 0) > 0):
            return l_bucket, local_b, "dp_local"

    return {}, None, "missing"


def compute_normalized_decode(
    *,
    concurrency: int,
    step_ms: float | None,
    cadence_ms: float | None,
    norm_tokens_per_step: float | None,
    world_size: int = 1,
) -> dict[str, float | None]:
    """Computes acceptance-decoupled normalized throughput and TPOT for a fixed tokens/step anchor."""
    eff_ms = cadence_ms if (cadence_ms is not None and cadence_ms > 0.0) else step_ms
    if norm_tokens_per_step is None or norm_tokens_per_step <= 0.0 or eff_ms is None or eff_ms <= 0.0:
        return {
            "norm_tokens_per_step": norm_tokens_per_step,
            "norm_decode_tokens_per_second": None,
            "norm_decode_tokens_per_second_per_rank": None,
            "norm_tpot_ms": None,
        }
    total_tps = (concurrency * norm_tokens_per_step * 1000.0) / eff_ms
    per_rank_tps = total_tps / max(1, int(world_size))
    tpot_ms = eff_ms / norm_tokens_per_step
    return {
        "norm_tokens_per_step": float(norm_tokens_per_step),
        "norm_decode_tokens_per_second": total_tps,
        "norm_decode_tokens_per_second_per_rank": per_rank_tps,
        "norm_tpot_ms": tpot_ms,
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
