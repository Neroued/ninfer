"""Server lifecycle manager, VRAM guard, runtime GPU telemetry, and observability snapshots."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import socket
import statistics
import subprocess
import time
from collections import Counter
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
        consecutive_failures = 0
        while not self._stop_event.is_set():
            snap = await asyncio.to_thread(collect_gpu_snapshot, self.device_id)
            if snap is None:
                consecutive_failures += 1
                # Stop early if GPU CLI is missing (no samples yet), or after 5 consecutive timeouts.
                if (not self._samples and consecutive_failures >= 2) or consecutive_failures >= 5:
                    return
            else:
                consecutive_failures = 0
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


async def _observation(client: AsyncHttpClient, path: str) -> dict[str, Any]:
    resp = await client.get_json(path, timeout_s=10.0)
    if resp.status != 200 or not isinstance(resp.data, dict):
        raise RuntimeError(f"GET {path} failed ({resp.status}): {resp.error or resp.body_text[:200]}")
    return resp.data


async def fetch_service_info(
    client: AsyncHttpClient, model_id: str | None = None
) -> dict[str, Any]:
    """Keep the router inventory and attach full inventories for the selected model."""
    info = await _observation(client, "/obs/info")
    if "workers" not in info:
        return info

    # Hello contains only a summary. Limits, startup timings and rank memory need a drill-down.
    target = model_id or info.get("configured_model_id")
    selected = []
    for worker in info["workers"]:
        if not worker.get("connected", True) or not worker.get("hello_received", True):
            continue
        embedded = worker.get("info") or {}
        advertised = worker.get("model_id") or embedded.get("model", {}).get("model_id")
        if not target:
            target = advertised
        if advertised == target:
            selected.append(worker)
    if not selected:
        raise RuntimeError(f"No connected worker for {target or 'any model'} in /obs/info")

    async def attach(worker: dict[str, Any]) -> None:
        if not worker.get("info"):
            worker["info"] = await _observation(client, f"/obs/workers/{worker['instance_id']}/info")

    await asyncio.gather(*(attach(w) for w in selected))
    info["workers"] = selected
    return info


def stage_engines(info: dict[str, Any], stage: str = "decode") -> list[dict[str, Any]]:
    """A unified engine participates in both stages. Dedicated pools can differ in size."""
    if "workers" not in info:
        return [info]
    engines = [w["info"] for w in info["workers"] if w.get("info")]
    return [e for e in engines if e.get("role", "unified") in (stage, "unified")]


def reference_engine(info: dict[str, Any]) -> dict[str, Any]:
    engines = stage_engines(info) or stage_engines(info, "prefill")
    return engines[0] if engines else {}


def rank_zero(info: dict[str, Any]) -> dict[str, Any]:
    ranks = info.get("ranks")
    return ranks[0] if ranks else {}


def check_vram_headroom(
    boot_info: dict[str, Any], *, allow_low_vram: bool = False
) -> dict[str, Any]:
    rank = rank_zero(reference_engine(boot_info))
    mem = rank.get("memory") or {}
    if "device_free_post_boot_bytes" not in mem:
        return {"checked": False, "low_vram_headroom": None, "reason": "rank memory unavailable"}
    unified = bool(rank.get("unified_memory", False))
    free_bytes = int(mem["device_free_post_boot_bytes"])
    free_mib = free_bytes / (1024.0 * 1024.0)
    low_headroom = (not unified) and (free_bytes < MIN_DISCRETE_FREE_BYTES)
    status = {
        "checked": True,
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


_STEP_COUNTERS = (
    "steps", "rows", "prefill_rows", "decode_rows", "spec_rows", "input_tokens",
    "committed_tokens", "drafted_tokens", "accepted_tokens", "total_latency_ns",
    "busy_cadence_ns", "steady_steps", "steady_tokens", "steady_ns",
)
_STEP_KINDS = ("prefill", "decode", "speculative_verify", "mixed")


def _counter_delta(
    before: dict[str, Any], after: dict[str, Any], keys: tuple[str, ...]
) -> dict[str, int]:
    delta = {key: after.get(key, 0) - before.get(key, 0) for key in keys}
    if any(value < 0 for value in delta.values()):
        raise RuntimeError("Observability counters reset during the benchmark wave")
    return delta


def _step_summary(counts: dict[str, int]) -> dict[str, Any]:
    steps = counts["steps"]
    steady = counts["steady_steps"]
    steady_ns = counts["steady_ns"]
    drafted = counts["drafted_tokens"]
    return {
        **counts,
        "step_latency_mean_ms": counts["total_latency_ns"] / 1e6 / steps if steps else None,
        "step_cadence_ms": counts["busy_cadence_ns"] / 1e6 / steps if steps else None,
        "steady_seconds": steady_ns / 1e9,
        "steady_cadence_ms": steady_ns / 1e6 / steady if steady else None,
        "steady_decode_tokens_per_second": (
            counts["steady_tokens"] * 1e9 / steady_ns if steady_ns else None
        ),
        "speculative_acceptance_rate": counts["accepted_tokens"] / drafted if drafted else None,
    }


def _counters(snapshot: dict[str, Any]) -> dict[str, int]:
    if "cluster_totals" in snapshot:
        c = snapshot["cluster_totals"]
        return {
            **{key: c.get(key, 0) for key in (
                "computed_prefill_tokens", "reused_prompt_tokens", "committed_decode_tokens",
                "decode_steps", "decode_row_rounds", "preemptions", "spec_row_rounds",
            )},
            "speculative_drafts_proposed": c.get("spec_drafts_proposed", 0),
            "speculative_drafts_accepted": c.get("spec_drafts_accepted", 0),
        }
    tokens = snapshot.get("tokens", {})
    scheduling = snapshot.get("scheduling", {})
    spec = snapshot.get("speculative", {})
    return {
        "computed_prefill_tokens": tokens.get("computed_prefill", 0),
        "reused_prompt_tokens": tokens.get("reused_prompt", 0),
        "committed_decode_tokens": tokens.get("committed_decode", 0),
        "generated_total": tokens.get("generated_total", 0),
        "decode_steps": scheduling.get("decode_steps", 0),
        "decode_row_rounds": scheduling.get("decode_row_rounds", 0),
        "preemptions": scheduling.get("preemptions", 0),
        "optimistic_rollbacks": scheduling.get("optimistic_rollbacks", 0),
        "speculative_drafts_proposed": spec.get("drafts_proposed", 0),
        "speculative_drafts_accepted": spec.get("drafts_accepted", 0),
        "spec_row_rounds": spec.get("spec_row_rounds", 0),
        "fallback_steps": spec.get("fallback_steps", 0),
    }


def compute_stats_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Diff drained /obs/snapshot counters. Derive rates only after subtraction."""
    previous = before.get("worker_snapshots") or {"": before}
    current = after.get("worker_snapshots") or {"": after}
    if previous.keys() != current.keys():
        raise RuntimeError("Worker membership changed during the benchmark wave")

    totals: Counter[str] = Counter()
    buckets = {kind: Counter() for kind in _STEP_KINDS}
    decode_engines = []
    for worker_id, end in current.items():
        start = previous[worker_id]
        counters = _counters(end)
        totals.update(_counter_delta(_counters(start), counters, tuple(counters)))
        for kind, bucket in buckets.items():
            initial = start.get("steps", {}).get(kind, {})
            final = end.get("steps", {}).get(kind, {})
            bucket.update(_counter_delta(initial, final, _STEP_COUNTERS))
        if end.get("instance", {}).get("role") != "prefill":
            decode_engines.append((start, end))

    # Batch indices are global within one engine, never across independent decode engines.
    by_batch = {}
    if len(decode_engines) == 1:
        start, end = decode_engines[0]
        baseline = {b["batch"]: b for b in start.get("steps", {}).get("decode_by_batch", [])}
        for bucket in end.get("steps", {}).get("decode_by_batch", []):
            batch = bucket["batch"]
            delta = _counter_delta(baseline.get(batch, {}), bucket, _STEP_COUNTERS)
            if delta["steps"] > 0:
                by_batch[str(batch)] = _step_summary(delta)

    drafted = totals["speculative_drafts_proposed"]
    steps = totals["decode_steps"]
    # Router peak_pressure_ratio is the highest current pressure among connected workers.
    # Lifetime maxima are only available on the engines themselves.
    peaks = [end.get("context", {}).get("device", {}).get("lifetime_max_pressure_ratio")
             for end in current.values()]
    return {
        "totals": {
            **totals,
            "speculative_acceptance_rate": (
                totals["speculative_drafts_accepted"] / drafted if drafted else None
            ),
            "average_batch": totals["decode_row_rounds"] / steps if steps else None,
        },
        "steps": {
            **{kind: _step_summary(counts) for kind, counts in buckets.items()},
            "decode_engine_count": len(decode_engines),
            "decode_by_batch": by_batch,
        },
        "lifetime_max_pressure_ratio": max(peaks) if None not in peaks else None,
    }


def resolve_batch_bucket(
    stats_delta: dict[str, Any],
    concurrency: int,
    *,
    dp_size: int = 1,
) -> tuple[dict[str, Any], int | None, str]:
    """Resolves the exact global full-batch decode bucket from /obs/snapshot steps.decode_by_batch.

    ninfer-serve's StepMetricsTable always indexes decode_by_batch by global active decode
    rows across all replicas (CC). Returns ``(bucket_dict, matched_batch_int, match_kind)``
    where ``match_kind`` is ``"exact_global"`` or ``"missing"``—never silently substituting
    a smaller transient ramp-up bucket (such as CC // dp_size).
    """
    _ = dp_size
    by_b = (stats_delta.get("steps") or {}).get("decode_by_batch") or {}
    g_bucket = by_b.get(str(concurrency))
    if isinstance(g_bucket, dict) and (g_bucket.get("steady_steps", 0) > 0 or g_bucket.get("steps", 0) > 0):
        return g_bucket, concurrency, "exact_global"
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


async def wait_server_drained(
    client: AsyncHttpClient, timeout_s: float = 30.0, *, model_id: str | None = None
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snapshot = await _observation(client, "/obs/snapshot")
        requests = snapshot["requests"]
        if not requests["active"] and not requests["queued"]:
            # Router rollups arrive asynchronously. Read idle engines at the measurement
            # boundaries for exact counters and full step buckets, outside timed intervals.
            workers = [
                w["instance_id"] for w in snapshot.get("workers", [])
                if w.get("healthy") and (not model_id or w.get("model_id") == model_id)
            ]
            if not workers:
                return snapshot
            details = await asyncio.gather(*(
                _observation(client, f"/obs/workers/{worker}/snapshot") for worker in workers
            ))
            if all(not s["requests"]["active"] and not s["requests"]["queued"] for s in details):
                snapshot["worker_snapshots"] = dict(zip(workers, details))
                return snapshot
        await asyncio.sleep(0.05)
    raise TimeoutError(f"Server did not drain within {timeout_s:g}s")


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
                    self.boot_info = await fetch_service_info(client)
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
