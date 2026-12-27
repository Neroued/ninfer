"""Pure-stdlib SVG chart generator for NInfer workstation and SLA serving benchmarks."""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any


# Clean colorblind-safe publication palette (white canvas, dark ink).
COLOR_BG = "#ffffff"
COLOR_PANEL = "#fafbfc"
COLOR_BORDER = "#d0d7de"
COLOR_GRID = "#e8edf2"
COLOR_TEXT = "#1f2328"
COLOR_MUTED = "#59636e"
COLOR_BLUE = "#0969da"
COLOR_ORANGE = "#d95f02"
COLOR_GREEN = "#1a7f37"
COLOR_PURPLE = "#8250df"
COLOR_RED = "#cf222e"
FONT_STACK = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _nice_max(val: float) -> float:
    if val <= 0.0 or not math.isfinite(val):
        return 1.0
    exp = math.floor(math.log10(val))
    base = 10.0 ** exp
    frac = val / base
    for step in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
        if frac <= step:
            return step * base
    return 10.0 * base


def _fmt_k(val: float) -> str:
    if val >= 10000:
        return f"{val / 1000:.0f}k"
    if val >= 1000:
        return f"{val / 1000:.1f}k"
    if val >= 100:
        return f"{val:.0f}"
    if val >= 10:
        return f"{val:.1f}"
    return f"{val:.2f}"


def _fmt_ctx_label(toks: int) -> str:
    if toks >= 1024 and toks % 1024 == 0:
        return f"{toks // 1024}K"
    if toks >= 1000:
        return f"{toks / 1000:.0f}K"
    return str(toks)


class _SvgPanel:
    """Minimal categorical-X / linear-Y chart panel emitting clean SVG primitives."""

    def __init__(
        self,
        *,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        x_label: str,
        y_label: str,
        x_categories: list[str],
        y_max: float,
    ) -> None:
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.title = title
        self.x_label = x_label
        self.y_label = y_label
        self.x_categories = x_categories
        self.y_max = _nice_max(y_max * 1.12)
        self.ml = 58.0
        self.mr = 18.0
        self.mt = 48.0
        self.mb = 46.0
        self.pw = max(40.0, w - self.ml - self.mr)
        self.ph = max(40.0, h - self.mt - self.mb)
        self.elements: list[str] = []
        self.legend: list[tuple[str, str, str]] = []  # (label, color, style)

    def px(self, idx: int) -> float:
        n = len(self.x_categories)
        if n <= 1:
            return self.x + self.ml + self.pw * 0.5
        return self.x + self.ml + (self.pw * idx) / (n - 1)

    def py(self, val: float) -> float:
        clamped = max(0.0, min(self.y_max, val))
        return self.y + self.mt + self.ph * (1.0 - clamped / self.y_max)

    def add_hline(self, val: float, *, color: str, label: str) -> None:
        if val <= 0.0 or val > self.y_max:
            return
        yy = self.py(val)
        x0 = self.x + self.ml
        x1 = x0 + self.pw
        self.elements.append(
            f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x1:.1f}" y2="{yy:.1f}" '
            f'stroke="{color}" stroke-width="1.3" stroke-dasharray="5,4"/>'
        )
        self.elements.append(
            f'<text x="{x1 - 4:.1f}" y="{yy - 4:.1f}" text-anchor="end" '
            f'font-size="10" fill="{color}" font-weight="600">{_esc(label)}</text>'
        )

    def add_series(
        self,
        *,
        label: str,
        color: str,
        points: list[tuple[int, float, str | None]],
        dashed: bool = False,
    ) -> None:
        if not points:
            return
        self.legend.append((label, color, "dashed" if dashed else "solid"))
        coords = [(self.px(i), self.py(v), ann) for i, v, ann in points]
        if len(coords) >= 2:
            d = " ".join(f"{'M' if k == 0 else 'L'}{cx:.1f},{cy:.1f}" for k, (cx, cy, _) in enumerate(coords))
            dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
            self.elements.append(
                f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{dash_attr}/>'
            )
        for cx, cy, ann in coords:
            self.elements.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
            )
            if ann:
                self.elements.append(
                    f'<text x="{cx:.1f}" y="{cy - 8:.1f}" text-anchor="middle" '
                    f'font-size="9.5" fill="{color}" font-weight="600">{_esc(ann)}</text>'
                )

    def render(self) -> str:
        out: list[str] = []
        x0 = self.x + self.ml
        y0 = self.y + self.mt
        # Panel frame
        out.append(
            f'<rect x="{self.x:.1f}" y="{self.y:.1f}" width="{self.w:.1f}" height="{self.h:.1f}" '
            f'rx="6" fill="{COLOR_PANEL}" stroke="{COLOR_BORDER}" stroke-width="1"/>'
        )
        # Title
        out.append(
            f'<text x="{self.x + 14:.1f}" y="{self.y + 19:.1f}" font-size="12.5" '
            f'font-weight="600" fill="{COLOR_TEXT}">{_esc(self.title)}</text>'
        )
        # Y grid & ticks (4 intervals)
        for k in range(5):
            val = self.y_max * k / 4.0
            yy = self.py(val)
            out.append(
                f'<line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0 + self.pw:.1f}" y2="{yy:.1f}" '
                f'stroke="{COLOR_GRID}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{x0 - 7:.1f}" y="{yy + 3.5:.1f}" text-anchor="end" '
                f'font-size="10" fill="{COLOR_MUTED}">{_esc(_fmt_k(val))}</text>'
            )
        # Axes
        out.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y0 + self.ph:.1f}" '
            f'stroke="{COLOR_BORDER}" stroke-width="1.2"/>'
        )
        out.append(
            f'<line x1="{x0:.1f}" y1="{y0 + self.ph:.1f}" x2="{x0 + self.pw:.1f}" y2="{y0 + self.ph:.1f}" '
            f'stroke="{COLOR_BORDER}" stroke-width="1.2"/>'
        )
        # X ticks
        for idx, cat in enumerate(self.x_categories):
            cx = self.px(idx)
            out.append(
                f'<line x1="{cx:.1f}" y1="{y0 + self.ph:.1f}" x2="{cx:.1f}" y2="{y0 + self.ph + 4:.1f}" '
                f'stroke="{COLOR_BORDER}" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{cx:.1f}" y="{y0 + self.ph + 16:.1f}" text-anchor="middle" '
                f'font-size="10" fill="{COLOR_MUTED}">{_esc(cat)}</text>'
            )
        # Axis labels
        out.append(
            f'<text x="{x0 + self.pw * 0.5:.1f}" y="{self.y + self.h - 8:.1f}" text-anchor="middle" '
            f'font-size="10.5" fill="{COLOR_MUTED}">{_esc(self.x_label)}</text>'
        )
        ym = y0 + self.ph * 0.5
        out.append(
            f'<text x="{self.x + 15:.1f}" y="{ym:.1f}" text-anchor="middle" font-size="10.5" '
            f'fill="{COLOR_MUTED}" transform="rotate(-90 {self.x + 15:.1f} {ym:.1f})">{_esc(self.y_label)}</text>'
        )
        # Data elements
        out.extend(self.elements)
        # Compact dedicated legend row directly beneath the title (zero title overlap)
        if self.legend:
            lx = self.x + 14.0
            ly = self.y + 35.0
            for lbl, col, style in self.legend:
                dash_attr = ' stroke-dasharray="4,2"' if style == "dashed" else ""
                out.append(
                    f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 14:.1f}" y2="{ly - 3:.1f}" '
                    f'stroke="{col}" stroke-width="2.2"{dash_attr}/>'
                )
                out.append(
                    f'<text x="{lx + 18:.1f}" y="{ly:.1f}" font-size="10" fill="{COLOR_TEXT}">{_esc(lbl)}</text>'
                )
                lx += len(lbl) * 6.2 + 30.0
        return "\n".join(out)


def _wrap_svg(width: int, height: int, header_title: str, subtitle: str, body: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT_STACK}">\n'
        f'<rect width="{width}" height="{height}" fill="{COLOR_BG}"/>\n'
        f'<text x="18" y="24" font-size="15" font-weight="700" fill="{COLOR_TEXT}">{_esc(header_title)}</text>\n'
        f'<text x="18" y="41" font-size="11" fill="{COLOR_MUTED}">{_esc(subtitle)}</text>\n'
        f"{body}\n"
        "</svg>\n"
    )


def render_workstation_context_svg(
    *,
    results: dict[str, Any],
    title_prefix: str = "NInfer",
) -> str | None:
    ctx = (results.get("suites") or {}).get("context") or {}
    if not ctx:
        return None
    all_lengths: list[int] = sorted(
        {
            int(pt["target_tokens"])
            for run in ctx.values()
            for pt in (run.get("points") or [])
            if pt.get("status") == "ok"
        }
    )
    if not all_lengths:
        return None
    idx_map = {v: i for i, v in enumerate(all_lengths)}
    cats = [_fmt_ctx_label(v) for v in all_lengths]

    pf_series: dict[str, list[tuple[int, float, str | None]]] = {}
    dec_series: dict[str, list[tuple[int, float, str | None]]] = {}
    max_pf = 1.0
    max_dec = 1.0

    for mode_lbl, run in ctx.items():
        pf_pts: list[tuple[int, float, str | None]] = []
        dec_pts: list[tuple[int, float, str | None]] = []
        for pt in run.get("points") or []:
            if pt.get("status") != "ok":
                continue
            i = idx_map[int(pt["target_tokens"])]
            s = pt.get("summary") or {}
            pf = s.get("prefill_tokens_per_second_mean")
            ttft_ms = s.get("server_ttft_ms_mean")
            dec = s.get("decode_tokens_per_second_mean")
            acc = s.get("speculative_acceptance_rate_mean")
            if pf is not None and pf > 0:
                ann = f"{ttft_ms / 1000.0:.2f}s" if (ttft_ms is not None and mode_lbl == "none") else None
                pf_pts.append((i, float(pf), ann))
                max_pf = max(max_pf, float(pf))
            if dec is not None and dec > 0:
                ann = f"{dec:.0f} ({acc * 100:.0f}%)" if (acc is not None and mode_lbl != "none") else f"{dec:.0f}"
                dec_pts.append((i, float(dec), ann))
                max_dec = max(max_dec, float(dec))
        if pf_pts:
            pf_series[mode_lbl] = pf_pts
        if dec_pts:
            dec_series[mode_lbl] = dec_pts

    p1 = _SvgPanel(
        x=18, y=54, w=438, h=288,
        title="Cold Prefill Throughput (annotations: TTFT)",
        x_label="Context Length (tokens)", y_label="Prefill (tok/s)",
        x_categories=cats, y_max=max_pf,
    )
    if "spec" in pf_series:
        p1.add_series(label="spec", color=COLOR_BLUE, points=pf_series["spec"])
    if "none" in pf_series:
        p1.add_series(label="none", color=COLOR_MUTED, points=pf_series["none"], dashed=True)

    p2 = _SvgPanel(
        x=472, y=54, w=438, h=288,
        title="Single-Request Decode (tok/s)",
        x_label="Context Length (tokens)", y_label="Decode (tok/s)",
        x_categories=cats, y_max=max_dec,
    )
    if "spec" in dec_series:
        p2.add_series(label="spec", color=COLOR_ORANGE, points=dec_series["spec"])
    if "none" in dec_series:
        p2.add_series(label="none", color=COLOR_MUTED, points=dec_series["none"], dashed=True)

    return _wrap_svg(
        928, 358,
        f"{title_prefix} — Long-Context Profile",
        "Cold prefill (cached=0) and fixed-length single-request decode across context lengths",
        p1.render() + "\n" + p2.render(),
    )


def render_workstation_decode_svg(
    *,
    results: dict[str, Any],
    title_prefix: str = "NInfer",
) -> str | None:
    suites = results.get("suites") or {}
    step_suite = suites.get("step") or {}
    sat_suite = suites.get("saturation") or {}
    agentic_suite = suites.get("agentic") or {}

    step_bs: set[int] = set()
    for mode_data in step_suite.values():
        if not isinstance(mode_data, dict):
            continue
        for cl_run in (mode_data.get("by_context") or {}).values():
            for w in cl_run.get("waves") or []:
                if w.get("status") == "ok":
                    step_bs.add(int(w["concurrency"]))

    tp_bs: set[int] = set()
    for w in (sat_suite.get("waves") or []):
        if w.get("status") == "ok":
            tp_bs.add(int(w["concurrency"]))
    for cr in (agentic_suite.get("concurrency_runs") or []):
        if cr.get("status") == "ok":
            tp_bs.add(int(cr["concurrency"]))

    if not step_bs and not tp_bs:
        return None

    panels: list[str] = []
    # Left panel: Fixed-K step latency (ms)
    left_bs = sorted(step_bs or tp_bs)
    l_idx = {b: i for i, b in enumerate(left_bs)}
    max_step = 1.0
    step_lines: list[tuple[str, str, bool, list[tuple[int, float, str | None]]]] = []

    if step_suite:
        spec_ctxs = ((step_suite.get("spec") or {}).get("by_context") or {})
        palette = [COLOR_BLUE, COLOR_PURPLE, COLOR_GREEN]
        for ci, (cl_key, cl_run) in enumerate(sorted(spec_ctxs.items(), key=lambda kv: int(kv[0]))):
            pts: list[tuple[int, float, str | None]] = []
            for w in cl_run.get("waves") or []:
                if w.get("status") != "ok":
                    continue
                s = w.get("summary") or {}
                v = s.get("step_latency_mean_ms")
                if v is not None and v > 0:
                    pts.append((l_idx[int(w["concurrency"])], float(v), f"{v:.1f}"))
                    max_step = max(max_step, float(v))
            if pts:
                step_lines.append((f"spec @{_fmt_ctx_label(int(cl_key))}", palette[ci % len(palette)], False, pts))
        none_ctxs = ((step_suite.get("none") or {}).get("by_context") or {})
        for cl_key, cl_run in sorted(none_ctxs.items(), key=lambda kv: int(kv[0])):
            pts = []
            for w in cl_run.get("waves") or []:
                if w.get("status") != "ok":
                    continue
                v = (w.get("summary") or {}).get("step_latency_mean_ms")
                if v is not None and v > 0:
                    pts.append((l_idx[int(w["concurrency"])], float(v), f"{v:.1f}"))
                    max_step = max(max_step, float(v))
            if pts:
                step_lines.append((f"none @{_fmt_ctx_label(int(cl_key))}", COLOR_MUTED, True, pts))
    elif sat_suite.get("waves"):
        pts = []
        for w in sat_suite["waves"]:
            if w.get("status") != "ok":
                continue
            v = (w.get("summary") or {}).get("step_latency_mean_ms")
            if v is not None and v > 0:
                pts.append((l_idx[int(w["concurrency"])], float(v), f"{v:.1f}"))
                max_step = max(max_step, float(v))
        if pts:
            step_lines.append(("saturation step", COLOR_BLUE, False, pts))

    p1 = _SvgPanel(
        x=18, y=54, w=438, h=288,
        title="Full-Batch Step Latency (fixed-K ruler vs none)",
        x_label="Active Batch Size (B)", y_label="Step Latency (ms)",
        x_categories=[f"B={b}" for b in left_bs], y_max=max_step,
    )
    for lbl, col, dashed, pts in step_lines:
        p1.add_series(label=lbl, color=col, points=pts, dashed=dashed)
    panels.append(p1.render())

    # Right panel: Throughput scaling — Ceiling (saturation) vs Realistic (agentic)
    right_bs = sorted(tp_bs or step_bs)
    r_idx = {b: i for i, b in enumerate(right_bs)}
    max_tp = 1.0
    sat_pts: list[tuple[int, float, str | None]] = []
    for w in sat_suite.get("waves") or []:
        if w.get("status") != "ok":
            continue
        v = (w.get("summary") or {}).get("steady_decode_tokens_per_second")
        if v is not None and v > 0:
            sat_pts.append((r_idx[int(w["concurrency"])], float(v), _fmt_k(float(v))))
            max_tp = max(max_tp, float(v))
    ag_pts: list[tuple[int, float, str | None]] = []
    for cr in agentic_suite.get("concurrency_runs") or []:
        if cr.get("status") != "ok":
            continue
        v = (cr.get("summary") or {}).get("aggregate_decode_tokens_per_second")
        if v is not None and v > 0:
            ag_pts.append((r_idx[int(cr["concurrency"])], float(v), _fmt_k(float(v))))
            max_tp = max(max_tp, float(v))

    p2 = _SvgPanel(
        x=472, y=54, w=438, h=288,
        title="Throughput Scaling: Ceiling vs Realistic Agentic",
        x_label="Concurrency (C / B)", y_label="Decode Throughput (tok/s)",
        x_categories=[f"C={b}" for b in right_bs], y_max=max_tp,
    )
    if sat_pts:
        p2.add_series(label="saturation (ceiling)", color=COLOR_ORANGE, points=sat_pts)
    if ag_pts:
        p2.add_series(label="agentic (realistic)", color=COLOR_GREEN, points=ag_pts)
    panels.append(p2.render())

    return _wrap_svg(
        928, 358,
        f"{title_prefix} — Decode Scaling & Step Ruler",
        "Left: acceptance-decoupled step latency (fixed K) | Right: peak ceiling vs realistic multi-task throughput",
        "\n".join(panels),
    )


def render_sla_decode_svg(
    *,
    results: dict[str, Any],
    title_prefix: str = "NInfer SLA",
) -> str | None:
    sla_dec = (results.get("suites") or {}).get("sla_decode") or {}
    waves = [w for w in (sla_dec.get("waves") or []) if w.get("status") == "ok"]
    if not waves:
        return None
    ccs = [int(w["concurrency"]) for w in waves]
    cats = [f"CC={c}" for c in ccs]

    step_pts: list[tuple[int, float, str | None]] = []
    tpot_pts: list[tuple[int, float, str | None]] = []
    norm_pts: list[tuple[int, float, str | None]] = []
    real_pts: list[tuple[int, float, str | None]] = []
    max_ms = 1.0
    max_tps = 1.0

    for i, w in enumerate(waves):
        s = w.get("summary") or {}
        st = s.get("step_latency_mean_ms")
        ntpot = s.get("norm_tpot_ms")
        ntps = s.get("norm_decode_tokens_per_second")
        rtps = s.get("steady_decode_tokens_per_second") or s.get("aggregate_decode_tokens_per_second")
        if st is not None and st > 0:
            step_pts.append((i, float(st), f"{st:.1f}"))
            max_ms = max(max_ms, float(st))
        if ntpot is not None and ntpot > 0:
            tpot_pts.append((i, float(ntpot), f"{ntpot:.1f}"))
            max_ms = max(max_ms, float(ntpot))
        if ntps is not None and ntps > 0:
            norm_pts.append((i, float(ntps), _fmt_k(float(ntps))))
            max_tps = max(max_tps, float(ntps))
        if rtps is not None and rtps > 0:
            real_pts.append((i, float(rtps), _fmt_k(float(rtps))))
            max_tps = max(max_tps, float(rtps))

    sla_tpot = sla_dec.get("sla_tpot_ms")
    if sla_tpot is not None and sla_tpot > 0:
        max_ms = max(max_ms, float(sla_tpot) * 1.15)

    p1 = _SvgPanel(
        x=18, y=54, w=438, h=288,
        title="Step Latency & Normalized TPOT (ms)",
        x_label="Total Concurrency (CC)", y_label="Milliseconds (ms)",
        x_categories=cats, y_max=max_ms,
    )
    if sla_tpot is not None and sla_tpot > 0:
        p1.add_hline(float(sla_tpot), color=COLOR_RED, label=f"SLA TPOT {sla_tpot:.0f} ms")
    if step_pts:
        p1.add_series(label="step_ms", color=COLOR_BLUE, points=step_pts)
    if tpot_pts:
        p1.add_series(label="norm_TPOT", color=COLOR_ORANGE, points=tpot_pts)

    p2 = _SvgPanel(
        x=472, y=54, w=438, h=288,
        title="Cluster Decode Throughput (tok/s)",
        x_label="Total Concurrency (CC)", y_label="Total Decode (tok/s)",
        x_categories=cats, y_max=max_tps,
    )
    if norm_pts:
        p2.add_series(label="norm_tps (fixed len)", color=COLOR_BLUE, points=norm_pts)
    if real_pts:
        p2.add_series(label="real_tps (measured)", color=COLOR_GREEN, points=real_pts, dashed=True)

    isl = sla_dec.get("target_isl", "-")
    norm_r = sla_dec.get("norm_tokens_per_step")
    sub = f"ISL={isl} | fixed-K decode scaling" + (f" | norm_tokens_per_step={norm_r}" if norm_r else "")
    return _wrap_svg(928, 358, f"{title_prefix} — Cluster Decode SLA", sub, p1.render() + "\n" + p2.render())


def generate_charts(
    *,
    results: dict[str, Any],
    out_dir: Path,
    prefix: str = "bench",
    title_prefix: str = "NInfer",
) -> list[Path]:
    """Generates all applicable SVG charts for a results payload and returns written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    specs = (
        (f"{prefix}-context.svg", render_workstation_context_svg(results=results, title_prefix=title_prefix)),
        (f"{prefix}-decode.svg", render_workstation_decode_svg(results=results, title_prefix=title_prefix)),
        (f"{prefix}-sla.svg", render_sla_decode_svg(results=results, title_prefix=title_prefix)),
    )
    for fname, svg in specs:
        if svg is not None:
            path = out_dir / fname
            path.write_text(svg, encoding="utf-8")
            written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python3 -m tools.bench.serve.charts",
        description="Regenerate pure-stdlib SVG charts from a results.json benchmark file.",
    )
    p.add_argument("results_json", help="Path to results.json")
    p.add_argument("--out-dir", default="", help="Output directory (default: same folder as results.json)")
    p.add_argument("--prefix", default="bench", help="Filename prefix for generated SVGs")
    p.add_argument("--title", default="NInfer", help="Chart title prefix")
    args = p.parse_args(argv)

    src = Path(args.results_json)
    data = json.loads(src.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir) if args.out_dir else src.parent
    paths = generate_charts(results=data, out_dir=out_dir, prefix=args.prefix, title_prefix=args.title)
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
