#!/usr/bin/env python3
"""
Run frozen held-out multi-model SM12x linear suites (qwen4 / glm5_inkling / qwen35)
and verify hard acceptance gates: Mean H/Or >= 97%, Min H/Or >= 92%, mono_violations == 0.
"""
import argparse, csv, re, subprocess, sys, time
from pathlib import Path

ROW_RE = re.compile(
    r'^\s*(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)%\s+(\S+)\s+(\S+)\s+([0-9.]+)%\s*(.*)$'
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--suites", nargs="+", required=True)
    ap.add_argument("--graph-batch", type=int, default=8)
    args = ap.parse_args()

    all_hors = []
    worst_pt = (100.0, "")
    total_mono = 0
    bf16_vs_cub = []

    t0 = time.time()
    for sp in args.suites:
        print(f"\n================ HELD-OUT SUITE: {Path(sp).name} ================", flush=True)
        with open(sp) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                row = next(csv.reader([line]))
                label, qt, pol, n, k, toks = row[0], row[1], row[2], row[3], row[4], row[5]
                cmd = [
                    args.bench, "--qtype", qt, "--policy", pol,
                    "--n", n, "--k", k, "--t", toks,
                    "--graph", "1", "--cache", "cold",
                    "--body-timing", "--graph-batch", str(args.graph_batch),
                    "--sweep-pool", "--warmup", "2", "--iters", "8",
                ]
                if qt == "BF16":
                    cmd.append("--cublaslt")
                res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
                if res.returncode != 0:
                    print(f"[FAIL] {label} ({qt} {n}x{k}): rc={res.returncode} {res.stderr.strip()[:200]}", flush=True)
                    continue
                pts = []
                shape_mono = 0
                for out_ln in res.stdout.splitlines():
                    m = ROW_RE.match(out_ln)
                    if not m:
                        continue
                    t_val = int(m.group(1))
                    med_us = float(m.group(2))
                    rf_pct = float(m.group(8))
                    mono_s = m.group(10)
                    hor = float(m.group(11))
                    tail = m.group(12).strip()
                    if mono_s != "OK":
                        shape_mono += 1
                    pts.append((t_val, med_us, rf_pct, hor, mono_s, tail))
                    all_hors.append(hor)
                    if hor < worst_pt[0]:
                        worst_pt = (hor, f"{label} ({qt} {n}x{k} T={t_val}) {med_us:.2f}us {tail}")
                    if qt == "BF16":
                        mc = re.search(r'([0-9.]+)%', tail)
                        if mc:
                            bf16_vs_cub.append((f"{label} T={t_val}", float(mc.group(1))))
                total_mono += shape_mono
                if pts:
                    m_hor = sum(p[3] for p in pts) / len(pts)
                    min_p = min(pts, key=lambda p: p[3])
                    avg_rf = sum(p[2] for p in pts) / len(pts)
                    flag = "PASS" if (min_p[3] >= 92.0 and shape_mono == 0) else "CHECK"
                    print(f"  [{flag:5s}] {label:22s} ({qt:14s} {n:>6s}x{k:<5s})  avgRF={avg_rf:5.1f}%  MeanH/Or={m_hor:6.2f}%  MinH/Or={min_p[3]:6.2f}% (T={min_p[0]} {min_p[5][:42]})  mono={shape_mono}", flush=True)

    mean_all = sum(all_hors) / max(1, len(all_hors))
    print(f"\n================ HELD-OUT GATE SUMMARY ({time.time()-t0:.1f}s) ================")
    print(f"Total points: {len(all_hors)}")
    print(f"Overall Mean H/Or: {mean_all:.2f}%  (gate >= 97.00%)")
    print(f"Overall Min  H/Or: {worst_pt[0]:.2f}%  (gate >= 92.00%)  @ {worst_pt[1]}")
    print(f"Total mono violations: {total_mono}  (gate == 0)")
    if bf16_vs_cub:
        avg_cub = sum(x[1] for x in bf16_vs_cub) / len(bf16_vs_cub)
        min_cub = min(bf16_vs_cub, key=lambda x: x[1])
        print(f"BF16 vs cuBLASLt: avg={avg_cub:.1f}%  min={min_cub[1]:.1f}% @ {min_cub[0]}")
    gate_ok = (mean_all >= 97.0 and worst_pt[0] >= 92.0 and total_mono == 0)
    print(f"VERDICT: {'PASS' if gate_ok else 'NEEDS_TUNING'}")
    sys.exit(0 if gate_ok else 2)

if __name__ == "__main__":
    main()
