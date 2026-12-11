#!/usr/bin/env python3
import argparse, subprocess, sys, time
from pathlib import Path

ALL_14_SHAPES = [
    ("sq_4k",       4096,  4096,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("sq_5k",       5120,  5120,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("sm170",      10880,  4096,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("wide_16k",   16384,  4096,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("wide_32k",   32768,  4096,  "1,4,8,16,32,64,128,512,2048"),
    ("vocab_64k",  65536,  2048,  "1,2,4,8,16,32,64,128"),
    ("deep_16k",    4096, 16384,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("deep_14k",    5120, 14336,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("skinny_256",   256,  5120,  "1,2,4,8,16,32,64,128,256,512,1024,2048,4096"),
    ("skinny_384",   384, 10240,  "1,2,4,8,16,32,64,128,256,512,1024,2048,4096"),
    ("shortk_256",  8192,   256,  "1,2,4,8,16,32,64,128,256,512,1024,2048,4096"),
    ("shortk_1536",16384,  1536,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("nonpow2",     9856,  2048,  "1,2,4,8,16,32,64,128,256,512,1024,2048"),
    ("l2small",     1024,  1024,  "1,2,4,8,16,32,64,128,256,512,1024,2048,4096"),
]

LEGACY_7_NAMES = {"sq_4k", "wide_16k", "deep_16k", "skinny_256", "shortk_256", "nonpow2", "l2small"}
VOCAB_QTYPES   = {"BF16", "FP8", "NVFP4", "Q8", "Q4"}

QTYPES = [
    ("BF16",           "a16"),
    ("FP8",            "a8"),
    ("NVFP4",          "a4"),
    ("MXFP8",          "a8"),
    ("FP8_BLOCK_FP32", "a8"),
    ("Q8",             "a16"),
    ("Q4",             "a16"),
    ("Q5",             "a16"),
    ("Q6",             "a16"),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graph-batch", type=int, default=8)
    args = ap.parse_args()

    out_path = Path(args.out)
    tmp_csv  = Path(str(args.out) + ".part.csv")
    header_written = False
    t0 = time.time()

    jobs = []
    for qt, pol in QTYPES:
        for name, n, k, toks in ALL_14_SHAPES:
            if qt in ("Q5", "Q6") and name not in LEGACY_7_NAMES:
                continue
            if name == "vocab_64k" and qt not in VOCAB_QTYPES:
                continue
            jobs.append((qt, pol, name, n, k, toks))

    print(f"Starting fast SM12x calibration sweep: {len(jobs)} jobs -> {out_path}", flush=True)
    with out_path.open("w") as fout:
        for idx, (qt, pol, name, n, k, toks) in enumerate(jobs, 1):
            if tmp_csv.exists():
                tmp_csv.unlink()
            cmd = [
                args.bench,
                "--qtype", qt, "--policy", pol,
                "--n", str(n), "--k", str(k), "--t", toks,
                "--graph", "1", "--cache", "cold",
                "--body-timing", "--graph-batch", str(args.graph_batch),
                "--sweep-pool", "--dump-candidates", str(tmp_csv),
                "--warmup", "1", "--iters", "4",
            ]
            j0 = time.time()
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=240)
            dt = time.time() - j0
            if res.returncode != 0 or not tmp_csv.exists():
                print(f"[WARN {idx}/{len(jobs)}] {qt} {name} ({n}x{k}) rc={res.returncode} dt={dt:.1f}s err={res.stderr.strip()[:160]}", flush=True)
                continue
            lines = tmp_csv.read_text().splitlines()
            if not lines:
                continue
            if not header_written:
                fout.write(lines[0] + "\n")
                header_written = True
            for ln in lines[1:]:
                fout.write(ln + "\n")
            fout.flush()
            print(f"[{idx:3d}/{len(jobs)}] {qt:14s} {name:12s} ({n:5d}x{k:<5d}) rows={len(lines)-1:4d} dt={dt:5.1f}s tot={time.time()-t0:5.0f}s", flush=True)
    if tmp_csv.exists():
        tmp_csv.unlink()
    print(f"DONE calibration sweep -> {out_path} in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
