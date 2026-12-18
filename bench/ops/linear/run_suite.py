#!/usr/bin/env python3
"""Run a linear suite, preserving per-case timings, unsupported cases, and pool traces."""

import argparse
import csv
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def cases(path):
    with path.open(newline="") as source:
        for row in csv.reader(source):
            if not row or row[0].startswith("#"):
                continue
            label, qtype, policy, n, k, tokens, *options = row
            op, bias, clamp, topk = options or ["linear", "0", "0", "0"]
            args = ["--qtype", qtype, "--policy", policy, "--n", n, "--k", k,
                    "--tokens", tokens, "--op", op]
            if int(bias):
                args.append("--bias")
            if float(clamp):
                args.extend(["--clamp", clamp])
            if op == "candidates":
                args.extend(["--cand-kind", "top1" if topk == "1" else "topk", "--topk", topk])
            name = f"{label}_{qtype}_{policy}_{n}x{k}_{op}_b{bias}_c{clamp}_k{topk}"
            yield name, op, args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", type=Path,
                        default=Path(__file__).parent / "suites/sm12x_glm5next_spark.csv")
    parser.add_argument("--graph-batch", type=int, default=1)
    parser.add_argument("--flush-mib", type=int, default=0,
                        help="0 = auto max(3*L2, 256 MiB)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--sweep-pool", action="store_true", help="Sweep linear, split and SwiGLU projection pools")
    parser.add_argument("--bare", action="store_true", help="Time eager launches")
    parser.add_argument("--filter", default="", help="Only run case names containing this string")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, op, flags in cases(args.suite):
        if args.filter not in name:
            continue
        cmd = [args.bench, *flags, "--cache", "cold", "--flush-mib", str(args.flush_mib),
               "--warmup", str(args.warmup), "--repeat", str(args.repeat),
               "--csv-out", str(args.out / f"{name}.csv")]
        cmd.extend(["--graph", "0"] if args.bare else ["--body-timing", "--graph-batch",
                                                        str(args.graph_batch)])
        if args.sweep_pool and op in ("linear", "split", "swiglu"):
            cmd.extend(["--sweep-pool", "--dump-candidates", str(args.out / f"{name}.pool.csv")])
        jobs.append((name, cmd))
    if not jobs:
        parser.error("No matching cases")

    # Each shape gets its own trace, while the context, clock calibration
    # and L2 eviction buffer live for the whole process.
    with tempfile.NamedTemporaryFile(mode="w") as batch:
        for _, cmd in jobs:
            print(" ".join(json.dumps(x, ensure_ascii=False) for x in cmd[1:]), file=batch)
        batch.flush()
        result = subprocess.run([args.bench, "--batch-file", batch.name],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    case, finished = -1, 0
    lines = []
    for line in result.stdout.splitlines(keepends=True):
        if line.startswith("# case "):
            case = int(line.split()[2]) - 1
        lines.append(line)
        if line.startswith("# end case "):
            name, cmd = jobs[case]
            (args.out / f"{name}.log").write_text(shlex.join(cmd) + "\n" + "".join(lines))
            print(f"{name} {line.split()[-1]}", flush=True)
            lines.clear()
            finished += 1
    if finished != len(jobs):
        sys.stderr.write("".join(lines))
        print(f"Batch stopped after {finished} of {len(jobs)} cases", file=sys.stderr)
        return 1
    return int(result.returncode != 0)


if __name__ == "__main__":
    sys.exit(main())
