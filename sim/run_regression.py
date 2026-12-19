#!/usr/bin/env python3
"""
run_regression.py -- full ATTN-X regression.

For every hardware configuration (D, NMAX):
  1. Verilator -Wall lint of the whole RTL,
  2. generate directed + constrained-random vectors with the golden model,
  3. compile the system testbench with Icarus Verilog and run it,
  4. parse the per-test results, and
  5. compute accuracy vs. an IEEE double-precision reference.
Unit testbenches (exp unit exhaustive, divider random) run once.

Results land in sim/out/: logs, per-config CSVs and summary.json / summary.md.
Usage:  python3 sim/run_regression.py [--quick] [--vcd]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = sorted(glob.glob(os.path.join(ROOT, "rtl", "*.sv")))
OUT = os.path.join(ROOT, "sim", "out")
sys.path.insert(0, os.path.join(ROOT, "model"))
from attn_golden import cycle_model  # noqa: E402

CONFIGS = [  # (D, NMAX, n_random)
    (8, 16, 30),
    (16, 32, 40),
    (32, 64, 60),
    (64, 128, 30),
]


def sh(cmd: list[str], log: str, timeout: int = 3600) -> str:
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       timeout=timeout)
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n" + p.stdout)
        f.write(f"\n[exit {p.returncode}, {time.time() - t0:.1f}s]\n")
    if p.returncode != 0:
        print(p.stdout[-3000:])
        raise SystemExit(f"command failed: {' '.join(cmd)} (see {log})")
    return p.stdout


def accuracy(tests_json: str) -> dict:
    meta = json.load(open(tests_json))
    errs, cos = [], []
    for t in meta["tests"]:
        hw = np.array(t["o_hw"], dtype=float)
        ref = np.array(t["o_ref"], dtype=float)
        errs.append(np.abs(hw - ref).ravel())
        a, b = hw.ravel(), ref.ravel()
        if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
            cos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    e = np.concatenate(errs)
    return dict(max_abs_err_lsb=float(e.max()), mean_abs_err_lsb=float(e.mean()),
                rms_err_lsb=float(np.sqrt((e ** 2).mean())),
                frac_within_1lsb=float((e <= 1.0).mean()),
                min_cosine=float(min(cos)), n_outputs=int(e.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="only D=32/NMAX=64, fewer tests")
    ap.add_argument("--vcd", action="store_true", help="dump a VCD for the D=32 config")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    configs = [(32, 64, 10)] if a.quick else CONFIGS
    summary = dict(configs=[], unit=[])

    # ------------------------------------------------------------ unit tests
    for tb, top in [("tb_exp_unit.sv", "tb_exp_unit"), ("tb_recip_div.sv", "tb_recip_div")]:
        exe = os.path.join(OUT, top)
        sh(["iverilog", "-g2012", "-Wall", "-o", exe, "-s", top,
            os.path.join(ROOT, "tb", tb)] + RTL, os.path.join(OUT, f"{top}_build.log"))
        out = sh(["vvp", "-n", exe], os.path.join(OUT, f"{top}.log"))
        ok = "PASS" in out and "FAIL" not in out
        line = [l for l in out.splitlines() if "PASS" in l or "FAIL" in l]
        summary["unit"].append(dict(tb=top, passed=ok, detail=line[-1] if line else ""))
        print(f"[unit] {top:16s} {'PASS' if ok else 'FAIL'}  {line[-1] if line else ''}")

    # ------------------------------------------------------------ system tests
    for d, nmax, nrand in configs:
        tag = f"D{d}_N{nmax}"
        vec = os.path.join(OUT, f"vectors_{tag}")
        sh(["verilator", "--lint-only", "-Wall", "-Wno-DECLFILENAME", f"-GD={d}",
            f"-GNMAX={nmax}", "--top-module", "attn_axil_top"] + RTL,
           os.path.join(OUT, f"lint_{tag}.log"))
        sh([sys.executable, os.path.join(ROOT, "model", "gen_vectors.py"), "--d", str(d),
            "--nmax", str(nmax), "--random", str(nrand), "--seed", str(d * 1000 + nmax),
            "--out", vec], os.path.join(OUT, f"gen_{tag}.log"))
        exe = os.path.join(OUT, f"tb_{tag}")
        sh(["iverilog", "-g2012", "-o", exe, "-s", "tb_attn_top",
            "-P", f"tb_attn_top.D={d}", "-P", f"tb_attn_top.NMAX={nmax}",
            os.path.join(ROOT, "tb", "tb_attn_top.sv")] + RTL,
           os.path.join(OUT, f"build_{tag}.log"))
        res = os.path.join(OUT, f"results_{tag}.csv")
        args = ["vvp", "-n", exe, f"+VEC={vec}", f"+RESULTS={res}", f"+SEED={d}"]
        if a.vcd and d == 32:
            args.append(f"+VCD={os.path.join(OUT, 'tb_attn_top_D32.vcd')}")
        t0 = time.time()
        out = sh(args, os.path.join(OUT, f"sim_{tag}.log"))
        wall = time.time() - t0
        rows = list(csv.DictReader(open(res)))
        npass = sum(r["status"] == "PASS" for r in rows)
        acc = accuracy(os.path.join(vec, "tests.json"))
        all_ok = npass == len(rows) and "ALL" in out and "PASSED" in out
        perf = []
        for r in rows:
            n, c = int(r["seq_len"]), bool(int(r["causal"]))
            perf.append(dict(n=n, causal=c, cycles=int(r["cycles"]),
                             model=cycle_model(n, d, c)))
        summary["configs"].append(dict(D=d, NMAX=nmax, tests=len(rows), passed=npass,
                                       all_ok=all_ok, accuracy=acc, sim_wall_s=wall,
                                       perf=perf))
        print(f"[sys ] D={d:3d} NMAX={nmax:3d}  {npass}/{len(rows)} PASS   "
              f"max|err| vs fp64 = {acc['max_abs_err_lsb']:.3f} LSB, "
              f"mean = {acc['mean_abs_err_lsb']:.3f} LSB, min cos = {acc['min_cosine']:.5f}")

    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("| D | NMAX | tests | pass | max abs err (LSB) | mean abs err (LSB) | "
                "within 1 LSB | min cosine |\n|---|---|---|---|---|---|---|---|\n")
        for c in summary["configs"]:
            acc = c["accuracy"]
            f.write(f"| {c['D']} | {c['NMAX']} | {c['tests']} | {c['passed']} | "
                    f"{acc['max_abs_err_lsb']:.3f} | {acc['mean_abs_err_lsb']:.3f} | "
                    f"{100 * acc['frac_within_1lsb']:.2f}% | {acc['min_cosine']:.5f} |\n")
    ok = all(c["all_ok"] for c in summary["configs"]) and all(u["passed"] for u in summary["unit"])
    print("REGRESSION", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
