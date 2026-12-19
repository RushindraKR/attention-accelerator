#!/usr/bin/env python3
"""gen_tables.py -- turn regression / synthesis outputs into LaTeX tables for the report."""
from __future__ import annotations

import csv
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "tables")
sys.path.insert(0, os.path.join(ROOT, "model"))
from attn_golden import cycle_model  # noqa: E402

os.makedirs(OUT, exist_ok=True)
summary = json.load(open(os.path.join(ROOT, "sim", "out", "summary.json")))


def w(name, body):
    open(os.path.join(OUT, name), "w").write(body)


# ---------------------------------------------------------------- regression
rows = []
for c in summary["configs"]:
    a = c["accuracy"]
    rows.append(f"{c['D']} & {c['NMAX']} & {c['tests']} & {c['passed']} & 0 & "
                f"{a['max_abs_err_lsb']:.3f} & {a['mean_abs_err_lsb']:.3f} & "
                f"{100 * a['frac_within_1lsb']:.1f}\\% & {a['min_cosine']:.5f} \\\\")
w("tab_regress.tex", "\\begin{tabular}{rrrrrrrrr}\\toprule\n"
  "D & NMAX & tests & pass & bit err. & max $|e|$ & mean $|e|$ & $|e|\\le1$ & min cos \\\\\\midrule\n"
  + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")

# unit tests
u = "\n".join(f"\\texttt{{{x['tb'].replace('_', chr(92) + '_')}}} & {x['detail'].split(': ', 1)[-1]} \\\\"
              for x in summary["unit"])
w("tab_unit.tex", "\\begin{tabular}{ll}\\toprule Testbench & Result \\\\\\midrule\n" + u +
  "\n\\bottomrule\\end{tabular}\n")

# ---------------------------------------------------------------- performance
cfg = {c["D"]: c for c in summary["configs"]}
lines = []
f = 200e6
for d, nmax in ((8, 16), (16, 32), (32, 64), (64, 128)):
    perf = cfg[d]["perf"]
    for causal in (False, True):
        cand = [p for p in perf if p["n"] == nmax and p["causal"] == causal]
        if not cand:
            continue
        p = cand[0]
        n = p["n"]
        macs = 2 * d * (n * n if not causal else n * (n + 1) // 2)
        util = macs / (2 * d) / p["cycles"]
        gops = 2 * macs / (p["cycles"] / f) / 1e9
        lines.append(f"{d} & {n} & {'causal' if causal else 'full'} & {p['cycles']:,} & "
                     f"{cycle_model(n, d, causal):,} & {100 * util:.1f}\\% & {gops:.1f} & "
                     f"{p['cycles'] / f * 1e6:.2f} \\\\")
w("tab_perf.tex", "\\begin{tabular}{rrlrrrrr}\\toprule\n"
  "D & N & mode & cycles (RTL) & cycles (model) & MAC util. & GOPS & $\\mu$s/head \\\\\\midrule\n"
  + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")

# model fidelity
diffs = []
for c in summary["configs"]:
    for p in c["perf"]:
        p["model"] = cycle_model(p["n"], c["D"], p["causal"])
        diffs.append(abs(p["model"] - p["cycles"]) / p["cycles"])
exact = sum(1 for c in summary["configs"] for p in c["perf"] if abs(p["model"] - p["cycles"]) <= 1)
tot = sum(len(c["perf"]) for c in summary["configs"])
w("model_fidelity.tex", f"{exact} of {tot} runs to within one cycle, worst case {100 * max(diffs):.1f}\\%")

# ---------------------------------------------------------------- baseline vs v1
base = {(int(r["seq_len"]), int(r["causal"])): int(r["cycles"])
        for r in csv.DictReader(open(os.path.join(ROOT, "baseline_v0", "results_v0.csv")))}
opt = {(int(r["seq_len"]), int(r["causal"])): int(r["cycles"])
       for r in csv.DictReader(open(os.path.join(ROOT, "sim", "out", "results_D32_N64.csv")))}
bl = []
for k in [(1, 0), (16, 0), (32, 0), (64, 0), (64, 1)]:
    if k in base and k in opt:
        bl.append(f"{k[0]} & {'causal' if k[1] else 'full'} & {base[k]:,} & {opt[k]:,} & "
                  f"{100 * (1 - opt[k] / base[k]):.1f}\\% \\\\")
w("tab_baseline.tex", "\\begin{tabular}{rlrrr}\\toprule N & mode & v0 cycles & v1 cycles & saving \\\\\\midrule\n"
  + "\n".join(bl) + "\n\\bottomrule\\end{tabular}\n")

# ---------------------------------------------------------------- synthesis
xc7 = open(os.path.join(ROOT, "syn", "out", "stat_xc7.txt")).read()
cells = dict((m.group(1), int(m.group(2))) for m in re.finditer(r"^\s+(\w+)\s+(\d+)$", xc7, re.M))
lut = sum(v for k, v in cells.items() if re.fullmatch(r"LUT\d", k))
ff = sum(v for k, v in cells.items() if k.startswith("FD"))
xr = [("LUT (logic)", lut), ("LUTRAM (RAM64M)", cells.get("RAM64M", 0)),
      ("Flip-flops", ff), ("CARRY4", cells.get("CARRY4", 0)), ("MUXF7/F8", cells.get("MUXF7", 0) + cells.get("MUXF8", 0)),
      ("DSP48E1", cells.get("DSP48E1", 0)), ("RAMB18E1", cells.get("RAMB18E1", 0))]
w("tab_xc7.tex", "\\begin{tabular}{lr}\\toprule Resource & count \\\\\\midrule\n" +
  "\n".join(f"{a} & {b:,} \\\\" for a, b in xr) + "\n\\bottomrule\\end{tabular}\n")

gen = os.path.join(ROOT, "syn", "out", "stat_generic.txt")
if os.path.exists(gen):
    txt = open(gen).read()
    nice = {"attn_score_engine": "Stage A: QK$^\\top$ + max", "attn_softmax_pv": "Stage B: exp + PV",
            "attn_normalizer": "Stage C: normalise", "attn_recip_div": "reciprocal divider",
            "attn_exp2_rom": "exp2 ROM (256$\\times$16)", "attn_core": "core control / bank status"}
    rows, tot_c, tot_t = [], 0, 0
    for m in re.finditer(r"=== (\S+) ===(.*?)(?==== |\Z)", txt, re.S):
        name = m.group(1).split("\\")[-1]
        if name not in nice:
            continue
        c = int(re.search(r"Number of cells:\s+(\d+)", m.group(2)).group(1))
        t = int(re.search(r"Estimated number of transistors:\s+(\d+)", m.group(2)).group(1))
        ffs = sum(int(x) for x in re.findall(r"\$_DFF\w*\s+(\d+)", m.group(2)))
        rows.append((nice[name], c, ffs, t))
        tot_c += c
        tot_t += t
    rows.sort(key=lambda r: -r[3])
    body = "\n".join(f"{a} & {b:,} & {f_:,} & {t / 1e3:.0f}k & {100 * t / tot_t:.1f}\\% \\\\"
                     for a, b, f_, t in rows)
    w("tab_area.tex", "\\begin{tabular}{lrrrr}\\toprule Block & cells & flip-flops & transistors & share \\\\\\midrule\n"
      + body + f"\n\\midrule Total (logic only) & {tot_c:,} & & {tot_t / 1e3:.0f}k & \\\\\n\\bottomrule\\end{{tabular}}\n")
    ltp = open(os.path.join(ROOT, "syn", "out", "ltp.txt")).read()
    m = re.search(r"Longest topological path in \S+ \(length=(\d+)\)", ltp)
    w("ltp.tex", m.group(1) if m else "n/a")
print("tables written to", OUT)
