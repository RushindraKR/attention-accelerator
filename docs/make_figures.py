#!/usr/bin/env python3
"""
make_figures.py -- generate every documentation figure from real data:
  * architecture block diagram + stage-B datapath diagram
  * performance (measured RTL cycles vs. model vs. ideal), baseline vs optimised
  * accuracy histogram (RTL/golden vs. IEEE fp64)
  * exp2 approximation error, area breakdown (Yosys)
Run after sim/run_regression.py and syn/run_synth.sh.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "sim", "out")
sys.path.insert(0, os.path.join(ROOT, "model"))
from attn_golden import EXP2_LUT, cycle_model, exp_unit  # noqa: E402

BLUE, GREEN, ORANGE, PURPLE, GREY = "#2563eb", "#059669", "#d97706", "#7c3aed", "#4b5563"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, text, color, fs=9, alpha=0.13, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec=color, alpha=alpha, lw=0))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="none", ec=color, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#111827")


def arrow(ax, x0, y0, x1, y1, text=None, color=GREY, fs=8, off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                 color=color, lw=1.3))
    if text:
        ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], text, ha="center",
                va="bottom", fontsize=fs, color=color)


def block_diagram():
    fig, ax = plt.subplots(figsize=(14, 6.6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.8)
    ax.axis("off")
    # host side
    box(ax, 0.2, 2.2, 1.6, 2.2, "AXI4-Lite\nslave\n\nCSRs\nIRQ", GREY, fs=9, bold=True)
    ax.text(1.0, 4.75, "host / CPU", ha="center", fontsize=9, color=GREY)
    arrow(ax, -0.1, 3.3, 0.2, 3.3)
    # operand SRAMs
    box(ax, 2.4, 4.9, 1.5, 0.8, "Q SRAM\nN x D int8", PURPLE)
    box(ax, 2.4, 3.7, 1.5, 0.8, "K SRAM\nN x D int8", PURPLE)
    box(ax, 2.4, 1.0, 1.5, 0.8, "V SRAM\nN x D int8", PURPLE)
    for y in (5.3, 4.1, 1.4):
        arrow(ax, 1.8, 3.3 if y != 1.4 else 2.6, 2.4, y)
    # stage A
    box(ax, 4.5, 3.4, 2.7, 2.6,
        "STAGE A  -  QK$^T$\n\nQ row register\n(query-stationary)\nD x int8 MUL\nadder tree\nrunning row max",
        BLUE, fs=9)
    arrow(ax, 3.9, 5.3, 4.5, 5.3, "Q[i]", off=(0, 0.05))
    arrow(ax, 3.9, 4.1, 4.5, 4.1, "K[j]", off=(0, 0.05))
    # score buffer
    box(ax, 7.7, 3.9, 1.7, 1.6, "Score buffer\nping-pong\nbank 0 | bank 1\n(+ max, L, row)", PURPLE)
    arrow(ax, 7.2, 4.7, 7.7, 4.7, "s$_{ij}$", off=(0, 0.05))
    # stage B
    box(ax, 6.6, 0.55, 3.6, 2.65,
        "STAGE B  -  softmax numerator + PV\n\nt = (m - s) x SCALE >> SH\n"
        "e = ROM[t.frac] >> t.int   (2$^{-t}$)\nl += e      a$_k$ += e x V[j,k]  (D MACs)",
        GREEN, fs=9)
    arrow(ax, 8.55, 3.9, 8.55, 3.2, "s, m", off=(0.35, -0.05))
    arrow(ax, 3.9, 1.4, 6.6, 1.4, "V[j] / cyc", off=(0, 0.05))
    # stage C
    box(ax, 10.8, 0.55, 2.6, 2.65,
        "STAGE C  -  normalise\n\nr = 2$^{40}$ / l\n(26-cycle divider)\nO = sat8(a x r >> 40)\n4 lanes / cycle",
        ORANGE, fs=9)
    arrow(ax, 10.2, 1.85, 10.8, 1.85, "a, l", off=(0, 0.05))
    # output
    box(ax, 11.3, 4.1, 1.6, 0.9, "O SRAM\nN x D int8", PURPLE)
    arrow(ax, 12.1, 3.2, 12.1, 4.1, "O[i]", off=(0.35, -0.1))
    ax.plot([12.9, 13.75, 13.75, 1.0], [4.55, 4.55, 0.15, 0.15], color=GREY, lw=1.1, ls="--")
    arrow(ax, 1.0, 0.15, 1.0, 2.2)
    ax.text(7.0, 0.2, "O read-back to host", fontsize=8, color=GREY, ha="center", va="bottom")
    # control
    box(ax, 9.9, 5.55, 3.5, 0.7, "Control: row sequencer, bank status,\ncausal mask (L = i+1), perf counter",
        GREY, fs=8.5)
    ax.text(5.0, 6.45, "ATTN-X:  O = softmax(c . Q K$^T$ [+ causal mask]) V   -   three-stage row pipeline",
            ha="center", fontsize=12, fontweight="bold")
    fig.savefig(os.path.join(FIG, "architecture.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def pipeline_timeline():
    """Conceptual row pipeline (Gantt)."""
    fig, ax = plt.subplots(figsize=(11, 2.6))
    L = 10
    for i in range(5):
        a0 = i * (L + 2)
        ax.barh(2, L + 2, left=a0, color=BLUE, alpha=0.75, edgecolor="white")
        ax.text(a0 + (L + 2) / 2, 2, f"row {i}", ha="center", va="center", color="white", fontsize=8)
        b0 = a0 + L + 2 + 4
        ax.barh(1, L + 6, left=b0, color=GREEN, alpha=0.75, edgecolor="white")
        ax.text(b0 + (L + 6) / 2, 1, f"row {i}", ha="center", va="center", color="white", fontsize=8)
        c0 = b0 + L + 6
        ax.barh(0, 10, left=c0, color=ORANGE, alpha=0.75, edgecolor="white")
        ax.text(c0 + 5, 0, f"row {i}", ha="center", va="center", color="white", fontsize=8)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["C: 1/l, normalise", "B: exp, e.V", "A: Q.K$^T$, max"])
    ax.set_xlabel("time (cycles, schematic)")
    ax.set_title("Row-level pipelining: three query rows in flight at once", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pipeline_concept.png"), dpi=170)
    plt.close(fig)


def perf_figures(summary):
    cfg = next(c for c in summary["configs"] if c["D"] == 32)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for causal, col, lab in ((False, BLUE, "full"), (True, GREEN, "causal")):
        pts = sorted((p["n"], p["cycles"]) for p in cfg["perf"] if p["causal"] == causal)
        ns = np.arange(1, 65)
        axs[0].plot(ns, [cycle_model(n, 32, causal) for n in ns], color=col, lw=1.2, alpha=0.6,
                    label=f"model ({lab})")
        axs[0].scatter([p[0] for p in pts], [p[1] for p in pts], color=col, s=18, zorder=3,
                       label=f"RTL measured ({lab})")
    ns = np.arange(1, 65)
    axs[0].plot(ns, ns ** 2, "k--", lw=1, label="ideal N$^2$ (1 key/cycle)")
    axs[0].set_xlabel("sequence length N")
    axs[0].set_ylabel("cycles per head")
    axs[0].set_title("Latency per head, D=32")
    axs[0].legend(fontsize=8)
    # efficiency & throughput
    f = 200e6
    eff, gops = [], []
    for n in ns:
        c = cycle_model(n, 32, False)
        eff.append(n * n / c)
        ops = 2 * (2 * n * n * 32)          # QK^T and PV MACs, 2 ops per MAC
        gops.append(ops / (c / f) / 1e9)
    axs[1].plot(ns, np.array(eff) * 100, color=BLUE, lw=3, alpha=0.5)
    axs[1].set_xlabel("sequence length N")
    axs[1].set_ylabel("utilisation of the 2xD MAC array (%)", color=BLUE)
    ax2 = axs[1].twinx()
    ax2.plot(ns, gops, color=ORANGE, label="GOPS @ 200 MHz")
    ax2.set_ylabel("effective GOPS @ 200 MHz", color=ORANGE)
    ax2.spines["right"].set_visible(True)
    axs[1].axvline(37, color=GREY, ls=":", lw=1)
    axs[1].text(36, 30, "stage C bound", fontsize=8, color=GREY, ha="right")
    axs[1].text(38, 30, "stage A/B bound", fontsize=8, color=GREY)
    axs[1].set_title("Utilisation (left axis) = throughput (right axis), full attention, D=32")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "performance.png"), dpi=170)
    plt.close(fig)


def baseline_vs_opt():
    base = list(csv.DictReader(open(os.path.join(ROOT, "baseline_v0", "results_v0.csv"))))
    opt = list(csv.DictReader(open(os.path.join(OUT, "results_D32_N64.csv"))))
    keyed = {}
    for r in base:
        keyed.setdefault((int(r["seq_len"]), int(r["causal"])), [None, None])[0] = int(r["cycles"])
    for r in opt:
        k = (int(r["seq_len"]), int(r["causal"]))
        if k in keyed:
            keyed[k][1] = int(r["cycles"])
    sel = [(16, 0), (32, 0), (64, 0), (64, 1)]
    labels, b_v, o_v = [], [], []
    for n, c in sel:
        b, o = keyed.get((n, c), [None, None])
        if b is None or o is None:
            continue
        labels.append(f"N={n}{' causal' if c else ''}")
        b_v.append(b)
        o_v.append(o)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(x - 0.2, b_v, 0.4, color=GREY, label="v0: stop-and-go rows")
    ax.bar(x + 0.2, o_v, 0.4, color=BLUE, label="v1: tagged pipelines + fast divider")
    for i in range(len(x)):
        ax.text(x[i] + 0.2, o_v[i], f"-{100 * (1 - o_v[i] / b_v[i]):.0f}%", ha="center",
                va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("cycles per head (D=32)")
    ax.set_title("Micro-architecture optimisation: measured RTL cycles")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "baseline_vs_optimised.png"), dpi=170)
    plt.close(fig)
    return list(zip(labels, b_v, o_v))


def accuracy_fig():
    errs = []
    for tag in ("D8_N16", "D16_N32", "D32_N64", "D64_N128"):
        meta = json.load(open(os.path.join(OUT, f"vectors_{tag}", "tests.json")))
        for t in meta["tests"]:
            errs.append((np.array(t["o_hw"], float) - np.array(t["o_ref"], float)).ravel())
    e = np.concatenate(errs)
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    axs[0].hist(e, bins=121, color=BLUE, alpha=0.8)
    axs[0].axvline(-0.5, color=GREY, ls=":")
    axs[0].axvline(0.5, color=GREY, ls=":")
    axs[0].set_xlabel("hardware output - fp64 reference  (int8 LSB)")
    axs[0].set_ylabel("count")
    axs[0].set_title(f"Output error over {e.size:,} outputs (all configs)")
    # exp2 unit error
    t = np.arange(0, 16 * 256)
    hw = np.array([exp_unit(int(x)) for x in t]) / 32768.0
    ex = 2.0 ** (-t / 256.0)
    axs[1].plot(t / 256, (hw - ex) * 32768, color=GREEN, lw=0.6)
    axs[1].set_xlabel("t = (m - s) . c . log$_2$e   (log$_2$ units)")
    axs[1].set_ylabel("error of e (Q1.15 LSB)")
    axs[1].set_title("exp unit: ROM + shifter vs exact 2$^{-t}$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "accuracy.png"), dpi=170)
    plt.close(fig)
    return float(np.abs(e).max()), float(np.abs(e).mean()), int(e.size)


def area_fig():
    path = os.path.join(ROOT, "syn", "out", "stat_generic.txt")
    if not os.path.exists(path):
        return None
    txt = open(path).read()
    res = {}
    for m in re.finditer(r"=== (\S+) ===(.*?)(?==== |\Z)", txt, re.S):
        name = m.group(1).split("\\")[-1]
        tr = re.search(r"Estimated number of transistors:\s+(\d+)", m.group(2))
        cells = re.search(r"Number of cells:\s+(\d+)", m.group(2))
        if tr and name not in ("design", "attn_sram_row", "attn_sram_1r1w"):
            res[name] = (int(cells.group(1)), int(tr.group(1)))
    nice = {"attn_score_engine": "Stage A (QK$^T$)", "attn_softmax_pv": "Stage B (exp+PV)",
            "attn_normalizer": "Stage C (normalise)", "attn_recip_div": "divider",
            "attn_exp2_rom": "exp2 ROM", "attn_core": "control"}
    items = [(nice.get(k, k), v[1]) for k, v in res.items() if k in nice]
    items.sort(key=lambda x: -x[1])
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.barh([i[0] for i in items][::-1], [i[1] / 1e3 for i in items][::-1],
            color=[BLUE, GREEN, ORANGE, PURPLE, GREY, GREY][:len(items)][::-1])
    ax.set_xlabel("estimated transistors (thousands, Yosys 'stat -tech cmos')")
    ax.set_title("Logic area breakdown, D=32 (SRAMs excluded)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "area.png"), dpi=170)
    plt.close(fig)
    return res


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    summary = json.load(open(os.path.join(OUT, "summary.json")))
    block_diagram()
    pipeline_timeline()
    perf_figures(summary)
    print("baseline vs optimised:", baseline_vs_opt())
    print("accuracy:", accuracy_fig())
    print("area:", area_fig())
