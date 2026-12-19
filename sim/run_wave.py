#!/usr/bin/env python3
"""
run_wave.py -- short waveform run + waveform figures for the documentation.

Runs the system testbench (D=32, NMAX=64) on two small heads (N=16 full and
N=16 causal), dumps a VCD (sim/out/wave.vcd, open with GTKWave together with
sim/wave.gtkw) and renders the stage activity of the three-stage row pipeline
into docs/figures/waveform_*.png.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "sim", "out")
FIG = os.path.join(ROOT, "docs", "figures")
sys.path.insert(0, os.path.join(ROOT, "model"))
from attn_golden import attention_fixed, scale_from_float  # noqa: E402
from gen_vectors import pack_words, write_hex  # noqa: E402

D, NMAX = 32, 64
P = "tb_attn_top.dut.u_core."
SIGS = {
    "start": P + "start",
    "A: Q fetch": P + "u_stage_a.q_re",
    "A: K stream / QK MAC": P + "u_stage_a.k_re",
    "A: score write": P + "u_stage_a.sb_we",
    "A: row done": P + "u_stage_a.row_done",
    "bank_full[0]": (P + "bank_full", 0),
    "bank_full[1]": (P + "bank_full", 1),
    "B: score/V read": P + "u_stage_b.sb_re",
    "B: exp + PV MAC": (P + "u_stage_b.vld", 5),
    "B->C hand-off": P + "u_stage_b.hand_valid",
    "C: busy (1/l, norm)": P + "u_stage_c.busy",
    "C: O write": P + "u_stage_c.o_we",
    "done": P + "done",
}


def make_vectors(vdir: str) -> None:
    os.makedirs(vdir, exist_ok=True)
    rng = np.random.default_rng(7)
    c = (1 / 32) ** 2 / math.sqrt(D)
    mul, sh = scale_from_float(c)
    tests = [(16, False), (16, True)]
    for i, (n, causal) in enumerate(tests):
        q, k, v = (rng.integers(-128, 128, (n, D)) for _ in range(3))
        o = attention_fixed(q, k, v, mul, sh, causal)
        pre = os.path.join(vdir, f"t{i:03d}")
        write_hex(pre + "_cfg.hex", [n, int(causal), mul, sh])
        for name, m in (("q", q), ("k", k), ("v", v), ("o", o)):
            write_hex(pre + f"_{name}.hex", pack_words(m))
    write_hex(os.path.join(vdir, "manifest.hex"), [len(tests)])


def parse_vcd(path: str, wanted: set[str]):
    """Minimal VCD reader: returns {hier_name: [(time, int_value), ...]}."""
    ids, scope, data = {}, [], defaultdict(list)
    t = 0
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("$scope"):
                scope.append(line.split()[2])
            elif line.startswith("$upscope"):
                scope.pop()
            elif line.startswith("$var"):
                parts = line.split()
                name = ".".join(scope + [parts[4]])
                if name in wanted:
                    ids.setdefault(parts[3], []).append(name)
            elif line[0] == "#":
                t = int(line[1:])
            elif line[0] in "01xz" and line[1:] in ids:
                for n in ids[line[1:]]:
                    data[n].append((t, 1 if line[0] == "1" else 0))
            elif line[0] == "b":
                val, code = line[1:].split()
                if code in ids:
                    v = int(val.replace("x", "0").replace("z", "0"), 2)
                    for n in ids[code]:
                        data[n].append((t, v))
    return data


def sample(changes, times):
    out, k, cur = [], 0, 0
    for t in times:
        while k < len(changes) and changes[k][0] <= t:
            cur = changes[k][1]
            k += 1
        out.append(cur)
    return np.array(out)


def plot(data, t0, t1, period, fname, title, ref=None):
    ref = t0 + period if ref is None else ref
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    times = np.arange(t0, t1, period) + period * 0.75   # sample after the edge
    labels = list(SIGS.keys())
    fig, ax = plt.subplots(figsize=(13, 0.42 * len(labels) + 1.2))
    colors = {"A": "#2563eb", "B": "#059669", "C": "#d97706", "b": "#7c3aed"}
    for row, lab in enumerate(labels):
        sig = SIGS[lab]
        if isinstance(sig, tuple):
            vals = (sample(data[sig[0]], times) >> sig[1]) & 1
        else:
            vals = sample(data[sig], times) & 1
        y = len(labels) - 1 - row
        cyc = (times - period * 0.75 - ref) / period
        col = colors.get(lab[0], "#374151")
        ax.fill_between(cyc, y, y + 0.7 * vals, step="post", color=col, alpha=0.55, lw=0)
        ax.step(cyc, y + 0.7 * vals, where="post", color=col, lw=0.9)
    ax.set_yticks([len(labels) - 1 - i + 0.35 for i in range(len(labels))])
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("clock cycles after START")
    ax.set_xlim((t0 - ref) / period, (t1 - ref) / period)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", ls=":", alpha=0.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)
    print("wrote", fname)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    vdir = os.path.join(OUT, "vectors_wave")
    make_vectors(vdir)
    rtl = sorted(os.path.join(ROOT, "rtl", f) for f in os.listdir(os.path.join(ROOT, "rtl")))
    exe = os.path.join(OUT, "tb_wave")
    vcd = os.path.join(OUT, "wave.vcd")
    subprocess.run(["iverilog", "-g2012", "-o", exe, "-s", "tb_attn_top",
                    os.path.join(ROOT, "tb", "tb_attn_top.sv")] + rtl, check=True)
    r = subprocess.run(["vvp", "-n", exe, f"+VEC={vdir}", f"+VCD={vcd}",
                        f"+RESULTS={os.path.join(OUT, 'results_wave.csv')}"],
                       check=True, stdout=subprocess.PIPE, text=True)
    print(r.stdout)
    with open(os.path.join(OUT, "sim_wave.log"), "w") as f:
        f.write(r.stdout)

    wanted = {s if isinstance(s, str) else s[0] for s in SIGS.values()}
    data = parse_vcd(vcd, wanted)
    period = 5000                                     # 5 ns in ps (timescale 1ps)
    starts = [t for t, v in data[P + "start"] if v == 1]
    dones = [t for t, v in data[P + "done"] if v == 1]
    names = ["Full attention, N=16, D=32", "Causal attention, N=16, D=32"]
    for i, (s, d) in enumerate(list(zip(starts, dones))[:len(names)]):
        plot(data, s - period, d + 4 * period, period,
             os.path.join(FIG, f"waveform_run{i}.png"),
             f"RTL simulation waveform (Icarus Verilog): {names[i]} - {(d - s) // period + 1} cycles")
    # zoom on steady state of the first run
    s = starts[0]
    plot(data, s + 60 * period, s + 200 * period, period,
         os.path.join(FIG, "waveform_zoom.png"),
         "Zoom: rows overlap across stages A (QK), B (softmax + PV) and C (normalise)", ref=s)


if __name__ == "__main__":
    main()
