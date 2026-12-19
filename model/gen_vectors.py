#!/usr/bin/env python3
"""
gen_vectors.py -- build the directed + random regression suite for ATTN-X.

For every test this writes, into <outdir>:
    tNNN_cfg.hex   4 words: seq_len, causal, scale_mul, scale_shift
    tNNN_q.hex     Q packed 4 x int8 per 32-bit word (row-major, little-endian)
    tNNN_k.hex     K
    tNNN_v.hex     V
    tNNN_o.hex     expected O from the bit-exact golden model
and a manifest.hex (number of tests) + tests.json (metadata incl. the
floating-point reference, used later for accuracy statistics).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from attn_golden import attention_fixed, attention_float, scale_from_float  # noqa: E402


def pack_words(mat: np.ndarray) -> list[int]:
    """[N, D] int8 -> list of 32-bit words, 4 elements per word, element 0 in LSBs."""
    flat = (np.asarray(mat, dtype=np.int64).reshape(-1) & 0xFF).tolist()
    return [flat[i] | flat[i + 1] << 8 | flat[i + 2] << 16 | flat[i + 3] << 24
            for i in range(0, len(flat), 4)]


def write_hex(path: str, words: list[int]) -> None:
    with open(path, "w") as f:
        for w in words:
            f.write(f"{w & 0xFFFFFFFF:08x}\n")


def quantise(x: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.round(x / scale), -128, 127).astype(np.int64)


def make_tests(d: int, nmax: int, n_random: int, seed: int):
    rng = np.random.default_rng(seed)
    tests = []

    def add(name, q, k, v, causal, c=None, mul_shift=None):
        if mul_shift is None:
            mul_shift = scale_from_float(c)
        mul, sh = mul_shift
        tests.append(dict(name=name, q=q, k=k, v=v, causal=causal, mul=mul, shift=sh))

    def rnd(n, lo=-128, hi=128):
        return rng.integers(lo, hi, (n, d))

    std_c = (1 / 32) * (1 / 32) / math.sqrt(d)  # sq = sk = 1/32 quantisation scales

    # --- directed tests -------------------------------------------------
    n = min(16, nmax)
    add("basic_random", rnd(n), rnd(n), rnd(n), False, std_c)
    add("full_length", rnd(nmax), rnd(nmax), rnd(nmax), False, std_c)
    add("full_length_causal", rnd(nmax), rnd(nmax), rnd(nmax), True, std_c)
    add("single_key", rnd(1), rnd(1), rnd(1), False, std_c)
    n = min(7, nmax)
    add("odd_len_causal", rnd(n), rnd(n), rnd(n), True, std_c)
    n = min(12, nmax)
    add("max_magnitude", np.full((n, d), -128), np.full((n, d), -128),
        rnd(n), False, std_c)
    add("alternating_extremes",
        np.where(rng.random((n, d)) < 0.5, -128, 127),
        np.where(rng.random((n, d)) < 0.5, -128, 127),
        np.where(rng.random((n, d)) < 0.5, -128, 127), False, std_c)
    n = min(32, nmax)
    add("sharp_softmax", rnd(n), rnd(n), rnd(n), False, std_c * 64)
    add("flat_softmax", rnd(n), rnd(n), rnd(n), False, std_c / 256)
    add("zero_scale", rnd(n), rnd(n), rnd(n), False, mul_shift=(0, 0))
    add("max_shift_uniform", rnd(n), rnd(n), rnd(n), False, mul_shift=(0xFFFF, 63))
    add("max_mul_no_shift", rnd(n), rnd(n), rnd(n), False, mul_shift=(0xFFFF, 0))
    # realistic: Q, K from correlated Gaussian embeddings, quantised
    x = rng.standard_normal((nmax, d))
    wq = rng.standard_normal((d, d)) / math.sqrt(d)
    wk = wq + 0.3 * rng.standard_normal((d, d)) / math.sqrt(d)
    wv = rng.standard_normal((d, d)) / math.sqrt(d)
    sx = 4.0 / 127
    q = quantise(x @ wq, sx)
    k = quantise(x @ wk, sx)
    v = quantise(x @ wv, sx)
    add("gaussian_embeddings", q, k, v, False, sx * sx / math.sqrt(d))
    add("gaussian_embeddings_causal", q, k, v, True, sx * sx / math.sqrt(d))
    add("all_zero", np.zeros((8, d), int), np.zeros((8, d), int),
        np.zeros((8, d), int), False, std_c)
    add("identical_keys_mean", rnd(10), np.tile(rnd(1), (10, 1)), rnd(10), False, std_c)

    # --- constrained-random --------------------------------------------
    for t in range(n_random):
        n = int(rng.integers(1, nmax + 1))
        causal = bool(rng.integers(0, 2))
        c = std_c * float(2.0 ** rng.uniform(-6, 6))
        lo, hi = [(-128, 128), (-16, 16), (0, 128), (-128, 1)][int(rng.integers(0, 4))]
        add(f"random_{t:03d}", rnd(n, lo, hi), rnd(n, lo, hi), rnd(n), causal, c)
    return tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--nmax", type=int, default=64)
    ap.add_argument("--random", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    tests = make_tests(a.d, a.nmax, a.random, a.seed)
    meta = []
    for i, t in enumerate(tests):
        q, k, v = (np.asarray(t[x], dtype=np.int64) for x in "qkv")
        n = q.shape[0]
        o = attention_fixed(q, k, v, t["mul"], t["shift"], t["causal"])
        c_eff = t["mul"] / 2 ** t["shift"] / 256 / math.log2(math.e)
        ref = attention_float(q, k, v, c_eff, t["causal"])
        pre = os.path.join(a.out, f"t{i:03d}")
        write_hex(pre + "_cfg.hex", [n, int(t["causal"]), t["mul"], t["shift"]])
        write_hex(pre + "_q.hex", pack_words(q))
        write_hex(pre + "_k.hex", pack_words(k))
        write_hex(pre + "_v.hex", pack_words(v))
        write_hex(pre + "_o.hex", pack_words(o))
        meta.append(dict(id=i, name=t["name"], n=n, causal=t["causal"], mul=t["mul"],
                         shift=t["shift"], o_hw=o.tolist(), o_ref=ref.tolist()))
    write_hex(os.path.join(a.out, "manifest.hex"), [len(tests)])
    with open(os.path.join(a.out, "tests.json"), "w") as f:
        json.dump(dict(d=a.d, nmax=a.nmax, tests=meta), f)
    print(f"generated {len(tests)} tests (D={a.d}, NMAX={a.nmax}) in {a.out}")


if __name__ == "__main__":
    main()
