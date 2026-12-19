#!/usr/bin/env python3
"""
attn_golden.py -- Bit-exact golden model of the ATTN-X attention accelerator.

Every arithmetic step here mirrors the RTL one-to-one (same widths, same
rounding, same saturation), so the RTL output must match this model with
ZERO bit errors.  A floating-point reference is provided as well so the
quantisation error of the hardware number format can be measured.

Datapath for one query row i (L = i+1 keys if causal, else N keys):

  s_j   = sum_k Q[i,k] * K[j,k]                    (signed int,  SW bits)
  m     = max_j s_j
  t_j   = ((m - s_j) * SCALE_MUL) >> SCALE_SHIFT   (unsigned, Q.8 = log2 units)
  e_j   = EXP2_LUT[t_j & 0xFF] >> (t_j >> 8)       (Q1.15, 0 if t_j >= 16.0)
  l     = sum_j e_j                                 (unsigned)
  a_k   = sum_j e_j * V[j,k]                        (signed 32-bit)
  r     = floor(2^40 / l)                           (reciprocal, sequential divider)
  O[i,k]= sat_int8( (a_k * r + 2^39) >>> 40 )       (round half up)

The softmax "scale" folds the 1/sqrt(d) factor, the Q/K quantisation scales
and log2(e) into a single 16-bit multiplier + shift:

  SCALE_MUL / 2^SCALE_SHIFT  ~=  sq * sk * log2(e) / sqrt(d) * 256
"""
from __future__ import annotations

import math
import numpy as np

# ---------------------------------------------------------------- constants
EXP_FRAC_BITS = 8            # fractional bits of t (exponent in log2 units)
EXP_INT_LIMIT = 16           # t >= 16.0  ->  e = 0
E_ONE = 1 << 15              # 1.0 in Q1.15
RECIP_SHIFT = 40             # r = floor(2^40 / l)
OUT_MIN, OUT_MAX = -128, 127


def exp2_lut() -> list[int]:
    """EXP2_LUT[f] = round(2^(-f/256) * 2^15), f = 0..255 (16-bit entries)."""
    return [int(math.floor(2.0 ** (-f / 256.0) * E_ONE + 0.5)) for f in range(256)]


EXP2_LUT = exp2_lut()


def exp_unit(t: int) -> int:
    """Hardware exponent unit: e = 2^(-t/256) in Q1.15."""
    assert t >= 0
    ti = t >> EXP_FRAC_BITS
    if ti >= EXP_INT_LIMIT:
        return 0
    return EXP2_LUT[t & 0xFF] >> ti


def recip(l: int) -> int:
    assert l > 0
    return (1 << RECIP_SHIFT) // l


def sat8(x: int) -> int:
    return max(OUT_MIN, min(OUT_MAX, x))


def scale_from_float(c: float, mul_bits: int = 16) -> tuple[int, int]:
    """
    Encode a real-valued softmax scale c (logit = c * raw_score, natural-log
    units) into (SCALE_MUL, SCALE_SHIFT) such that
        SCALE_MUL / 2^SCALE_SHIFT ~= c * log2(e) * 2^EXP_FRAC_BITS
    with SCALE_MUL using as many of its mul_bits bits as possible.
    """
    target = c * math.log2(math.e) * (1 << EXP_FRAC_BITS)
    assert target > 0
    shift = 0
    while target * 2 ** (shift + 1) < (1 << mul_bits) and shift < 63:
        shift += 1
    mul = int(round(target * 2 ** shift))
    mul = min(mul, (1 << mul_bits) - 1)
    return mul, shift


# ------------------------------------------------------------- golden model
def attention_fixed(q, k, v, scale_mul: int, scale_shift: int, causal: bool = False,
                    return_trace: bool = False):
    """Bit-exact model. q,k,v: int arrays [N, D] in [-128,127]. Returns int8 [N, D]."""
    q = np.asarray(q, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    v = np.asarray(v, dtype=np.int64)
    n, d = q.shape
    out = np.zeros((n, d), dtype=np.int64)
    trace = []
    for i in range(n):
        L = i + 1 if causal else n
        s = [int(np.dot(q[i], k[j])) for j in range(L)]
        m = max(s)
        e = []
        for sj in s:
            t = ((m - sj) * scale_mul) >> scale_shift
            e.append(exp_unit(t))
        l = sum(e)
        acc = [sum(e[j] * int(v[j, c]) for j in range(L)) for c in range(d)]
        r = recip(l)
        for c in range(d):
            out[i, c] = sat8((acc[c] * r + (1 << (RECIP_SHIFT - 1))) >> RECIP_SHIFT)
        if return_trace:
            trace.append(dict(s=s, m=m, e=e, l=l, acc=acc, r=r))
    if return_trace:
        return out, trace
    return out


def attention_float(q, k, v, c: float, causal: bool = False):
    """IEEE double-precision reference: softmax(c * Q K^T) V (no output rounding)."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    n = q.shape[0]
    s = c * (q @ k.T)
    if causal:
        s = np.where(np.tril(np.ones((n, n), dtype=bool)), s, -np.inf)
    s = s - s.max(axis=1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=1, keepdims=True)
    return p @ v


# --------------------------------------------------------- cycle estimate
def cycle_model(n: int, d: int, causal: bool, div_cycles: int = 27) -> int:
    """
    Event-level performance model of the three-stage row pipeline
    (A: QK^T + max, B: exp + PV accumulate, C: reciprocal + normalise),
    including ping-pong bank back-pressure (A <- B) and hand-off stalls
    (B <- C).  Returns cycles from START to DONE.  Calibrated against the
    RTL: exact for the large majority of regression tests (see report).
    """
    wpr = d // 4
    a_free, b_free, c_free = 0, 0, 0
    release = [0, 0]                     # cycle a score bank becomes free
    for i in range(n):
        L = i + 1 if causal else n
        bank = i % 2
        fetch = max(a_free, release[bank])            # Q fetch (A)
        issue_end = fetch + 2 + L                     # K stream, 1 key/cycle
        a_free = issue_end
        row_done = issue_end + 2                      # mult + tree + write
        b_start = max(row_done + 1, b_free) + 1       # B latches bank metadata
        hand = b_start + L + 5                        # last accumulate
        stall = max(0, c_free - hand)                 # wait for stage C
        hand += stall
        release[bank] = b_start + L
        b_free = b_start + L + stall
        c_free = hand + 1 + div_cycles + wpr + 4      # 1/l + D/4 output words
    return c_free + 1


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N, D = 16, 32
    q = rng.integers(-128, 128, (N, D))
    k = rng.integers(-128, 128, (N, D))
    v = rng.integers(-128, 128, (N, D))
    c = (1 / 32) * (1 / 32) / math.sqrt(D)          # sq = sk = 1/32
    mul, sh = scale_from_float(c)
    hw = attention_fixed(q, k, v, mul, sh)
    ref = attention_float(q, k, v, mul / 2 ** sh / 256 / math.log2(math.e))
    err = np.abs(hw - ref)
    print(f"scale_mul={mul} scale_shift={sh}  max|err|={err.max():.3f} LSB  "
          f"mean|err|={err.mean():.3f} LSB")
