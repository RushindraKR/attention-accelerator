# Verification plan and results

## Strategy

The RTL is checked **bit for bit** against a golden model. Golden-model
accuracy is checked separately against IEEE fp64 attention. Keeping the two
questions apart ("is the RTL correct?" and "is the number format good
enough?") keeps both answers unambiguous.

```
  gen_vectors.py ──► Q,K,V,cfg (.hex) ──► tb_attn_top.sv ──AXI4-Lite──► attn_axil_top (DUT)
        │                                       │                              │
        └──► attn_golden.py (bit-exact) ──► O_expected.hex ◄── compare ── O read back
        └──► attention_float (fp64)    ──► accuracy statistics (LSB error, cosine)
```

## Testbenches

| Testbench | Scope | What it checks |
|---|---|---|
| `tb/tb_exp_unit.sv` | exp2 ROM | All 256 entries against `round(2^(-f/256) * 2^15)` computed in `real` arithmetic, plus strict monotonicity |
| `tb/tb_recip_div.sv` | divider | 20,008 divisions (8 edge cases + 20,000 random) against exact `floor(2^40/l)`, including l = 2^15 and l = 2^22 - 1 |
| `tb/tb_attn_top.sv` | full system through AXI4-Lite | Each test programs the CSRs, loads Q/K/V, starts the engine, waits for DONE (polling and IRQ, alternating), checks BUSY, the DONE W1C behaviour and IRQ de-assertion, reads O back and compares every word. Tests run back to back without reset, followed by a final zero-length run. |

The AXI master randomises AW/W ordering (AW first, W first, or both together)
and B/R back-pressure.

## Test suite (`model/gen_vectors.py`)

### Directed tests

| Test | Purpose |
|---|---|
| `basic_random` | smoke test |
| `full_length` / `full_length_causal` | N = NMAX, all address bits, both banks, causal masking |
| `single_key` | N = 1: the output must equal V exactly; degenerate pipeline |
| `odd_len_causal` | odd length plus causal: L = 1 on the first row |
| `max_magnitude` | Q = K = -128, giving the largest positive score, D * 16384 |
| `alternating_extremes` | ±128/127 patterns: sign handling and score-width corner cases |
| `sharp_softmax` / `max_mul_no_shift` | near one-hot softmax: t saturation (e = 0) |
| `flat_softmax` / `zero_scale` / `max_shift_uniform` | uniform weights: the denominator reaches L * 2^15 (divider upper range) |
| `gaussian_embeddings` (+causal) | realistic Q, K, V from correlated projections of Gaussian embeddings |
| `all_zero` | all-zero inputs |
| `identical_keys_mean` | all keys identical: the output is the mean of V |

### Constrained-random tests

Random N in 1..NMAX, random causal flag, scale varied over 2^±6 around the
nominal value, and 4 input-range profiles (full, small, positive-only,
negative-only).

## Results (`make regress`)

| D | NMAX | system tests | pass | bit errors | max \|err\| vs fp64 | mean \|err\| | min cosine |
|---|---|---|---|---|---|---|---|
| 8 | 16 | 46 | 46 | 0 | 0.577 LSB | 0.181 LSB | 0.99987 |
| 16 | 32 | 56 | 56 | 0 | 0.584 LSB | 0.183 LSB | 0.99959 |
| 32 | 64 | 76 | 76 | 0 | 0.591 LSB | 0.198 LSB | 0.99953 |
| 64 | 128 | 46 | 46 | 0 | 0.611 LSB | 0.199 LSB | 0.99923 |

Unit tests: exp ROM 256/256 PASS, divider 20,008/20,008 PASS.
Lint: `verilator --lint-only -Wall` is clean for all four configurations.

**Self-check of the checker.** Corrupting one expected word makes the
testbench report exactly 1 mismatch and FAIL. Comparisons are not vacuous.

## Coverage summary

The following corners are each hit by at least one directed test.
The output saturation logic is a safety net: because the softmax weights sum
to 1, real outputs stay inside the range of V, so saturation is not exercised.

- **Bank logic:** both ping-pong banks, plus bank release while the other bank is full (back-pressure)
- **Stage B:** stall from a busy stage C (any test with N < 37)
- **Exp unit:** t saturation (`z` flag), t = 0 (e = 1.0 exactly)
- **Denominator:** l = 2^15 (one-hot) and l = N * 2^15 (uniform)
- **Output:** full int8 range, from -128 to +127
- **Masking:** causal L = 1
- **Interface:** both AXI write orderings, IRQ and polling completion
- **Sequence length:** N = 0 and N = 1

Performance is checked as well: the CYCLES counter of every run is compared
with the analytical model in `attn_golden.cycle_model()`. The model is
within one cycle on 216 of 224 runs and never off by more than 1.1%.
