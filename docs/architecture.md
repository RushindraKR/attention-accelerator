# ATTN-X micro-architecture specification

Version 1.0. This document describes the hardware in `rtl/`. The bit-exact
reference for every arithmetic step is `model/attn_golden.py`.

---

## 1. What the accelerator computes

ATTN-X computes one head of scaled dot-product attention, the core operation
of a transformer:

$$O = \mathrm{softmax}\big(c \cdot QK^\top + M\big)\,V$$

| Symbol | Shape | Format | Notes |
|---|---|---|---|
| Q, K, V | N x D | int8 | already projected and quantised by the host |
| c | scalar | 16-bit mantissa + 6-bit shift | folds 1/sqrt(D), the Q/K quantisation scales and log2(e) |
| M | N x N | 1 bit (CTRL.CAUSAL) | causal mask: key j is visible to query i only if j <= i |
| O | N x D | int8 | same quantisation scale as V (softmax weights sum to 1) |

The parameters are D (head dimension, a power of two, 8 to 128) and NMAX
(maximum sequence length, a power of two). The sequence length N is set at
run time with `SEQ_LEN` (1 to NMAX). Reference configuration: **D = 32, NMAX = 64**.
D = 8/NMAX = 16, D = 16/NMAX = 32 and D = 64/NMAX = 128 are verified too.

![architecture](figures/architecture.png)

## 2. Design decisions

| Decision | Why |
|---|---|
| **Row-wise dataflow.** One query row goes through the engine at a time, with the Q row held in a register (query-stationary). | The softmax is a per-row operation. Working row by row means the full N x N score matrix is never stored, only 2 x N scores. |
| **Three-stage row pipeline (A, B, C).** | QK^T, exp + PV and normalisation run on *different rows* at the same time, so a steady state of 1 key per cycle covers both matrix products. |
| **Running max in stage A.** | A numerically safe softmax needs m = max_j s_j. Stage A tracks it while it writes the scores, so no extra pass over the row is needed. |
| **Ping-pong score buffer** (2 banks x NMAX). | Stage A fills one bank while stage B drains the other. A bank is released as soon as B has *read* its last entry. |
| **exp evaluated as 2^-t** with the log2(e) factor folded into the scale. | Needs only a 256 x 16 ROM (the fractional part) and a barrel shift (the integer part). No multiplier or polynomial is needed for exp. |
| **Deferred normalisation** (as in FlashAttention). | Stage B accumulates the *un-normalised* sum of e_j * V_j and the sum l of the e_j. Stage C divides once per output element (D per row), not once per probability (L*D per row). |
| **One reciprocal per row, from a sequential divider.** | One division per row is cheap enough for an iterative radix-2 unit (27 cycles, about 430 cells). Stage C then multiplies by 1/l. |
| **Skipping quotient bits in the divider.** | The row maximum always contributes e = 1.0 = 2^15, so l >= 2^15. The first 15 quotient bits are therefore always zero and are skipped (27 cycles instead of 41). |
| **Causal masking by shortened rows.** | With CAUSAL set, row i streams only L = i+1 keys. Masked scores are never computed, so causal attention takes about 1.5x fewer cycles instead of costing extra. |
| **AXI4-Lite + memory-mapped buffers.** | The block drops into any SoC (Zynq, RISC-V or Arm) and can be driven by the small C driver in `sw/`. |

## 3. Number formats and datapath

For query row i with L keys (L = i+1 when causal, otherwise N):

| Step | Operation | Width (D = 32, NMAX = 64) | Where |
|---|---|---|---|
| 1 | s_j = sum_k Q[i,k] * K[j,k] | signed 16 + log2 D = 21 b | stage A, D multipliers + adder tree |
| 2 | m = max_j s_j | 21 b | stage A, running compare |
| 3 | t_j = ((m - s_j) * SCALE_MUL) >> SCALE_SHIFT | unsigned Q.8, log2 units | stage B, 1 multiplier + barrel shifter |
| 4 | e_j = ROM[t_j[7:0]] >> t_j[11:8], and 0 if t_j >= 16.0 | Q1.15 (1.0 = 32768) | stage B, ROM + shifter |
| 5 | l = sum_j e_j | 16 + log2 NMAX = 22 b | stage B |
| 6 | a_k = sum_j e_j * V[j,k] | signed 24 + log2 NMAX = 30 b | stage B, D MACs (17 x 8 bit) |
| 7 | r = floor(2^40 / l) | 26 b | stage C, sequential divider |
| 8 | O[i,k] = sat_int8((a_k * r + 2^39) >>> 40) | int8, round half up | stage C, 4 multipliers (30 x 27 bit) |

Every accumulator is sized so that it **cannot overflow** for any int8 input.
The widths come directly from the D and NMAX parameters.

**Scale encoding.** The host wants logits c * (q . k) in natural-log units.
The hardware needs t in log2 units with 8 fractional bits:

    SCALE_MUL / 2^SCALE_SHIFT  =  c * log2(e) * 256

`scale_from_float()` (Python) and `attn_x_scale()` (C) choose the largest shift
that keeps SCALE_MUL within 16 bits.

**Accuracy.** Measured over 283,104 outputs in all four configurations, against
IEEE fp64 attention that uses the same integer inputs and scale:

- maximum error 0.61 LSB
- mean absolute error 0.198 LSB
- worst-case cosine similarity 0.9992

An int8 output always has 0.5 LSB of irreducible rounding error, so the
datapath adds only about 0.1 LSB on top of that.

## 4. Pipelines

### Stage A: `attn_score_engine.sv`

```
cycle  c        c+1              c+2               c+3
       K addr   K row arrives    products -> tree  s_j -> score buffer
       issue    D x int8 MUL     (registered)      running max update
```

- The Q fetch takes 2 cycles per row and overlaps the 3-cycle drain of the
  previous row. Each pipeline stage carries its own bank, index and last-key
  tags.
- `row_done` fires in the cycle the last score is written, carrying the row
  max (forwarded through the compare), L and the row index.
- A waits before the Q fetch while its target bank is still full.

### Stage B: `attn_softmax_pv.sv`

```
c    : read score s_j and V row j
c+1  : diff = m - s_j
c+2  : diff * SCALE_MUL
c+3  : >> SCALE_SHIFT, saturation detect
c+4  : ROM[frac]
c+5  : e = ROM >> int
c+6  : l += e ; a[k] += e * V[j,k]  (k = 0..D-1)   -> hand-off to C on the last key
```

- First, last and row tags travel with each key, so row r+1 can enter while
  row r drains. The first key of a row *loads* the accumulators instead of
  adding to them, so no clear cycle is needed.
- A global advance enable stalls the whole pipeline only when a finished row
  meets a busy stage C. The SRAM read enables are gated by the same signal,
  so the registered read data is held.

### Stage C: `attn_normalizer.sv` + `attn_recip_div.sv`

- C takes a private copy of the D accumulators plus l, then starts the divider.
- After 27 cycles, 4 lanes of a_k * r → round → saturate produce one 32-bit
  output word per cycle (D/4 cycles per row).
- Cost per row: 27 + D/4 + 4 cycles, about 39 cycles for D = 32.

### Measured behaviour

![waveform](figures/waveform_zoom.png)

The stage with the most work per row sets the steady-state throughput:

| Stage | Cycles per row |
|---|---|
| A | L + 2 |
| B | L + 1 |
| C | 27 + D/4 + 4 |

For D = 32 the crossover is at L of about 37:

- **Short rows** are limited by stage C (the reciprocal).
- **Long rows** run at more than 93% of peak.

At N = 64, full attention takes 4,400 cycles against an ideal of 4,096.

## 5. Interfaces

### 5.1 AXI4-Lite slave (`attn_axil_top.sv`)

- 17-bit byte address, 32-bit data. Only full-word writes (WSTRB = 0xF) are
  accepted into the operand buffers.
- AW and W are accepted independently, in either order, with one outstanding
  write and one outstanding read.
- Reads have 2-cycle latency (AR → registered SRAM read → R).
- Every response is OKAY. Unmapped addresses read as 0.

### 5.2 Register map

| Offset | Name | Access | Bits |
|---|---|---|---|
| 0x00000 | CTRL | RW | [0] START (write 1, self-clearing, ignored while busy), [1] CAUSAL |
| 0x00004 | STATUS | RO/W1C | [0] BUSY, [1] DONE (sticky, write 1 to clear), [4:2] stage A/B/C busy |
| 0x00008 | SEQ_LEN | RW | [15:0] N, clamped to NMAX; N = 0 completes immediately |
| 0x0000C | SCALE_MUL | RW | [15:0] |
| 0x00010 | SCALE_SHIFT | RW | [5:0] |
| 0x00014 | IRQ_EN | RW | [0] `irq = DONE & IRQ_EN` |
| 0x00018 | CYCLES | RO | cycles taken by the last run (performance counter) |
| 0x0001C | HWCFG | RO | [15:0] D, [31:16] NMAX |
| 0x00020 | VERSION | RO | 0x41540100 ("AT", v1.0) |
| 0x04000 | Q window | WO | row-major, 4 x int8 per word with element 0 in bits [7:0], D/4 words per row |
| 0x08000 | K window | WO | same layout |
| 0x0C000 | V window | WO | same layout |
| 0x10000 | O window | RO | same layout |

Each window is 16 KB, so NMAX * D <= 16384.

### 5.3 Programming sequence

1. Write SEQ_LEN, SCALE_MUL and SCALE_SHIFT. Optionally set IRQ_EN.
2. Write Q, K and V through their windows. Only `N * D / 4` words each are needed.
3. Write CTRL = START | (CAUSAL << 1).
4. Wait for STATUS.DONE (polling) or for `irq`.
5. Write 0x2 to STATUS to clear DONE, then read O.

`sw/attn_x.c` implements this sequence. `sw/example_mha.c` runs 8-head causal
self-attention by calling the accelerator once per head.

## 6. Memories

| Memory | Organisation (D = 32, NMAX = 64) | Ports |
|---|---|---|
| Q, K, V | 64 x 256 b each, 32-bit word write enables | 1W (host) / 1R (engine, full row) |
| Score buffer | 128 x 21 b (2 banks) | 1W (A) / 1R (B) |
| O | 512 x 32 b | 1W (C) / 1R (host) |

All memories are simple dual-port with a registered read, which matches FPGA
BRAM/LUTRAM and standard SRAM compilers. In the Xilinx 7-series mapping,
Yosys places most of the buffers in distributed RAM (782 RAM64M) and one in a
RAMB18.

## 7. Limits and possible extensions

- **One head per run.** Multi-head attention loops in software. Two engines
  could share the K and V buffers for grouped-query attention (GQA).
- **NMAX is set at build time.** Longer sequences need the online-softmax
  (FlashAttention-2) variant, which tiles K and V and rescales the
  accumulators by 2^(m_old - m_new). This is an exact power-of-two shift in
  this number system, which makes it a natural next step.
- **Stage C limits rows shorter than about 37 keys.** Double-buffering the
  stage C accumulators (so the divider of row r+1 overlaps the output of
  row r), or a radix-4 divider, would move the crossover to about 25 keys.
- **The longest combinational path is the 30 x 27-bit normaliser multiply.**
  Retiming it into 2 stages is the first step for clocks above 250 MHz.
