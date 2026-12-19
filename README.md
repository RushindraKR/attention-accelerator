# ATTN-X: a hardware accelerator for transformer self-attention

ATTN-X is synthesizable SystemVerilog for the operation at the heart of every
transformer and LLM:

$$O = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d}} + M_{\text{causal}}\right)V$$

It runs QK^T, a numerically safe softmax and the PV product as a single
streaming **three-stage row pipeline** on int8 operands. It reaches more than
93% of its MAC peak at a sequence length of 64 and matches its bit-exact
golden model on every one of 224 system-level tests.

![architecture](docs/figures/architecture.png)

## Highlights

| | |
|---|---|
| **Dataflow** | Query-stationary row pipeline: stage A (QK^T + running max), stage B (exp + PV), stage C (1/l + normalise). Three query rows are in flight at once. |
| **Softmax** | Max-subtracted (overflow-proof). exp is computed as 2^-t with a 256 x 16 ROM and a barrel shifter, with log2(e) folded into the scale. Normalisation is deferred, FlashAttention-style. |
| **Causal masking** | Built in. Masked keys are never computed, so causal attention is about 1.5x *faster*. |
| **Throughput** | 2 x D int8 MACs per cycle. D = 32 at a 200 MHz reference clock gives 25.6 GOPS peak, and 23.8 GOPS measured at N = 64. |
| **Accuracy** | Measured against fp64 attention over 283k outputs: at most 0.61 LSB error, 0.20 LSB on average, cosine similarity of at least 0.9992. |
| **Interface** | AXI4-Lite slave with CSRs, memory-mapped Q/K/V/O windows, an IRQ and a cycle counter, plus a bare-metal C driver. |
| **Parameters** | D = 8 to 128 and NMAX = 16 to 128+ (both powers of two). Verified at 4 configurations. |
| **Quality** | Verilator `-Wall` lint clean. Yosys synthesis for generic CMOS and Xilinx 7-series. |

## Results at a glance (D = 32, NMAX = 64)

| N | Mode | Cycles (RTL) | Ideal N^2 | MAC utilisation |
|---|---|---|---|---|
| 16 | full | 684 | 256 | 37% (limited by stage C) |
| 32 | full | 1,356 | 1,024 | 76% |
| 64 | full | 4,400 | 4,096 | **93%** |
| 64 | causal | 2,964 | 2,080 (lower triangle) | 70% |

The optimised v1 micro-architecture uses tagged back-to-back pipelines and a
divider that skips known-zero quotient bits. It is 8 to 26% faster than the
stop-and-go v0 baseline, which is kept in `baseline_v0/` for comparison.

**FPGA estimate.** Yosys `synth_xilinx`, xc7, full AXI top:

| Resource | Count |
|---|---|
| LUTs (logic) | about 12.1k |
| RAM64M (distributed RAM) | 782 |
| Flip-flops | 4.8k |
| DSP48E1 | 84 |
| RAMB18 | 1 |

This fits a mid-size Artix-7 or Zynq-7020.

![waveform](docs/figures/waveform_run0.png)

## Repository layout

```
rtl/            synthesizable SystemVerilog
  attn_axil_top.sv      AXI4-Lite wrapper, CSRs, IRQ
  attn_core.sv          memories, ping-pong bank control, stage wiring
  attn_score_engine.sv  stage A: QK^T, running max
  attn_softmax_pv.sv    stage B: exp2 + PV accumulation
  attn_normalizer.sv    stage C: reciprocal multiply, round, saturate
  attn_recip_div.sv     27-cycle reciprocal divider
  attn_exp2_rom.sv      generated 2^(-f/256) ROM
  attn_sram_row.sv, attn_sram_1r1w.sv   SRAM models
model/          Python: bit-exact golden model, vector generator, ROM generator
tb/             testbenches: system (AXI), exp ROM, divider
sim/            regression runner, waveform runner, logs and results (sim/out)
syn/            Yosys scripts and reports (syn/out)
sw/             C driver + multi-head attention example
docs/           architecture spec, verification plan, figures
report/         technical report (LaTeX source + PDF)
baseline_v0/    first (unoptimised) RTL version and its measured cycles
```

## Quick start

Requirements:

- Icarus Verilog 12 or later
- Verilator 5 or later
- Yosys 0.33 or later
- Python 3 with numpy and matplotlib
- pdflatex (for the report only)

```bash
make lint      # Verilator -Wall
make sim       # quick system test (D=32)
make regress   # unit tests + 4 configurations + accuracy statistics
make wave      # VCD (sim/out/wave.vcd) + waveform figures
make synth     # Yosys generic + Xilinx 7-series
make report    # report/attn_x_report.pdf
```

To use the golden model directly:

```python
from model.attn_golden import attention_fixed, scale_from_float
mul, sh = scale_from_float((1/32) * (1/32) / 32**0.5)   # sq * sk / sqrt(d)
O = attention_fixed(Q, K, V, mul, sh, causal=True)        # bit-exact with the RTL
```

## Documentation

- [docs/architecture.md](docs/architecture.md): micro-architecture, number
  formats, pipelines, register map, programming sequence
- [docs/verification.md](docs/verification.md): verification plan, test suite,
  results
- [report/attn_x_report.pdf](report/attn_x_report.pdf): full technical report

## Design decisions

1. **Why a row pipeline instead of a big systolic array?** Softmax needs a
   whole row of scores before normalising. Pipelining whole rows across three
   stages keeps every MAC busy and never stores the N x N matrix.
2. **How is exp made cheap?** It is computed as 2^-t. The fractional part goes
   through a 256-entry ROM and the integer part is a right shift. The
   log2(e) * (1/sqrt(d)) * quant-scale factors collapse into one 16-bit
   multiplier and a shift.
3. **Why defer the division?** Dividing D accumulators per row instead of L*D
   probabilities lets one 27-cycle iterative divider serve the whole engine.
4. **What limits it?** Stage C for short rows (about 37 keys or fewer at
   D = 32) and the score buffer size (NMAX). The fixes are double-buffering
   stage C and tiling K/V with online softmax (FlashAttention-2).
