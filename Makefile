# ATTN-X attention accelerator -- top-level flow
#   make lint        Verilator -Wall lint (D=32, NMAX=64)
#   make sim         quick system simulation (D=32, NMAX=64)
#   make regress     full regression: unit tests + 4 configs + accuracy stats
#   make wave        short run with VCD + waveform figures
#   make synth       Yosys synthesis (generic CMOS + Xilinx 7-series)
#   make figures     regenerate documentation figures
#   make report      build report/attn_x_report.pdf
#   make all         everything
PY      ?= python3
RTL     := $(sort $(wildcard rtl/*.sv))

.PHONY: all lint sim regress wave synth figures report rom clean

all: rom lint regress wave synth figures report

rom:
	$(PY) model/gen_exp_rom.py rtl/attn_exp2_rom.sv

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME --top-module attn_axil_top $(RTL)
	@echo "lint clean"

sim:
	$(PY) sim/run_regression.py --quick

regress:
	$(PY) sim/run_regression.py

wave:
	$(PY) sim/run_wave.py

synth:
	cd syn && mkdir -p out && yosys -q -l out/yosys_generic.log synth_generic.ys && \
	  yosys -q -l out/yosys_xc7.log synth_xc7.ys

figures:
	$(PY) docs/make_figures.py

report:
	cd report && pdflatex -interaction=nonstopmode attn_x_report.tex >/dev/null && \
	  pdflatex -interaction=nonstopmode attn_x_report.tex >/dev/null && echo "report/attn_x_report.pdf"

clean:
	rm -rf sim/out syn/out report/*.aux report/*.log report/*.out report/*.toc
