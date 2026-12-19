// -----------------------------------------------------------------------------
// tb_exp_unit.sv -- exhaustive check of the 2^(-f/256) ROM used by stage B.
// Every entry is compared against round(2^(-f/256) * 2^15) computed with
// real arithmetic, and the table is checked to be strictly decreasing.
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
module tb_exp_unit;
  logic [7:0]  addr;
  logic [15:0] data, prev;
  int errors = 0;
  real exact;
  integer expv;

  attn_exp2_rom dut (.addr(addr), .data(data));

  initial begin
    prev = 16'hFFFF;
    for (int f = 0; f < 256; f++) begin
      addr = f[7:0];
      #1;
      exact = (2.0 ** (-f / 256.0)) * 32768.0;
      expv  = $rtoi(exact + 0.5);
      if (data !== expv[15:0]) begin
        $display("ROM[%0d] = %0d, expected %0d", f, data, expv);
        errors++;
      end
      if (data >= prev) begin
        $display("ROM not strictly decreasing at %0d", f);
        errors++;
      end
      prev = data;
    end
    if (errors == 0) $display("tb_exp_unit: 256/256 ROM entries PASS");
    else             $display("tb_exp_unit: FAIL (%0d errors)", errors);
    $finish;
  end
endmodule
