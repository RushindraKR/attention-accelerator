// -----------------------------------------------------------------------------
// tb_recip_div.sv -- reciprocal divider vs. exact integer division.
// q = floor(2^40 / l) for l in [2^15, 2^22): all edge cases + 20 000 random.
// -----------------------------------------------------------------------------
`timescale 1ns/1ps
module tb_recip_div;
  localparam int DW = 22, RS = 40, QW = 26, MINB = 15;
  logic clk = 0, rst_n = 0, start = 0, done;
  logic [DW-1:0] divisor;
  logic [QW-1:0] q;
  int errors = 0, n = 0, lat;
  longint unsigned l, expq;

  always #1 clk = ~clk;
  attn_recip_div #(.DW(DW), .RS(RS), .QW(QW), .MINB(MINB)) dut (
    .clk, .rst_n, .start, .divisor, .done, .quotient(q));

  task automatic check(input longint unsigned lv);
    @(negedge clk); divisor = DW'(lv); start = 1;
    @(negedge clk); start = 0;
    lat = 1;
    while (!done) begin @(negedge clk); lat++; end
    expq = (64'd1 << RS) / lv;
    n++;
    if (q !== QW'(expq)) begin
      errors++;
      if (errors < 10) $display("l=%0d q=%0d exp=%0d", lv, q, expq);
    end
  endtask

  initial begin
    repeat (3) @(negedge clk); rst_n = 1;
    check(1 << 15); check((1 << 15) + 1); check((1 << 16) - 1); check(1 << 16);
    check((1 << DW) - 1); check((1 << (DW - 1))); check(3 << 14); check(1000003);
    for (int i = 0; i < 20000; i++) begin
      l = (longint'($urandom) % ((1 << DW) - (1 << 15))) + (1 << 15);
      check(l);
    end
    if (errors == 0) $display("tb_recip_div: %0d/%0d divisions PASS (latency %0d cycles)", n, n, lat);
    else             $display("tb_recip_div: FAIL (%0d of %0d)", errors, n);
    $finish;
  end
endmodule
