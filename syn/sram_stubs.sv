// Black-box stand-ins for the SRAMs during logic synthesis (they become
// SRAM macros / BRAMs in a real implementation flow).
(* blackbox *)
module attn_sram_row #(parameter int DEPTH = 64, parameter int D = 32) (
  input logic clk, input logic we,
  input logic [$clog2(DEPTH)-1:0] waddr_row, input logic [$clog2(D/4)-1:0] waddr_word,
  input logic [31:0] wdata, input logic re, input logic [$clog2(DEPTH)-1:0] raddr,
  output logic [D*8-1:0] rdata);
endmodule
(* blackbox *)
module attn_sram_1r1w #(parameter int DEPTH = 128, parameter int WIDTH = 32) (
  input logic clk, input logic we, input logic [$clog2(DEPTH)-1:0] waddr,
  input logic [WIDTH-1:0] wdata, input logic re, input logic [$clog2(DEPTH)-1:0] raddr,
  output logic [WIDTH-1:0] rdata);
endmodule
