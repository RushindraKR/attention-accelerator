// -----------------------------------------------------------------------------
// attn_sram_1r1w.sv
// Generic simple dual-port (1 write, 1 read) RAM with registered read.
// Used for the ping-pong score buffer and the output buffer.
// -----------------------------------------------------------------------------
module attn_sram_1r1w #(
  parameter int DEPTH = 128,
  parameter int WIDTH = 32,
  localparam int AW   = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
  input  logic             clk,
  input  logic             we,
  input  logic [AW-1:0]    waddr,
  input  logic [WIDTH-1:0] wdata,
  input  logic             re,
  input  logic [AW-1:0]    raddr,
  output logic [WIDTH-1:0] rdata
);
  logic [WIDTH-1:0] mem [0:DEPTH-1];

  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    if (re) rdata <= mem[raddr];
  end
endmodule
