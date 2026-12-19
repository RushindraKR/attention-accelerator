// -----------------------------------------------------------------------------
// attn_sram_row.sv
// Row-wide 1R1W SRAM used for the Q, K and V operand buffers.
//   * Write side : 32-bit host words (4 x int8), addressed by {row, word}.
//   * Read side  : one full row (D x int8) per cycle, registered output
//                  (1-cycle latency, maps onto FPGA BRAM / an SRAM macro with
//                  per-word write enables).
// -----------------------------------------------------------------------------
module attn_sram_row #(
  parameter int DEPTH = 64,          // rows (max sequence length)
  parameter int D     = 32,          // int8 elements per row (head dim)
  localparam int RW   = D * 8,       // row width in bits
  localparam int WPR  = D / 4,       // 32-bit words per row
  localparam int AW   = (DEPTH > 1) ? $clog2(DEPTH) : 1,
  localparam int WW   = (WPR > 1) ? $clog2(WPR) : 1
) (
  input  logic          clk,
  // host write port
  input  logic          we,
  input  logic [AW-1:0] waddr_row,
  input  logic [WW-1:0] waddr_word,
  input  logic [31:0]   wdata,
  // engine read port
  input  logic          re,
  input  logic [AW-1:0] raddr,
  output logic [RW-1:0] rdata
);
  logic [RW-1:0] mem [0:DEPTH-1];

  always_ff @(posedge clk) begin
    if (we)
      mem[waddr_row][waddr_word*32 +: 32] <= wdata;
    if (re)
      rdata <= mem[raddr];
  end
endmodule
