// -----------------------------------------------------------------------------
// attn_recip_div.sv  --  Sequential reciprocal:  q = floor(2^RS / divisor)
//
// Radix-2 restoring division, one quotient bit per cycle (RS+1 cycles).
// One reciprocal is needed per query row, so a tiny iterative unit is
// enough: it is fully hidden behind the L-cycle streaming of stages A/B
// for any L >= RS+1, and replaces D dividers with D multipliers in stage C.
// -----------------------------------------------------------------------------
module attn_recip_div #(
  parameter int DW = 22,                 // divisor width
  parameter int RS = 40,                 // reciprocal shift (dividend = 2^RS)
  parameter int QW = 26                  // quotient width kept
) (
  input  logic          clk,
  input  logic          rst_n,
  input  logic          start,
  input  logic [DW-1:0] divisor,         // must be non-zero
  output logic          done,            // 1-cycle pulse
  output logic [QW-1:0] quotient
);
  localparam int CW = $clog2(RS + 2);

  logic          run;
  logic [CW-1:0] bit_idx;                // dividend bit being shifted in
  logic [DW:0]   rem;
  logic [QW-1:0] q;
  logic [DW-1:0] dvs;

  wire          nbit   = (bit_idx == CW'(RS));   // dividend = 1 << RS
  wire [DW+1:0] shrem  = {rem, nbit};
  wire          ge     = (shrem >= {2'b00, dvs});
  /* verilator lint_off UNUSEDSIGNAL */
  wire [DW+1:0] subrem = shrem - {2'b00, dvs};   // MSB is always 0 when used
  /* verilator lint_on UNUSEDSIGNAL */

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      run <= 1'b0; bit_idx <= '0; rem <= '0; q <= '0; dvs <= '0; done <= 1'b0;
    end else begin
      done <= 1'b0;
      if (start) begin
        run     <= 1'b1;
        bit_idx <= CW'(RS);
        rem     <= '0;
        q       <= '0;
        dvs     <= divisor;
      end else if (run) begin
        rem     <= ge ? subrem[DW:0] : shrem[DW:0];
        q       <= {q[QW-2:0], ge};
        if (bit_idx == '0) begin
          run  <= 1'b0;
          done <= 1'b1;
        end else begin
          bit_idx <= bit_idx - 1'b1;
        end
      end
    end
  end

  assign quotient = q;
endmodule
