// -----------------------------------------------------------------------------
// attn_normalizer.sv   --  Pipeline stage C :  O[i,k] = a_k / l
//
//   r      = floor(2^40 / l)                      (attn_recip_div, 41 cycles)
//   O[i,k] = sat_int8( (a_k * r + 2^39) >>> 40 )  (round-half-up)
//
// Stage C owns a private copy of the D accumulators, so stage B can start
// accumulating the next row while this row is being normalised.  Outputs are
// produced 4 at a time (one 32-bit output-buffer word per cycle) with 4
// multipliers, so the whole stage costs RS+1 + D/4 + 3 cycles per row.
// -----------------------------------------------------------------------------
module attn_normalizer #(
  parameter int D    = 32,
  parameter int NMAX = 64,
  localparam int NW   = $clog2(NMAX),
  localparam int SUMW = 16 + $clog2(NMAX),
  localparam int ACCW = 24 + $clog2(NMAX),
  localparam int RS   = 40,
  localparam int RW   = 26,
  localparam int WPR  = D / 4,
  localparam int WW   = (WPR > 1) ? $clog2(WPR) : 1,
  localparam int OAW  = $clog2(NMAX * WPR),
  localparam int MW   = ACCW + RW + 1          // signed product width
) (
  input  logic              clk,
  input  logic              rst_n,
  // hand-off from stage B
  output logic              ready,
  input  logic              hand_valid,
  input  logic [D*ACCW-1:0] hand_acc,
  input  logic [SUMW-1:0]   hand_sum,
  input  logic [NW-1:0]     hand_row,
  // output buffer write port (32-bit words, row-major)
  output logic              o_we,
  output logic [OAW-1:0]    o_waddr,
  output logic [31:0]       o_wdata,
  // status
  output logic              row_done,          // 1-cycle pulse
  output logic [NW-1:0]     row_done_idx,
  output logic              busy
);

  typedef enum logic [1:0] {S_IDLE, S_DIV, S_NORM, S_DONE} state_t;
  state_t state;

  logic [D*ACCW-1:0] acc_c;
  logic [NW-1:0]     row_c;
  logic [RW-1:0]     recip_r;
  logic              div_done;
  logic [RW-1:0]     div_q;
  logic [WW:0]       w;                        // output word issue counter

  attn_recip_div #(.DW(SUMW), .RS(RS), .QW(RW)) u_div (
    .clk, .rst_n,
    .start   (hand_valid && ready),
    .divisor (hand_sum),
    .done    (div_done),
    .quotient(div_q)
  );

  // ---------------------------------------------------------------- control
  logic         n1_v, n2_v;
  logic [WW-1:0] n1_w;
  wire issue = (state == S_NORM) && (w < (WW+1)'(WPR));

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; w <= '0; row_c <= '0; recip_r <= '0;
    end else begin
      case (state)
        S_IDLE: if (hand_valid) begin
          row_c <= hand_row;
          state <= S_DIV;
        end
        S_DIV: if (div_done) begin
          recip_r <= div_q;
          w       <= '0;
          state   <= S_NORM;
        end
        S_NORM: begin
          if (issue) w <= w + 1'b1;
          if (!issue && !n1_v && !n2_v) state <= S_DONE;
        end
        S_DONE: state <= S_IDLE;
        default: state <= S_IDLE;
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (state == S_IDLE && hand_valid) acc_c <= hand_acc;
  end

  // ---------------------------------------------------------------- datapath
  // N1: 4 lanes of a_k * r ; N2: round, shift, saturate, write
  logic signed [MW-1:0] mprod [0:3];
  logic [WW-1:0]        n2_w;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin n1_v <= 1'b0; n2_v <= 1'b0; end
    else begin n1_v <= issue; n2_v <= n1_v; end
  end

  always_ff @(posedge clk) begin
    if (issue) begin
      for (int ln = 0; ln < 4; ln++)
        mprod[ln] <= MW'($signed(acc_c[(w[WW-1:0]*4 + ln)*ACCW +: ACCW])) *
                     $signed({1'b0, recip_r});
      n1_w <= w[WW-1:0];
    end
    if (n1_v) n2_w <= n1_w;
  end

  // round-half-up + arithmetic shift + saturation to int8
  /* verilator lint_off UNUSEDSIGNAL */
  function automatic logic [7:0] round_sat(input logic signed [MW-1:0] p);
    logic signed [MW-1:0] rnd;
    logic signed [MW-RS-1:0] sh;
    rnd = p + (MW'(1) <<< (RS - 1));
    sh  = rnd[MW-1:RS];
    if (sh > $signed((MW-RS)'(127)))       round_sat = 8'h7F;
    else if (sh < -$signed((MW-RS)'(128))) round_sat = 8'h80;
    else                                    round_sat = sh[7:0];
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

  logic [31:0] o_word;
  always_ff @(posedge clk) begin
    if (n1_v)
      for (int ln = 0; ln < 4; ln++)
        o_word[ln*8 +: 8] <= round_sat(mprod[ln]);
  end

  assign o_we    = n2_v;
  assign o_waddr = OAW'(row_c) * OAW'(WPR) + OAW'(n2_w);
  assign o_wdata = o_word;

  assign ready        = (state == S_IDLE);
  assign row_done     = (state == S_DONE);
  assign row_done_idx = row_c;
  assign busy         = (state != S_IDLE);

endmodule
