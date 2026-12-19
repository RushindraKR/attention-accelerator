// -----------------------------------------------------------------------------
// attn_core.sv  --  ATTN-X scaled dot-product attention engine (one head)
//
//              O = softmax( c * Q K^T  [+ causal mask] ) V
//
// Q, K, V : seq_len x D int8      O : seq_len x D int8
//
// Three-stage *row pipeline*:
//
//      +-----------+  score   +-------------+  acc,l   +--------------+
//  Q,K |  Stage A  |  bank 0  |   Stage B   |  ------> |   Stage C    | O
//  --->|  QK^T     |--------->| exp + e.V   |          | 1/l, scale,  |--->
//      |  + max    |  bank 1  |  (one pass) |          | round, sat   |
//      +-----------+ (ping-   +-------------+          +--------------+
//                     pong)
//
// While stage A computes row i+1 into one score bank, stage B consumes row i
// from the other bank and stage C normalises row i-1.  In steady state the
// engine therefore sustains 1 key/cycle through all of QK^T, softmax and PV,
// i.e. 2*D MACs per cycle, ~seq_len^2 cycles per head.
// -----------------------------------------------------------------------------
module attn_core #(
  parameter int D    = 32,                        // head dimension (8..128, pow2)
  parameter int NMAX = 64,                        // max sequence length (pow2)
  localparam int NW   = $clog2(NMAX),
  localparam int LW   = $clog2(NMAX + 1),
  localparam int WPR  = D / 4,
  localparam int WW   = (WPR > 1) ? $clog2(WPR) : 1,
  localparam int OAW  = $clog2(NMAX * WPR),
  localparam int SW   = 16 + $clog2(D),
  localparam int SUMW = 16 + $clog2(NMAX),
  localparam int ACCW = 24 + $clog2(NMAX)
) (
  input  logic           clk,
  input  logic           rst_n,
  // control / configuration
  input  logic           start,                   // pulse
  input  logic [LW-1:0]  seq_len,
  input  logic           causal,
  input  logic [15:0]    scale_mul,
  input  logic [5:0]     scale_shift,
  output logic           busy,
  output logic           done,                    // 1-cycle pulse
  output logic [31:0]    cycles,                  // perf counter (last run)
  output logic [2:0]     stage_busy,              // {C, B, A} debug status
  // host write ports for operands (32-bit words)
  input  logic           q_we, k_we, v_we,
  input  logic [NW-1:0]  op_wrow,
  input  logic [WW-1:0]  op_wword,
  input  logic [31:0]    op_wdata,
  // host read port for the output
  input  logic           o_re,
  input  logic [OAW-1:0] o_raddr,
  output logic [31:0]    o_rdata
);

  // ------------------------------------------------------------ run control
  logic run;
  logic [LW-1:0] len_r;
  logic [31:0]   cyc;
  logic          a_start;
  logic          c_row_done;
  logic [NW-1:0] c_row_idx;

  wire zero_len = (seq_len == '0);
  assign a_start = start && !run && !zero_len;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      run <= 1'b0; len_r <= '0; cyc <= '0; cycles <= '0; done <= 1'b0;
    end else begin
      done <= 1'b0;
      if (start && !run) begin
        if (zero_len) begin
          done   <= 1'b1;                          // nothing to do
          cycles <= '0;
        end else begin
          run   <= 1'b1;
          len_r <= seq_len;
          cyc   <= 32'd1;
        end
      end else if (run) begin
        cyc <= cyc + 1'b1;
        if (c_row_done && (LW'(c_row_idx) == len_r - 1'b1)) begin
          run    <= 1'b0;
          done   <= 1'b1;
          cycles <= cyc + 1'b1;
        end
      end
    end
  end
  assign busy = run;

  // ------------------------------------------------------------ operand SRAMs
  logic           q_re, k_re, v_re;
  logic [NW-1:0]  q_raddr, k_raddr, v_raddr;
  logic [D*8-1:0] q_rdata, k_rdata, v_rdata;

  attn_sram_row #(.DEPTH(NMAX), .D(D)) u_qmem (.clk,
    .we(q_we), .waddr_row(op_wrow), .waddr_word(op_wword), .wdata(op_wdata),
    .re(q_re), .raddr(q_raddr), .rdata(q_rdata));
  attn_sram_row #(.DEPTH(NMAX), .D(D)) u_kmem (.clk,
    .we(k_we), .waddr_row(op_wrow), .waddr_word(op_wword), .wdata(op_wdata),
    .re(k_re), .raddr(k_raddr), .rdata(k_rdata));
  attn_sram_row #(.DEPTH(NMAX), .D(D)) u_vmem (.clk,
    .we(v_we), .waddr_row(op_wrow), .waddr_word(op_wword), .wdata(op_wdata),
    .re(v_re), .raddr(v_raddr), .rdata(v_rdata));

  // ------------------------------------------------------------ score buffer
  logic          sb_we, sb_re;
  logic [NW:0]   sb_waddr, sb_raddr;
  logic [SW-1:0] sb_wdata, sb_rdata;

  attn_sram_1r1w #(.DEPTH(2*NMAX), .WIDTH(SW)) u_sbuf (.clk,
    .we(sb_we), .waddr(sb_waddr), .wdata(sb_wdata),
    .re(sb_re), .raddr(sb_raddr), .rdata(sb_rdata));

  // ------------------------------------------------------------ bank status
  logic [1:0]    bank_full;
  logic [SW-1:0] bank_max [0:1];
  logic [LW-1:0] bank_len [0:1];
  logic [NW-1:0] bank_row [0:1];

  logic          a_row_done, a_row_bank;
  logic [SW-1:0] a_row_max;
  logic [LW-1:0] a_row_len;
  logic [NW-1:0] a_row_idx;
  logic          b_release, b_release_id;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      bank_full <= '0;
      for (int b = 0; b < 2; b++) begin
        bank_max[b] <= '0; bank_len[b] <= '0; bank_row[b] <= '0;
      end
    end else begin
      if (a_start) bank_full <= '0;
      else begin
        if (a_row_done) begin
          bank_full[a_row_bank] <= 1'b1;
          bank_max [a_row_bank] <= a_row_max;
          bank_len [a_row_bank] <= a_row_len;
          bank_row [a_row_bank] <= a_row_idx;
        end
        if (b_release) bank_full[b_release_id] <= 1'b0;
      end
    end
  end

  // ------------------------------------------------------------ stage A
  logic a_busy, b_busy, c_busy;

  attn_score_engine #(.D(D), .NMAX(NMAX)) u_stage_a (
    .clk, .rst_n,
    .start    (a_start),
    .seq_len  (seq_len),
    .causal   (causal),
    .bank_full(bank_full),
    .q_re, .q_raddr, .q_rdata,
    .k_re, .k_raddr, .k_rdata,
    .sb_we, .sb_waddr, .sb_wdata,
    .row_done (a_row_done),
    .row_bank (a_row_bank),
    .row_max  (a_row_max),
    .row_len  (a_row_len),
    .row_idx  (a_row_idx),
    .busy     (a_busy)
  );

  // ------------------------------------------------------------ stage B
  logic                c_ready, hand_valid;
  logic [D*ACCW-1:0]   hand_acc;
  logic [SUMW-1:0]     hand_sum;
  logic [NW-1:0]       hand_row;

  attn_softmax_pv #(.D(D), .NMAX(NMAX)) u_stage_b (
    .clk, .rst_n,
    .start          (a_start),
    .scale_mul, .scale_shift,
    .bank_full, .bank_max, .bank_len, .bank_row,
    .bank_release   (b_release),
    .bank_release_id(b_release_id),
    .sb_re, .sb_raddr, .sb_rdata,
    .v_re, .v_raddr, .v_rdata,
    .c_ready, .hand_valid, .hand_acc, .hand_sum, .hand_row,
    .busy           (b_busy)
  );

  // ------------------------------------------------------------ stage C
  logic           o_we;
  logic [OAW-1:0] o_waddr;
  logic [31:0]    o_wdata;

  attn_normalizer #(.D(D), .NMAX(NMAX)) u_stage_c (
    .clk, .rst_n,
    .ready     (c_ready),
    .hand_valid, .hand_acc, .hand_sum, .hand_row,
    .o_we, .o_waddr, .o_wdata,
    .row_done    (c_row_done),
    .row_done_idx(c_row_idx),
    .busy        (c_busy)
  );

  assign stage_busy = {c_busy, b_busy, a_busy};

  // ------------------------------------------------------------ output SRAM
  attn_sram_1r1w #(.DEPTH(NMAX*WPR), .WIDTH(32)) u_omem (.clk,
    .we(o_we), .waddr(o_waddr), .wdata(o_wdata),
    .re(o_re), .raddr(o_raddr), .rdata(o_rdata));

endmodule
