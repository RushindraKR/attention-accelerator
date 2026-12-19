// -----------------------------------------------------------------------------
// attn_score_engine.sv   --  Pipeline stage A :  S[i,:] = Q[i,:] . K^T
//
// For each query row i the engine
//   1. fetches Q[i,:] once and holds it in a register (query-stationary),
//   2. streams K rows j = 0..L-1 at one row per cycle,
//   3. computes the D-wide dot product with D parallel int8 x int8
//      multipliers followed by a balanced, registered adder tree,
//   4. writes s_j into the ping-pong score buffer bank it owns, and
//   5. tracks the running row maximum m_i (needed for a numerically safe
//      softmax) on the fly, so no second pass over the scores is needed.
//
// Throughput : 1 score / cycle   (D MACs / cycle)
// Latency    : K read (1) + multiply (1) + adder tree (1) + write (1)
// L = i+1 when causal masking is enabled (keys j > i are never computed,
// which also skips ~half the work for decoder-style attention).
// -----------------------------------------------------------------------------
module attn_score_engine #(
  parameter int D    = 32,
  parameter int NMAX = 64,
  localparam int SW  = 16 + $clog2(D),              // signed score width
  localparam int NW  = $clog2(NMAX),                // row index width
  localparam int LW  = $clog2(NMAX + 1)             // length width
) (
  input  logic              clk,
  input  logic              rst_n,
  // control
  input  logic              start,                 // pulse: begin a new head
  input  logic [LW-1:0]     seq_len,               // 1..NMAX
  input  logic              causal,
  input  logic [1:0]        bank_full,             // ping-pong bank status
  // Q / K operand SRAM read ports
  output logic              q_re,
  output logic [NW-1:0]     q_raddr,
  input  logic [D*8-1:0]    q_rdata,
  output logic              k_re,
  output logic [NW-1:0]     k_raddr,
  input  logic [D*8-1:0]    k_rdata,
  // score buffer write port  (address = {bank, j})
  output logic              sb_we,
  output logic [NW:0]       sb_waddr,
  output logic [SW-1:0]     sb_wdata,
  // row completion (to bank-status logic / stage B)
  output logic              row_done,              // 1-cycle pulse
  output logic              row_bank,
  output logic [SW-1:0]     row_max,
  output logic [LW-1:0]     row_len,
  output logic [NW-1:0]     row_idx,
  output logic              busy
);

  typedef enum logic [2:0] {S_IDLE, S_WAIT_BANK, S_QFETCH, S_QLATCH, S_RUN, S_DRAIN, S_DONE} state_t;
  state_t state;

  logic [LW-1:0]  len_r;          // sequence length of this head
  logic           causal_r;
  logic [NW-1:0]  row;            // current query row i
  logic [LW-1:0]  row_l;          // keys for this row
  logic [LW-1:0]  j;              // key issue counter
  logic           wbank;          // bank owned by stage A
  logic [D*8-1:0] q_row;          // query-stationary register

  // ---------------------------------------------------------------- pipeline
  logic           v1, v2, v3;     // valid: k data / products / sum
  logic           l1, l2, l3;     // last-element flags
  logic [NW-1:0]  j1, j2, j3;
  logic signed [15:0]   prod [0:D-1];
  logic signed [SW-1:0] s3;
  logic signed [SW-1:0] max_r;

  wire issue = (state == S_RUN);
  wire last_issue = issue && (j == row_l - 1'b1);

  // balanced adder tree over the registered products (combinational, then
  // registered into s3).  node[0] is the root; leaves are node[D-1 .. 2D-2].
  /* verilator lint_off UNOPTFLAT */
  logic signed [SW-1:0] node [0:2*D-2];
  /* verilator lint_on UNOPTFLAT */
  genvar g;
  generate
    for (g = 0; g < D; g++) begin : g_leaf
      assign node[D-1+g] = SW'(prod[g]);
    end
    for (g = 0; g < D-1; g++) begin : g_tree
      assign node[g] = node[2*g+1] + node[2*g+2];
    end
  endgenerate

  // ---------------------------------------------------------------- control
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state    <= S_IDLE;
      len_r    <= '0;
      causal_r <= 1'b0;
      row      <= '0;
      row_l    <= '0;
      j        <= '0;
      wbank    <= 1'b0;
      q_row    <= '0;
    end else begin
      case (state)
        S_IDLE: if (start) begin
          len_r    <= seq_len;
          causal_r <= causal;
          row      <= '0;
          wbank    <= 1'b0;
          state    <= S_WAIT_BANK;
        end
        S_WAIT_BANK: if (!bank_full[wbank]) begin
          row_l <= causal_r ? LW'(row) + 1'b1 : len_r;
          state <= S_QFETCH;
        end
        S_QFETCH: state <= S_QLATCH;                 // Q read issued
        S_QLATCH: begin                              // Q row arrives
          q_row <= q_rdata;
          j     <= '0;
          state <= S_RUN;
        end
        S_RUN: begin
          j <= j + 1'b1;
          if (last_issue) state <= S_DRAIN;
        end
        S_DRAIN: if (l3) state <= S_DONE;            // last score written
        S_DONE: begin
          wbank <= ~wbank;
          if (LW'(row) == len_r - 1'b1) begin
            state <= S_IDLE;
          end else begin
            row   <= row + 1'b1;
            state <= S_WAIT_BANK;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  assign q_re    = (state == S_QFETCH);
  assign q_raddr = row;
  assign k_re    = issue;
  assign k_raddr = j[NW-1:0];

  // ---------------------------------------------------------------- datapath
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      {v1, v2, v3} <= '0;
      {l1, l2, l3} <= '0;
      j1 <= '0; j2 <= '0; j3 <= '0;
      s3 <= '0;
      max_r <= '0;
    end else begin
      // stage 1: K row is being read (registered SRAM output next cycle)
      v1 <= issue;      l1 <= last_issue;  j1 <= j[NW-1:0];
      // stage 2: D parallel multipliers
      v2 <= v1;         l2 <= l1 & v1;     j2 <= j1;
      // stage 3: adder tree
      v3 <= v2;         l3 <= l2 & v2;     j3 <= j2;
      if (v2) s3 <= node[0];
      // stage 4 (write): running max
      if (v3) max_r <= (j3 == '0 || s3 > max_r) ? s3 : max_r;
    end
  end

  always_ff @(posedge clk) begin
    if (v1) begin
      for (int k = 0; k < D; k++)
        prod[k] <= $signed(q_row[k*8 +: 8]) * $signed(k_rdata[k*8 +: 8]);
    end
  end

  assign sb_we    = v3;
  assign sb_waddr = {wbank, j3};
  assign sb_wdata = s3;

  // ---------------------------------------------------------------- outputs
  assign row_done = (state == S_DONE);
  assign row_bank = wbank;
  assign row_max  = max_r;
  assign row_len  = row_l;
  assign row_idx  = row;
  assign busy     = (state != S_IDLE);

endmodule
