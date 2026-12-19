// -----------------------------------------------------------------------------
// attn_softmax_pv.sv   --  Pipeline stage B :  e = exp(s - m),  a = e . V
//
// Consumes one full bank of scores (one query row) produced by stage A and
// performs, in a single streaming pass at one key per cycle:
//
//   t_j = ((m - s_j) * SCALE_MUL) >> SCALE_SHIFT    exponent in log2 units, Q.8
//   e_j = 2^(-t_j)    = ROM[t_j[7:0]] >> t_j[11:8]  Q1.15, flushed to 0 if t>=16
//   l  += e_j                                       softmax denominator
//   a_k += e_j * V[j,k]   for k = 0..D-1            un-normalised output (D MACs)
//
// Normalisation (division by l) is *deferred* to stage C, so it is done
// D times per row instead of L*D times -- the same trick FlashAttention uses.
// exp() is evaluated as a power of two: the log2(e) factor is folded into
// SCALE_MUL, so the hardware needs only a 256-entry ROM and a barrel shifter.
//
// Pipeline (issue at cycle c):
//   c   : read score buffer + V row
//   c+1 : diff = m - s
//   c+2 : prod = diff * SCALE_MUL
//   c+3 : t = prod >> SCALE_SHIFT, saturation detect
//   c+4 : ROM lookup
//   c+5 : e = ROM >> int(t)
//   c+6 : accumulate  (l, a[0..D-1]); on the last key of a row the finished
//         sums are handed to stage C in the same cycle.
//
// Every stage carries first/last/row tags, so consecutive rows stream through
// back-to-back (1 bubble per row).  If stage C is still busy when a row
// finishes, the whole pipeline stalls (global advance enable).
// -----------------------------------------------------------------------------
module attn_softmax_pv #(
  parameter int D    = 32,
  parameter int NMAX = 64,
  localparam int SW  = 16 + $clog2(D),
  localparam int NW  = $clog2(NMAX),
  localparam int LW  = $clog2(NMAX + 1),
  localparam int EW  = 16,                        // e: Q1.15 unsigned
  localparam int SUMW = 16 + $clog2(NMAX),        // denominator width
  localparam int ACCW = 24 + $clog2(NMAX),        // accumulator width
  localparam int PW  = SW + 16                    // diff * SCALE_MUL width
) (
  input  logic               clk,
  input  logic               rst_n,
  input  logic               start,              // pulse: new head
  // configuration
  input  logic [15:0]        scale_mul,
  input  logic [5:0]         scale_shift,
  // bank status from stage A
  input  logic [1:0]         bank_full,
  input  logic [2*SW-1:0]    bank_max,          // {bank1, bank0}
  input  logic [2*LW-1:0]    bank_len,
  input  logic [2*NW-1:0]    bank_row,
  output logic               bank_release,       // 1-cycle pulse
  output logic               bank_release_id,
  // score buffer + V read ports
  output logic               sb_re,
  output logic [NW:0]        sb_raddr,
  input  logic [SW-1:0]      sb_rdata,
  output logic               v_re,
  output logic [NW-1:0]      v_raddr,
  input  logic [D*8-1:0]     v_rdata,
  // hand-off to stage C
  input  logic               c_ready,
  output logic               hand_valid,         // 1-cycle pulse
  output logic [D*ACCW-1:0]  hand_acc,
  output logic [SUMW-1:0]    hand_sum,
  output logic [NW-1:0]      hand_row,
  output logic               busy
);

  typedef enum logic {S_IDLE, S_RUN} state_t;
  state_t state;

  logic                 rbank;
  logic [LW-1:0]        len_l;
  logic signed [SW-1:0] m_l;
  logic [NW-1:0]        row_l;
  logic [LW-1:0]        j;

  // pipeline tags: index 0 = issue cycle, 1..5 = stage registers
  logic [5:0]           vld;
  logic [5:0]           fst, lst;
  logic [NW-1:0]        rw [0:5];

  // global advance: stall only when a finished row cannot be handed to C
  wire adv        = !(vld[5] && lst[5] && !c_ready);
  wire issue      = (state == S_RUN) && adv;
  wire last_issue = issue && (j == len_l - 1'b1);

  // ---------------------------------------------------------------- control
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state <= S_IDLE; rbank <= 1'b0; len_l <= '0; m_l <= '0; row_l <= '0; j <= '0;
    end else if (start) begin
      state <= S_IDLE; rbank <= 1'b0;
    end else if (adv) begin
      case (state)
        S_IDLE: if (bank_full[rbank]) begin
          len_l <= bank_len[rbank*LW +: LW];
          m_l   <= bank_max[rbank*SW +: SW];
          row_l <= bank_row[rbank*NW +: NW];
          j     <= '0;
          state <= S_RUN;
        end
        S_RUN: begin
          j <= j + 1'b1;
          if (last_issue) begin
            rbank <= ~rbank;
            state <= S_IDLE;
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  // the score bank can be handed back to stage A as soon as its last entry
  // has been read: everything needed later (m, L, row) is latched locally.
  assign bank_release    = last_issue;
  assign bank_release_id = rbank;

  assign sb_re    = issue;
  assign sb_raddr = {rbank, j[NW-1:0]};
  assign v_re     = issue;
  assign v_raddr  = j[NW-1:0];

  // ---------------------------------------------------------------- datapath
  logic [SW-1:0]        diff2;
  logic [PW-1:0]        prod3;
  logic                 z4, z5;
  logic [7:0]           frac4;
  logic [3:0]           ti4, ti5;
  logic [15:0]          rom5;
  logic [EW-1:0]        e6;
  logic [D*8-1:0]       vr2, vr3, vr4, vr5, vr6;
  logic [15:0]          rom_q;
  logic [PW-1:0]        t_full;

  logic [SUMW-1:0]           sum_r, sum_new;
  logic signed [ACCW-1:0]    acc_r   [0:D-1];
  logic signed [ACCW-1:0]    acc_new [0:D-1];
  logic signed [24:0]        pv      [0:D-1];

  attn_exp2_rom u_rom (.addr(frac4), .data(rom_q));

  assign t_full = prod3 >> scale_shift;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      vld <= '0; fst <= '0; lst <= '0;
      for (int s = 0; s < 6; s++) rw[s] <= '0;
    end else if (start) begin
      vld <= '0;
    end else if (adv) begin
      vld <= {vld[4:0], issue};
      fst <= {fst[4:0], issue && (j == '0)};
      lst <= {lst[4:0], last_issue};
      rw[0] <= row_l;
      for (int s = 1; s < 6; s++) rw[s] <= rw[s-1];
    end
  end

  always_ff @(posedge clk) begin
    if (adv) begin
      // stage 1 : score + V row available -> distance to the row max (>= 0)
      if (vld[0]) begin
        diff2 <= SW'(m_l - $signed(sb_rdata));
        vr2   <= v_rdata;
      end
      // stage 2 : scale (folds 1/sqrt(d), quant scales and log2(e))
      if (vld[1]) begin
        prod3 <= PW'(diff2) * PW'(scale_mul);
        vr3   <= vr2;
      end
      // stage 3 : shift into Q.8 log2 units, saturation detect (t >= 16.0)
      if (vld[2]) begin
        frac4 <= t_full[7:0];
        ti4   <= t_full[11:8];
        z4    <= |t_full[PW-1:12];
        vr4   <= vr3;
      end
      // stage 4 : ROM lookup 2^(-frac)
      if (vld[3]) begin
        rom5  <= rom_q;
        ti5   <= ti4;
        z5    <= z4;
        vr5   <= vr4;
      end
      // stage 5 : 2^(-int) by right shift
      if (vld[4]) begin
        e6    <= z5 ? '0 : (rom5 >> ti5);
        vr6   <= vr5;
      end
      // stage 6 : accumulate denominator and D-wide e * V MACs
      if (vld[5]) begin
        sum_r <= sum_new;
        for (int k = 0; k < D; k++) acc_r[k] <= acc_new[k];
      end
    end
  end

  // e (17-bit, zero-extended) x v (int8) signed products + accumulation
  assign sum_new = (fst[5] ? '0 : sum_r) + SUMW'(e6);
  generate
    for (genvar k = 0; k < D; k++) begin : g_pv
      assign pv[k]      = $signed({1'b0, e6}) * $signed(vr6[k*8 +: 8]);
      assign acc_new[k] = (fst[5] ? '0 : acc_r[k]) + ACCW'(pv[k]);
      assign hand_acc[k*ACCW +: ACCW] = acc_new[k];
    end
  endgenerate

  assign hand_valid = vld[5] && lst[5] && c_ready;
  assign hand_sum   = sum_new;
  assign hand_row   = rw[5];
  assign busy       = (state != S_IDLE) || (vld != '0);

endmodule
