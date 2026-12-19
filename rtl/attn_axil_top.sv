// -----------------------------------------------------------------------------
// attn_axil_top.sv  --  ATTN-X accelerator with an AXI4-Lite slave interface
//
// Memory map (byte addresses, 32-bit accesses only):
//
//   0x0_0000  CTRL         [0] START (write 1, self-clearing)  [1] CAUSAL (rw)
//   0x0_0004  STATUS       [0] BUSY (ro)  [1] DONE (sticky, write 1 to clear)
//                          [4:2] stage A/B/C busy (ro, debug)
//   0x0_0008  SEQ_LEN      [15:0] rows/keys, 1..NMAX
//   0x0_000C  SCALE_MUL    [15:0] softmax scale mantissa
//   0x0_0010  SCALE_SHIFT  [5:0]  softmax scale shift
//   0x0_0014  IRQ_EN       [0]    raise irq when DONE is set
//   0x0_0018  CYCLES       (ro)   cycles taken by the last run
//   0x0_001C  HWCFG        (ro)   [15:0] D   [31:16] NMAX
//   0x0_0020  VERSION      (ro)   0x4154_0100  ("AT" v1.0)
//   0x0_4000  Q window     (wo)   row-major int8, 4 per word, D/4 words per row
//   0x0_8000  K window     (wo)
//   0x0_C000  V window     (wo)
//   0x1_0000  O window     (ro)
//
// Operand windows must only be written while BUSY = 0.  Unmapped / illegal
// accesses complete with OKAY and read as zero (simple, deterministic).
// -----------------------------------------------------------------------------
module attn_axil_top #(
  parameter int D    = 32,
  parameter int NMAX = 64,
  localparam int AXI_AW = 17,
  localparam int NW   = $clog2(NMAX),
  localparam int LW   = $clog2(NMAX + 1),
  localparam int WPR  = D / 4,
  localparam int WW   = (WPR > 1) ? $clog2(WPR) : 1,
  localparam int OAW  = $clog2(NMAX * WPR)
) (
  input  logic              aclk,
  input  logic              aresetn,
  // write address
  input  logic [AXI_AW-1:0] s_axil_awaddr,
  input  logic              s_axil_awvalid,
  output logic              s_axil_awready,
  // write data
  input  logic [31:0]       s_axil_wdata,
  input  logic [3:0]        s_axil_wstrb,
  input  logic              s_axil_wvalid,
  output logic              s_axil_wready,
  // write response
  output logic [1:0]        s_axil_bresp,
  output logic              s_axil_bvalid,
  input  logic              s_axil_bready,
  // read address
  input  logic [AXI_AW-1:0] s_axil_araddr,
  input  logic              s_axil_arvalid,
  output logic              s_axil_arready,
  // read data
  output logic [31:0]       s_axil_rdata,
  output logic [1:0]        s_axil_rresp,
  output logic              s_axil_rvalid,
  input  logic              s_axil_rready,
  // interrupt
  output logic              irq
);
  // ------------------------------------------------------------- registers
  logic              causal_r, done_r, irq_en_r;
  logic [15:0]       seq_len_r, scale_mul_r;
  logic [5:0]        scale_shift_r;
  logic              start_p;
  logic              core_busy, core_done;
  logic [31:0]       core_cycles;
  logic [2:0]        stage_busy;

  // ------------------------------------------------------------- write path
  // AW and W are accepted independently and the write is performed once
  // both have arrived (AXI4-Lite allows either order).
  /* verilator lint_off UNUSEDSIGNAL */   // addr[1:0] unused (word access)
  logic              aw_hold, w_hold;
  logic [AXI_AW-1:0] aw_addr;
  logic [31:0]       w_data;
  logic [3:0]        w_strb;

  assign s_axil_awready = !aw_hold && !s_axil_bvalid;
  assign s_axil_wready  = !w_hold  && !s_axil_bvalid;
  assign s_axil_bresp   = 2'b00;

  wire              aw_fire = s_axil_awvalid && s_axil_awready;
  wire              w_fire  = s_axil_wvalid  && s_axil_wready;
  wire [AXI_AW-1:0] wr_addr = aw_hold ? aw_addr : s_axil_awaddr;
  wire [31:0]       wr_data = w_hold  ? w_data  : s_axil_wdata;
  wire [3:0]        wr_strb = w_hold  ? w_strb  : s_axil_wstrb;
  wire              wr_go   = (aw_hold || aw_fire) && (w_hold || w_fire);
  /* verilator lint_on UNUSEDSIGNAL */

  // operand window decode:  addr[16:14] = region, addr[13:2] = word index
  wire [2:0]  wr_region = wr_addr[16:14];
  wire [11:0] wr_word   = wr_addr[13:2];
  wire        wr_in_rng = (wr_word < 12'(NMAX * WPR));
  wire        op_ok     = wr_go && wr_in_rng && (wr_strb == 4'hF) && !core_busy;

  logic q_we, k_we, v_we;
  assign q_we = op_ok && (wr_region == 3'd1);
  assign k_we = op_ok && (wr_region == 3'd2);
  assign v_we = op_ok && (wr_region == 3'd3);

  wire [NW-1:0] op_wrow  = NW'(wr_word >> WW);
  wire [WW-1:0] op_wword = WW'(wr_word);

  always_ff @(posedge aclk or negedge aresetn) begin
    if (!aresetn) begin
      aw_hold <= 1'b0; w_hold <= 1'b0; aw_addr <= '0; w_data <= '0; w_strb <= '0;
      s_axil_bvalid <= 1'b0;
      causal_r <= 1'b0; done_r <= 1'b0; irq_en_r <= 1'b0;
      seq_len_r <= 16'(NMAX); scale_mul_r <= 16'h0100; scale_shift_r <= 6'd0;
      start_p <= 1'b0;
    end else begin
      start_p <= 1'b0;
      if (core_done) done_r <= 1'b1;
      if (s_axil_bvalid && s_axil_bready) s_axil_bvalid <= 1'b0;

      if (wr_go) begin
        aw_hold <= 1'b0;
        w_hold  <= 1'b0;
        s_axil_bvalid <= 1'b1;
        if (wr_region == 3'd0) begin
          case (wr_addr[7:2])
            6'h00: begin
              causal_r <= wr_data[1];
              if (wr_data[0] && !core_busy) begin
                start_p <= 1'b1;
                done_r  <= 1'b0;
              end
            end
            6'h01: if (wr_data[1]) done_r <= 1'b0;   // W1C
            6'h02: seq_len_r     <= wr_data[15:0];
            6'h03: scale_mul_r   <= wr_data[15:0];
            6'h04: scale_shift_r <= wr_data[5:0];
            6'h05: irq_en_r      <= wr_data[0];
            default: ;
          endcase
        end
      end else begin
        if (aw_fire) begin aw_hold <= 1'b1; aw_addr <= s_axil_awaddr; end
        if (w_fire)  begin w_hold  <= 1'b1; w_data <= s_axil_wdata; w_strb <= s_axil_wstrb; end
      end
    end
  end

  // ------------------------------------------------------------- read path
  // One outstanding read.  The output SRAM has a 1-cycle read latency, so
  // a read goes AR -> (wait 1) -> R.
  logic              rd_pend;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [AXI_AW-1:0] rd_addr;
  /* verilator lint_on UNUSEDSIGNAL */
  logic              o_re;
  logic [OAW-1:0]    o_raddr;
  logic [31:0]       o_rdata;

  assign s_axil_arready = !rd_pend && !s_axil_rvalid;
  assign s_axil_rresp   = 2'b00;
  wire   ar_fire        = s_axil_arvalid && s_axil_arready;

  assign o_re    = ar_fire;
  assign o_raddr = OAW'(s_axil_araddr[13:2]);

  function automatic logic [31:0] csr_read(input logic [5:0] idx);
    case (idx)
      6'h00: csr_read = {30'b0, causal_r, 1'b0};
      6'h01: csr_read = {27'b0, stage_busy, done_r, core_busy};
      6'h02: csr_read = {16'b0, seq_len_r};
      6'h03: csr_read = {16'b0, scale_mul_r};
      6'h04: csr_read = {26'b0, scale_shift_r};
      6'h05: csr_read = {31'b0, irq_en_r};
      6'h06: csr_read = core_cycles;
      6'h07: csr_read = {16'(NMAX), 16'(D)};
      6'h08: csr_read = 32'h4154_0100;
      default: csr_read = 32'h0;
    endcase
  endfunction

  always_ff @(posedge aclk or negedge aresetn) begin
    if (!aresetn) begin
      rd_pend <= 1'b0; rd_addr <= '0; s_axil_rvalid <= 1'b0; s_axil_rdata <= '0;
    end else begin
      if (s_axil_rvalid && s_axil_rready) s_axil_rvalid <= 1'b0;
      if (ar_fire) begin
        rd_pend <= 1'b1;
        rd_addr <= s_axil_araddr;
      end else if (rd_pend) begin
        rd_pend       <= 1'b0;
        s_axil_rvalid <= 1'b1;
        if (rd_addr[16:14] == 3'd0)
          s_axil_rdata <= csr_read(rd_addr[7:2]);
        else if (rd_addr[16:14] == 3'd4 && rd_addr[13:2] < 12'(NMAX * WPR))
          s_axil_rdata <= o_rdata;
        else
          s_axil_rdata <= 32'h0;
      end
    end
  end

  // ------------------------------------------------------------- core
  attn_core #(.D(D), .NMAX(NMAX)) u_core (
    .clk        (aclk),
    .rst_n      (aresetn),
    .start      (start_p),
    .seq_len    ((seq_len_r > 16'(NMAX)) ? LW'(NMAX) : LW'(seq_len_r)),
    .causal     (causal_r),
    .scale_mul  (scale_mul_r),
    .scale_shift(scale_shift_r),
    .busy       (core_busy),
    .done       (core_done),
    .cycles     (core_cycles),
    .stage_busy (stage_busy),
    .q_we, .k_we, .v_we,
    .op_wrow, .op_wword,
    .op_wdata   (wr_data),
    .o_re, .o_raddr, .o_rdata
  );

  assign irq = done_r && irq_en_r;

endmodule
