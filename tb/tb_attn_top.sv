// -----------------------------------------------------------------------------
// tb_attn_top.sv -- System-level testbench for attn_axil_top
//
// * Acts as an AXI4-Lite master (with randomised AW/W ordering and
//   random valid/ready back-pressure) -- i.e. it drives the DUT exactly the
//   way a CPU driver would.
// * For each test vector set produced by model/gen_vectors.py it
//     1. programs SEQ_LEN / SCALE / CAUSAL,
//     2. loads Q, K, V through the operand windows,
//     3. starts the engine and waits for completion (polling STATUS.DONE or
//        the interrupt, alternating between tests),
//     4. reads O back and compares it word-by-word against the bit-exact
//        golden model.
// * Tests run back-to-back without reset, which also checks that no state
//   leaks from one head to the next.
//
// Plusargs:  +VEC=<dir>  +RESULTS=<file>  +VCD=<file>  +SEED=<n>
// -----------------------------------------------------------------------------
`timescale 1ns/1ps

module tb_attn_top;
  parameter int D    = 32;
  parameter int NMAX = 64;
  localparam int WPR = D / 4;
  localparam int MAXW = NMAX * WPR;

  localparam logic [16:0] A_CTRL = 17'h0_0000, A_STATUS = 17'h0_0004,
                          A_SEQ  = 17'h0_0008, A_MUL    = 17'h0_000C,
                          A_SHIFT= 17'h0_0010, A_IRQEN  = 17'h0_0014,
                          A_CYC  = 17'h0_0018, A_HWCFG  = 17'h0_001C,
                          A_VER  = 17'h0_0020,
                          A_Q    = 17'h0_4000, A_K      = 17'h0_8000,
                          A_V    = 17'h0_C000, A_O      = 17'h1_0000;

  logic clk = 0, rst_n = 0;
  always #2.5 clk = ~clk;                       // 200 MHz

  // AXI4-Lite signals
  logic [16:0] awaddr;  logic awvalid, awready;
  logic [31:0] wdata;   logic [3:0] wstrb; logic wvalid, wready;
  logic [1:0]  bresp;   logic bvalid, bready;
  logic [16:0] araddr;  logic arvalid, arready;
  logic [31:0] rdata;   logic [1:0] rresp; logic rvalid, rready;
  logic irq;

  attn_axil_top #(.D(D), .NMAX(NMAX)) dut (
    .aclk(clk), .aresetn(rst_n),
    .s_axil_awaddr(awaddr), .s_axil_awvalid(awvalid), .s_axil_awready(awready),
    .s_axil_wdata(wdata), .s_axil_wstrb(wstrb), .s_axil_wvalid(wvalid), .s_axil_wready(wready),
    .s_axil_bresp(bresp), .s_axil_bvalid(bvalid), .s_axil_bready(bready),
    .s_axil_araddr(araddr), .s_axil_arvalid(arvalid), .s_axil_arready(arready),
    .s_axil_rdata(rdata), .s_axil_rresp(rresp), .s_axil_rvalid(rvalid), .s_axil_rready(rready),
    .irq(irq)
  );

  int seed = 1;

  // ------------------------------------------------------------------ AXI BFM
  task automatic axi_write(input logic [16:0] addr, input logic [31:0] data);
    int order, dly;
    bit aw_done, w_done;
    order = $urandom(seed) % 3;               // 0: AW first, 1: W first, 2: together
    seed  = seed + 1;
    aw_done = 0; w_done = 0;
    @(negedge clk);
    if (order != 1) begin awaddr = addr; awvalid = 1; end
    if (order != 0) begin wdata  = data; wstrb = 4'hF; wvalid = 1; end
    while (!(aw_done && w_done)) begin
      @(posedge clk);
      if (awvalid && awready) aw_done = 1;
      if (wvalid  && wready)  w_done  = 1;
      @(negedge clk);
      if (aw_done) awvalid = 0;
      if (w_done)  wvalid  = 0;
      if (!aw_done && !awvalid) begin awaddr = addr; awvalid = 1; end
      if (!w_done  && !wvalid)  begin wdata  = data; wstrb = 4'hF; wvalid = 1; end
    end
    dly = $urandom(seed) % 3; seed = seed + 1;
    repeat (dly) @(negedge clk);                // random B-channel back-pressure
    bready = 1;
    do @(posedge clk); while (!bvalid);
    @(negedge clk); bready = 0;
    if (bresp != 2'b00) $error("BRESP error @%h", addr);
  endtask

  task automatic axi_read(input logic [16:0] addr, output logic [31:0] data);
    int dly;
    @(negedge clk);
    araddr = addr; arvalid = 1;
    do @(posedge clk); while (!arready);
    @(negedge clk); arvalid = 0;
    dly = $urandom(seed) % 3; seed = seed + 1;
    repeat (dly) @(negedge clk);
    rready = 1;
    do @(posedge clk); while (!rvalid);
    data = rdata;
    @(negedge clk); rready = 0;
  endtask

  // ------------------------------------------------------------------ vectors
  logic [31:0] cfg  [0:3];
  logic [31:0] qv   [0:MAXW-1];
  logic [31:0] kv   [0:MAXW-1];
  logic [31:0] vv   [0:MAXW-1];
  logic [31:0] ov   [0:MAXW-1];
  logic [31:0] man  [0:0];

  string vec_dir, res_file, vcd_file, pre;
  int fd, ntests, total_err, failed;
  logic [31:0] rd;
  longint sim_cycles = 0;
  always @(posedge clk) sim_cycles++;

  initial begin
    awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
    awaddr = 0; wdata = 0; wstrb = 0; araddr = 0;
    if (!$value$plusargs("VEC=%s", vec_dir))       vec_dir  = "vectors";
    if (!$value$plusargs("RESULTS=%s", res_file))  res_file = "results.csv";
    if (!$value$plusargs("SEED=%d", seed))         seed     = 1;
    if ($value$plusargs("VCD=%s", vcd_file)) begin
      $dumpfile(vcd_file);
      $dumpvars(0, tb_attn_top);
    end

    $readmemh({vec_dir, "/manifest.hex"}, man);
    ntests = man[0];
    fd = $fopen(res_file, "w");
    $fwrite(fd, "id,seq_len,causal,scale_mul,scale_shift,cycles,word_errors,status\n");

    repeat (5) @(posedge clk);
    rst_n = 1;
    repeat (2) @(posedge clk);

    // identification registers
    axi_read(A_VER, rd);
    if (rd !== 32'h4154_0100) $error("VERSION mismatch: %h", rd);
    axi_read(A_HWCFG, rd);
    if (rd !== {16'(NMAX), 16'(D)}) $error("HWCFG mismatch: %h", rd);
    $display("[TB] ATTN-X  D=%0d NMAX=%0d  VERSION ok, %0d tests from %s", D, NMAX, ntests, vec_dir);

    total_err = 0; failed = 0;
    for (int t = 0; t < ntests; t++) begin
      int n, words, err, use_irq;
      logic [31:0] cyc;
      pre = $sformatf("%s/t%03d", vec_dir, t);
      $readmemh({pre, "_cfg.hex"}, cfg);
      n = cfg[0];
      words = n * WPR;
      $readmemh({pre, "_q.hex"}, qv, 0, words - 1);
      $readmemh({pre, "_k.hex"}, kv, 0, words - 1);
      $readmemh({pre, "_v.hex"}, vv, 0, words - 1);
      $readmemh({pre, "_o.hex"}, ov, 0, words - 1);

      // configure
      use_irq = t % 2;
      axi_write(A_SEQ,   cfg[0]);
      axi_write(A_MUL,   cfg[2]);
      axi_write(A_SHIFT, cfg[3]);
      axi_write(A_IRQEN, use_irq);
      for (int w = 0; w < words; w++) begin
        axi_write(A_Q + 17'(4*w), qv[w]);
        axi_write(A_K + 17'(4*w), kv[w]);
        axi_write(A_V + 17'(4*w), vv[w]);
      end
      // go
      axi_write(A_CTRL, {30'b0, cfg[1][0], 1'b1});
      if (use_irq) begin
        fork : wait_irq
          begin wait (irq === 1'b1); end
          begin repeat (200000) @(posedge clk); $error("timeout (irq) test %0d", t); end
        join_any
        disable wait_irq;
      end else begin
        int polls;
        polls = 0;
        do begin
          axi_read(A_STATUS, rd);
          polls++;
        end while (!rd[1] && polls < 20000);
        if (!rd[1]) $error("timeout (poll) test %0d", t);
      end
      axi_read(A_STATUS, rd);
      if (rd[0]) $error("BUSY still set after DONE, test %0d", t);
      axi_write(A_STATUS, 32'h2);                 // clear DONE (W1C)
      axi_read(A_STATUS, rd);
      if (rd[1]) $error("DONE not cleared, test %0d", t);
      if (irq)   $error("IRQ not cleared, test %0d", t);
      axi_read(A_CYC, cyc);

      // check results
      err = 0;
      for (int w = 0; w < words; w++) begin
        axi_read(A_O + 17'(4*w), rd);
        if (rd !== ov[w]) begin
          if (err < 5)
            $display("  [t%0d] MISMATCH row %0d word %0d: got %h exp %h", t, w / WPR, w % WPR, rd, ov[w]);
          err++;
        end
      end
      total_err += err;
      if (err) failed++;
      $display("[TB] test %3d  N=%3d causal=%0d  cycles=%6d  %s", t, n, cfg[1][0], cyc,
               err ? "FAIL" : "PASS");
      $fwrite(fd, "%0d,%0d,%0d,%0d,%0d,%0d,%0d,%s\n", t, n, cfg[1][0], cfg[2], cfg[3], cyc, err,
              err ? "FAIL" : "PASS");
    end

    // zero-length run must complete immediately and harmlessly
    axi_write(A_SEQ, 0);
    axi_write(A_CTRL, 32'h1);
    repeat (4) @(posedge clk);
    axi_read(A_STATUS, rd);
    if (!rd[1] || rd[0]) begin $error("zero-length run did not complete"); failed++; end

    $fclose(fd);
    if (failed == 0)
      $display("[TB] *** ALL %0d TESTS PASSED (0 bit errors, %0d sim cycles) ***", ntests, sim_cycles);
    else
      $display("[TB] *** %0d TESTS FAILED, %0d word errors ***", failed, total_err);
    $finish;
  end

  // global watchdog
  initial begin
    #500ms;
    $display("[TB] global timeout");
    $finish;
  end
endmodule
