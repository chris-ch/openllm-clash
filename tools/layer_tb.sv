// Runs the generated layer on the real weights written by python/layer_vectors.py and compares the hidden state,
// K, V and their scales with the Python model.
`timescale 1ns / 1ps
module layer_tb;
  `include "settings.svh"
  localparam LATENCY = 100;  // cycles from a burst to its first beat

  reg clk = 0, rst = 1;
  always #2 clk = ~clk;

  reg  [18:0]  start = 0;
  reg  [137:0] hidden_write = 0;
  reg  [8:0]   hidden_place = 0;
  wire         busy, taken;
  wire [127:0] hidden;
  wire [33:0]  burst;
  wire [602:0] write;
  reg  [512:0] incoming = 0;
  reg          written = 1;

  layer dut (.clk(clk), .rst(rst), .en(1'b1), .start(start), .hidden_write(hidden_write),
             .hidden_place(hidden_place), .burst_accepted(1'b1), .incoming(incoming), .write_accepted(1'b1),
             .written(written), .busy(busy), .hidden(hidden), .burst(burst), .taken(taken), .write(write));

  reg [511:0] weights [0:LAYER_BEATS-1];
  reg [511:0] other [int unsigned];
  reg [31:0]  x [0:2047];
  reg [31:0]  expected [0:2047];

  function automatic [511:0] read(int unsigned at);
    if (at >= LAYER_AT && at < LAYER_AT + LAYER_BEATS) return weights[at - LAYER_AT];
    if (other.exists(at)) return other[at];
    $display("ERROR: read of empty address %h", at);
    return 'x;
  endfunction

  // Bursts wait for the latency, then deliver one beat per cycle.
  int unsigned queue_at [$], queue_left [$];
  longint      queue_time [$], cycle = 0, first = 0, beats = 0;
  always @(posedge clk) begin
    cycle <= cycle + 1;
    if (burst[33]) begin
      queue_at.push_back(burst[32:7]);
      queue_left.push_back(burst[6:0]);
      queue_time.push_back(cycle + LATENCY);
    end
    if (taken) beats <= beats + 1;
    if (taken || !incoming[512]) begin
      if (queue_at.size() > 0 && queue_time[0] <= cycle) begin
        incoming <= {1'b1, read(queue_at[0])};
        queue_at[0] = queue_at[0] + 1;
        queue_left[0] = queue_left[0] - 1;
        if (queue_left[0] == 0) begin
          void'(queue_at.pop_front()); void'(queue_left.pop_front()); void'(queue_time.pop_front());
        end
      end else incoming <= 0;
    end
    if (write[602]) begin : store
      automatic reg [511:0] old = other.exists(write[601:576]) ? other[write[601:576]] : 0;
      for (int i = 0; i < 64; i++) if (write[512 + i]) old[8 * i +: 8] = write[8 * i +: 8];
      other[write[601:576]] = old;
    end
  end

  task automatic load(string name);
    int f, n; int unsigned at; reg [511:0] data;
    f = $fopen(name, "r");
    while ($fscanf(f, "%h %h", at, data) == 2) other[at] = data;
    $fclose(f);
  endtask

  initial begin
    int wrong, right_cache, wrong_cache, f; int unsigned at; reg [511:0] data;
    $readmemh("layer.hex", weights);
    $readmemh("input.hex", x);
    $readmemh("expected.hex", expected);
    load("other.hex");
    repeat (5) @(posedge clk);
    #1 rst = 0;
    for (int i = 0; i < 512; i++) begin
      hidden_write = {1'b1, i[8:0], x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]};
      @(posedge clk); #1;
    end
    hidden_write = 0;
    start = {1'b1, 5'(LAYER), 13'(POSITION)};
    @(posedge clk); #1 start = 0;
    first = cycle;
    @(posedge clk); #1;
    while (busy) begin @(posedge clk); #1; if (cycle - first > 2000000) begin $display("ERROR: no end"); $finish; end end
    $display("RESULT %0d cycles, %0d beats read", cycle - first, beats);
    wrong = 0;
    for (int i = 0; i < 512; i++) begin
      hidden_place = i;
      repeat (3) @(posedge clk); #1;
      for (int j = 0; j < 4; j++)
        if (hidden[127 - 32 * j -: 32] !== expected[4 * i + j]) wrong++;
    end
    right_cache = 0;
    wrong_cache = 0;
    f = $fopen("written.hex", "r");
    while ($fscanf(f, "%h %h", at, data) == 2)
      if (other.exists(at) && other[at] === data) right_cache++; else wrong_cache++;
    $fclose(f);
    $display("RESULT hidden state: %0d of 2048 wrong; K, V and scales: %0d beats right, %0d wrong", wrong, right_cache, wrong_cache);
    $finish;
  end
endmodule
