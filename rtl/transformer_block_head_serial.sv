`include "fixed_params.vh"

// One pre-norm encoder block with token-serial compute units and a head-serial attention
// engine:
//   x   = x + Attention(LayerNorm1(x))
//   out = x + FC2(GELU(FC1(LayerNorm2(x))))
//
// The block holds one image at a time and steps through a state machine. A single shared
// pool of 20,480 composable 16-bit / 4x8-bit multiplier bricks (81,920 signed 9x9 units,
// fewer than the 21,056 16-bit-equivalent multipliers of dedicated per-layer arrays) is
// time-multiplexed across Q/K/V, Q*K^T, P*V, FC1 and FC2; cheap element-wise steps take a
// single cycle for the whole matrix:
//
//   state  computes                                                 cycles (16b / INT8)
//   IDLE   accept the image (x, head mask)                          1 / 1
//   LN1    LayerNorm1                                               1 / 1
//   H1     Q_h, K_h, V_h: the 16 channels of head h        |        9 / 2
//   H2     S_h = Q_h * K_h^T / sqrt(16)                    |        13 / 2
//   H3     subtract the row maximum                         |  per   1 / 1
//   H4     exp lookup and row sum                           |  kept  1 / 1
//   H5     divide -> probabilities P_h                      |  head  1 / 1
//   H6     context_h = P_h * V_h,                          |        2 / 2
//          written to context channels 16h .. 16h+15        |
//   RES1   residual 1: x + context                                  1 / 1
//   LN2    LayerNorm2                                               1 / 1
//   FC1    FC1 (64 -> 128)                                          25 / 5
//   GELU   GELU                                                     1 / 1
//   FC2    FC2 (128 -> 64)                                          25 / 5
//   RES2   residual 2                                               1 / 1
//   DONE   hold y until the next stage takes it                     1 (or more, while
//                                                                     the next stage is busy)
//
// Head pruning: H1 .. H6 run only for the heads head_mask keeps, in increasing order. A
// pruned head is never visited: none of its projections, scores, softmax or context is
// computed, it costs no cycles, and its 16 context channels stay zero. A block whose heads
// are all pruned goes from LN1 straight to RES1.
//
// Occupancy per image (cycles from accepting one image to accepting the next, when the next
// stage is ready):
//   16-bit build: 57 + 27 x kept_heads
//   INT8 build:   17 +  9 x kept_heads
//   ATT_INT8 build (INT8 plus 8-bit attention products): 17 + 7 x kept_heads
//   HEAD_OVERLAP (with ATT_INT8):                          20 + 4 x kept_heads
//
// HEAD_OVERLAP: the softmax steps H3, H4, H5 have their own logic and registers, so they
// can work on one head while the pool works on another. State S_ATT replaces H1 .. H6 and
// runs a fixed schedule with one pool operation per cycle; head n (n-th kept head) uses
//   H1 at 4n, 4n+1   H2 at 4n+2   H3 at 4n+3   H4 at 4n+4   H5 at 4n+5
//   H6 at 4n+7 (4n+6 for the last head)
// so the pool is busy in every cycle of the steady state. V is double-buffered (H1 of head
// n+1 writes V before H6 of head n reads it); Q, K, scores and probabilities are not. The
// arithmetic is unchanged: only the order of the steps differs.
//
// ATT_INT8 (with LINEAR_INT8): Q_h, K_h, V_h are rounded to int8 by per-head shifts and the
// probabilities to 8 bit (0 .. 128), so each product of H2 and H6 takes one 9 x 9 multiplier
// instead of four and both states process all T rows in one cycle (H2 2 -> 1, H6 2 -> 1).
// The scales are powers of two, so no multiplier is added anywhere (vit_fixed.attention_int8).
//
// LIN_SHIFT (with LINEAR_INT8): the scales of the INT8 linear layers are powers of two too
// (vit_fixed.pow2_scales), so the int8 input converters and the output rescalers are shifters.
//
// Handshake: an image is accepted when in_valid && in_ready (in_ready is high only in IDLE)
// and passed on when out_valid && out_ready. head_mask is sampled when the image is
// accepted, so changing it never affects an image that is already in the block.
//
// There is no output projection after attention: the concatenated head outputs are added
// to the residual directly.
module transformer_block_head_serial (
    input  logic clk,
    input  logic rst,

    input  logic                         in_valid,
    output logic                         in_ready,
    input  logic [15:0]                  in_image_id,
    input  logic signed [`MAT_T_D_W-1:0] x_flat,

    // 16-bit weights and biases (biases and LayerNorm parameters are used in both builds).
    input  signed [`VEC_D_W-1:0]   n1w_flat,
    input  signed [`VEC_D_W-1:0]   n1b_flat,
    input  signed [`W_D_D_W-1:0]   wq_flat,
    input  signed [`VEC_D_W-1:0]   bq_flat,
    input  signed [`W_D_D_W-1:0]   wk_flat,
    input  signed [`VEC_D_W-1:0]   bk_flat,
    input  signed [`W_D_D_W-1:0]   wv_flat,
    input  signed [`VEC_D_W-1:0]   bv_flat,
    input  signed [`VEC_D_W-1:0]   n2w_flat,
    input  signed [`VEC_D_W-1:0]   n2b_flat,
    input  signed [`W_DFF_D_W-1:0] fc1_w_flat,
    input  signed [`VEC_DFF_W-1:0] fc1_b_flat,
    input  signed [`W_D_DFF_W-1:0] fc2_w_flat,
    input  signed [`VEC_D_W-1:0]   fc2_b_flat,

    // INT8 parameters of the linear layers (used only in the LINEAR_INT8 build).
    input  signed [`W8_D_D_W-1:0]   wq8_flat,
    input  signed [`W8_D_D_W-1:0]   wk8_flat,
    input  signed [`W8_D_D_W-1:0]   wv8_flat,
    input  signed [`W8_DFF_D_W-1:0] fc1_w8_flat,
    input  signed [`W8_D_DFF_W-1:0] fc2_w8_flat,
    input  logic [31:0]             xm_q, xm_k, xm_v, xm_fc1, xm_fc2,
    input  logic [`MULT_D_W-1:0]    ym_q_flat, ym_k_flat, ym_v_flat, ym_fc2_flat,
    input  logic [`MULT_DFF_W-1:0]  ym_fc1_flat,

    // Shifts of the INT8 attention operands (used only in the ATT_INT8 build).
    input  logic [`ATT8_W-1:0]      att8_flat,

    input  logic [`HEADS-1:0]      head_mask,

    output logic                         out_valid,
    input  logic                         out_ready,
    output logic [15:0]                  out_image_id,
    output logic signed [`MAT_T_D_W-1:0] y_flat,

    // High while an image is in the block.
    output logic                         busy
);

    // Bus widths for one head: Q_h and K_h at full 64-bit accumulator precision, scores
    // 32 bit, softmax intermediates 16 bit, row sums 32 bit.
    localparam int HQ_W   = `T * `HEAD_DIM * 64;
    localparam int HV_W   = `T * `HEAD_DIM * `WIDTH;
    localparam int HS_W   = `T * `T * `SCORE_WIDTH;
    localparam int HA_W   = `T * `T * `WIDTH;
    localparam int HSUM_W = `T * 32;
    // A head index, plus the value HEADS meaning "no further head".
    localparam int HIDX_W = $clog2(`HEADS + 1);
    // Shared composable multiplier pool: 20,480 16-bit-equivalent bricks = 81,920 signed
    // 9x9 multipliers (< 21,056 16-bit-equivalent multipliers in the unshared baseline).
    localparam int N_BRICKS = 20480;
    localparam int N_MUL9   = 4 * N_BRICKS;
`ifdef LINEAR_INT8
    localparam int H1_ROWS  = 25;
`ifdef ATT_INT8
    localparam int H2_ROWS  = `T;
    localparam int H6_ROWS  = `T;
`else
    localparam int H2_ROWS  = 25;
    localparam int H6_ROWS  = 25;
`endif
    localparam int FC1_ROWS = 10;
    localparam int FC2_ROWS = 10;
`else
    localparam int H1_ROWS  = 6;
    localparam int H2_ROWS  = 4;
    localparam int H6_ROWS  = 25;
    localparam int FC1_ROWS = 2;
    localparam int FC2_ROWS = 2;
`endif

    `include "fixed_math.vh"
    `include "exp_lut.vh"

    typedef enum logic [3:0] {
        S_IDLE, S_LN1,
        S_H1_QKV, S_H2_SCORE, S_H3_CENTER, S_H4_EXP, S_H5_PROB, S_H6_PV,
        S_RES1, S_LN2, S_FC1, S_GELU, S_FC2, S_RES2, S_DONE,
        S_ATT                           // HEAD_OVERLAP: H1 .. H6 of all kept heads
    } state_t;

    // Lowest kept head with index >= first, or HEADS when there is none.
    function automatic logic [HIDX_W-1:0] next_kept_head(input logic [`HEADS-1:0] mask,
                                                         input int first);
        next_kept_head = HIDX_W'(`HEADS);
        for (int h = `HEADS - 1; h >= first; h = h - 1)
            if (mask[h])
                next_kept_head = HIDX_W'(h);
    endfunction

    state_t state;
    logic [6:0] tok;                    // first token row of the current cycle
    logic [HIDX_W-1:0] h_cur;           // head processed by H1 .. H6
    logic [HIDX_W-1:0] first_head;      // first kept head of the image in the block
    logic [HIDX_W-1:0] next_head;       // kept head after h_cur
    logic [`HEADS-1:0] mask_r;          // head_mask of the image in the block
    logic [15:0] image_id_r;

    logic signed [`MAT_T_D_W-1:0] x_r;      // block input, also residual-1 operand
    logic signed [`MAT_T_D_W-1:0] norm1_r;
    logic signed [HQ_W-1:0]       q_h_r, k_h_r;
    logic signed [HV_W-1:0]       v_h_r;
    logic signed [HV_W-1:0]       v_h_r2;   // HEAD_OVERLAP: second V buffer
    logic signed [HS_W-1:0]       score_h_r;
    logic signed [HA_W-1:0]       centered_h_r;
    logic signed [HA_W-1:0]       exp_h_r;
    logic [HSUM_W-1:0]            sum_exp_h_r;
    logic signed [HA_W-1:0]       prob_h_r;
    logic signed [`MAT_T_D_W-1:0] ctx_r;    // context of all heads; pruned heads stay 0
    logic signed [`MAT_T_D_W-1:0] att_out_r;
    logic signed [`MAT_T_D_W-1:0] norm2_r;
    logic signed [`MAT_T_DFF_W-1:0] fc1_r;
    logic signed [`MAT_T_DFF_W-1:0] gelu_r;
    logic signed [`MAT_T_D_W-1:0] fc2_r;
    logic signed [`MAT_T_D_W-1:0] y_r;

    logic signed [`MAT_T_D_W-1:0] norm1_comb;
    logic signed [`T*`SCORE_WIDTH-1:0] score_rows_comb [0:H2_ROWS-1];
    logic signed [HA_W-1:0]       centered_h_comb;
    logic signed [HA_W-1:0]       exp_h_comb;
    logic [HSUM_W-1:0]            sum_exp_h_comb;
    logic signed [HA_W-1:0]       prob_h_comb;
    logic signed [`HEAD_DIM*`WIDTH-1:0] ctx_rows_comb [0:H6_ROWS-1];
    logic signed [`MAT_T_D_W-1:0] att_out_comb;
    logic signed [`MAT_T_D_W-1:0] norm2_comb;
    logic signed [`MAT_T_DFF_W-1:0] gelu_comb;
    logic signed [`MAT_T_D_W-1:0] y_comb;

    // ------------------------------------------------------------------ pool operation
    // pstate, ptok, ph: the operation the pool does this cycle, its first token row and its
    // head. They equal state, tok and h_cur, except in S_ATT (HEAD_OVERLAP).
    logic [4:0]        ac;                // cycle inside S_ATT
    state_t            pstate;
    logic [6:0]        ptok;
    logic [HIDX_W-1:0] ph;
    logic              vw, vsel;          // V buffer written by H1, read by H6
    logic              en3, en4, en5, att_last;
    logic [HIDX_W-1:0] kid [0:`HEADS-1];  // kept heads in increasing order
    int                hk;                // number of kept heads
    always_comb begin
        hk = 0;
        for (int i = 0; i < `HEADS; i = i + 1)
            kid[i] = HIDX_W'(`HEADS);
        for (int h = 0; h < `HEADS; h = h + 1)
            if (mask_r[h]) begin
                kid[hk] = HIDX_W'(h);
                hk = hk + 1;
            end
        pstate = state; ptok = tok; ph = h_cur;
        vw = 1'b0; vsel = 1'b0; en3 = 1'b0; en4 = 1'b0; en5 = 1'b0; att_last = 1'b0;
`ifdef HEAD_OVERLAP
        if (state == S_ATT) begin
            automatic int n, r;
            n = int'(ac) >> 2;
            r = int'(ac) & 3;
            pstate = S_IDLE; ptok = 7'd0; ph = HIDX_W'(`HEADS);
            case (r)
                0, 1: begin
                    if (n < hk) begin                               // H1 of head n
                        pstate = S_H1_QKV;
                        ptok   = (r == 0) ? 7'd0 : 7'(H1_ROWS);
                        ph     = kid[n];
                        vw     = n[0];
                    end
                    if (n >= 1) begin                               // H4 or H5 of head n-1
                        en4 = (r == 0);
                        en5 = (r == 1);
                    end
                end
                2: begin
                    if (n < hk) begin                               // H2 of head n
                        pstate = S_H2_SCORE;
                        ph     = kid[n];
                    end else begin                                  // H6 of the last head
                        pstate   = S_H6_PV;
                        ph       = kid[hk - 1];
                        vsel     = (hk - 1) % 2 == 1;
                        att_last = 1'b1;
                    end
                end
                default: begin
                    if (n < hk)                                     // H3 of head n
                        en3 = 1'b1;
                    if (n >= 1 && n <= hk - 1) begin                // H6 of head n-1
                        pstate = S_H6_PV;
                        ph     = kid[n - 1];
                        vsel   = n[0] == 1'b0;
                    end
                end
            endcase
        end
`endif
    end

`ifdef HEAD_OVERLAP
`ifndef ATT_INT8
    initial $fatal(1, "HEAD_OVERLAP needs ATT_INT8 (and LINEAR_INT8)");
`endif
`endif

    // First of the 64 projection / context channels that belong to the head of the pool
    // operation (h_cur outside S_ATT).
    int base_d;
    assign base_d = (ph < `HEADS) ? int'(ph) * `HEAD_DIM : 0;

    assign first_head = next_kept_head(mask_r, 0);
    assign next_head  = next_kept_head(mask_r, int'(h_cur) + 1);

    assign in_ready     = (state == S_IDLE);
    assign out_valid    = (state == S_DONE);
    assign out_image_id = image_id_r;
    assign y_flat       = y_r;
    assign busy         = (state != S_IDLE);

    // ------------------------------------------------------------------ shared multiplier pool & balanced adder trees
    function automatic logic signed [63:0] unpack_prod16(
        input logic signed [17:0] p0,
        input logic signed [17:0] p1,
        input logic signed [17:0] p2,
        input logic signed [17:0] p3
    );
        logic signed [63:0] s0, s1, s2, s3;
        s0 = $signed({{46{p0[17]}}, p0});
        s1 = $signed({{46{p1[17]}}, p1});
        s2 = $signed({{46{p2[17]}}, p2});
        s3 = $signed({{46{p3[17]}}, p3});
        unpack_prod16 = (s0 <<< 16) + ((s1 + s2) <<< 8) + s3;
    endfunction

    function automatic logic signed [63:0] tree_sum_16(
        input logic signed [63:0] terms [0:`HEAD_DIM-1]
    );
        localparam int N = `HEAD_DIM;
        localparam int L = $clog2(N);
        logic signed [63:0] tree [0:L][0:N-1];
        for (int d = 0; d < N; d = d + 1)
            tree[0][d] = terms[d];
        for (int lvl = 0; lvl < L; lvl = lvl + 1) begin
            for (int d = 0; d < N; d = d + 1)
                tree[lvl + 1][d] = 64'sd0;
            for (int k = 0; k < N / 2; k = k + 1)
                if (2*k + 1 < ((N + (1 << lvl) - 1) >> lvl))
                    tree[lvl + 1][k] = tree[lvl][2*k] + tree[lvl][2*k + 1];
            for (int k = 0; k < (N + 1) / 2; k = k + 1)
                if (2*k == (((N + (1 << lvl) - 1) >> lvl) - 1))
                    tree[lvl + 1][k] = tree[lvl][2*k];
        end
        tree_sum_16 = tree[L][0];
    endfunction

    function automatic logic signed [63:0] tree_sum_50(
        input logic signed [63:0] terms [0:`T-1]
    );
        localparam int N = `T;
        localparam int L = $clog2(N);
        logic signed [63:0] tree [0:L][0:N-1];
        for (int d = 0; d < N; d = d + 1)
            tree[0][d] = terms[d];
        for (int lvl = 0; lvl < L; lvl = lvl + 1) begin
            for (int d = 0; d < N; d = d + 1)
                tree[lvl + 1][d] = 64'sd0;
            for (int k = 0; k < N / 2; k = k + 1)
                if (2*k + 1 < ((N + (1 << lvl) - 1) >> lvl))
                    tree[lvl + 1][k] = tree[lvl][2*k] + tree[lvl][2*k + 1];
            for (int k = 0; k < (N + 1) / 2; k = k + 1)
                if (2*k == (((N + (1 << lvl) - 1) >> lvl) - 1))
                    tree[lvl + 1][k] = tree[lvl][2*k];
        end
        tree_sum_50 = tree[L][0];
    endfunction

    function automatic logic signed [63:0] tree_sum_64(
        input logic signed [63:0] terms [0:`D-1]
    );
        localparam int N = `D;
        localparam int L = $clog2(N);
        logic signed [63:0] tree [0:L][0:N-1];
        for (int d = 0; d < N; d = d + 1)
            tree[0][d] = terms[d];
        for (int lvl = 0; lvl < L; lvl = lvl + 1) begin
            for (int d = 0; d < N; d = d + 1)
                tree[lvl + 1][d] = 64'sd0;
            for (int k = 0; k < N / 2; k = k + 1)
                if (2*k + 1 < ((N + (1 << lvl) - 1) >> lvl))
                    tree[lvl + 1][k] = tree[lvl][2*k] + tree[lvl][2*k + 1];
            for (int k = 0; k < (N + 1) / 2; k = k + 1)
                if (2*k == (((N + (1 << lvl) - 1) >> lvl) - 1))
                    tree[lvl + 1][k] = tree[lvl][2*k];
        end
        tree_sum_64 = tree[L][0];
    endfunction

    function automatic logic signed [63:0] tree_sum_128(
        input logic signed [63:0] terms [0:`DFF-1]
    );
        localparam int N = `DFF;
        localparam int L = $clog2(N);
        logic signed [63:0] tree [0:L][0:N-1];
        for (int d = 0; d < N; d = d + 1)
            tree[0][d] = terms[d];
        for (int lvl = 0; lvl < L; lvl = lvl + 1) begin
            for (int d = 0; d < N; d = d + 1)
                tree[lvl + 1][d] = 64'sd0;
            for (int k = 0; k < N / 2; k = k + 1)
                if (2*k + 1 < ((N + (1 << lvl) - 1) >> lvl))
                    tree[lvl + 1][k] = tree[lvl][2*k] + tree[lvl][2*k + 1];
            for (int k = 0; k < (N + 1) / 2; k = k + 1)
                if (2*k == (((N + (1 << lvl) - 1) >> lvl) - 1))
                    tree[lvl + 1][k] = tree[lvl][2*k];
        end
        tree_sum_128 = tree[L][0];
    endfunction

`ifdef LINEAR_INT8
    // x / 2^s rounded half up for s > 0, x * 2^-s for s <= 0: a shifter, no multiplier.
    function automatic logic signed [63:0] shift_round(input logic signed [63:0] x, input int s);
        if (s > 0)
            shift_round = (x + (64'sd1 <<< (s - 1))) >>> s;
        else
            shift_round = x <<< (-s);
    endfunction

    function automatic logic signed [7:0] quantize_int8(
        input logic signed [`WIDTH-1:0] x_val,
        input logic [31:0]              x_mult_val
    );
        logic signed [63:0] xv, xm, t;
        xv = $signed(x_val);
`ifdef LIN_SHIFT
        xm = 64'sd0;                                            // x_mult_val is the exponent
        t  = shift_round(xv, `QSHIFT - int'(x_mult_val[4:0]));
`else
        xm = $signed({32'd0, x_mult_val});
        t  = (xv * xm + (64'sd1 <<< (`QSHIFT - 1))) >>> `QSHIFT;
`endif
        if (t > 64'sd127)
            t = 64'sd127;
        else if (t < -64'sd127)
            t = -64'sd127;
        quantize_int8 = t[7:0];
    endfunction

    function automatic logic signed [`WIDTH-1:0] rescale_int8(
        input logic signed [63:0]       acc,
        input logic [31:0]              y_mult_val,
        input logic signed [`WIDTH-1:0] b_val
    );
        logic signed [63:0] ym, bv, y;
        bv = $signed(b_val);
`ifdef LIN_SHIFT
        ym = 64'sd0;                                            // y_mult_val is the exponent
        y  = shift_round(acc, `QSHIFT - int'(y_mult_val[4:0])) + bv;
`else
        ym = $signed({32'd0, y_mult_val});
        y  = ((acc * ym + (64'sd1 <<< (`QSHIFT - 1))) >>> `QSHIFT) + bv;
`endif
        rescale_int8 = sat16(y);
    endfunction
`endif

    logic signed [8:0]                  mul_a       [0:N_MUL9-1];
    logic signed [8:0]                  mul_b       [0:N_MUL9-1];
    logic signed [17:0]                 mul_p       [0:N_MUL9-1];

    logic signed [`HEAD_DIM*64-1:0]     q_row_full  [0:H1_ROWS-1];
    logic signed [`HEAD_DIM*64-1:0]     k_row_full  [0:H1_ROWS-1];
    logic signed [`HEAD_DIM*`WIDTH-1:0] v_row       [0:H1_ROWS-1];
    logic signed [`DFF*`WIDTH-1:0]      fc1_row     [0:FC1_ROWS-1];
    logic signed [`D*`WIDTH-1:0]        fc2_row     [0:FC2_ROWS-1];

`ifdef ATT_INT8
    // ------------------------------------------------- INT8 attention operands (ATT_INT8)
    function automatic logic signed [7:0] att_to8(input logic signed [`WIDTH-1:0] x, input int s);
        logic signed [63:0] t;
        t = shift_round(64'(x), s);
        if (t > 64'sd127)
            t = 64'sd127;
        else if (t < -64'sd127)
            t = -64'sd127;
        att_to8 = t[7:0];
    endfunction

    int nq, nk, nv;                                   // shifts of the head of the pool operation
    assign nq = (ph < `HEADS) ? int'(att8_flat[(0*`HEADS + int'(ph))*4 +: 4]) : 0;
    assign nk = (ph < `HEADS) ? int'(att8_flat[(1*`HEADS + int'(ph))*4 +: 4]) : 0;
    assign nv = (ph < `HEADS) ? int'(att8_flat[(2*`HEADS + int'(ph))*4 +: 4]) : 0;

    logic signed [7:0] q8_h [0:`T*`HEAD_DIM-1];
    logic signed [7:0] k8_h [0:`T*`HEAD_DIM-1];
    logic signed [7:0] v8_h [0:`T*`HEAD_DIM-1];
    always_comb begin
        for (int e = 0; e < `T*`HEAD_DIM; e = e + 1) begin
            q8_h[e] = att_to8($signed(q_h_r[e*64 + `FRAC +: `WIDTH]), nq);   // Q8.24 -> Q4.12 -> int8
            k8_h[e] = att_to8($signed(k_h_r[e*64 + `FRAC +: `WIDTH]), nk);
            v8_h[e] = att_to8($signed(vsel ? `ELEM(v_h_r2, e) : `ELEM(v_h_r, e)), nv);
        end
    end
`endif

    // Stage 1 of shared pool: state-controlled operand multiplexer into mul_a / mul_b.
    always_comb begin
        for (int m = 0; m < N_MUL9; m = m + 1) begin
            mul_a[m] = 9'sd0;
            mul_b[m] = 9'sd0;
        end

        case (pstate)
            S_H1_QKV: begin
                for (int r = 0; r < H1_ROWS; r = r + 1) begin
                    automatic int row_idx;
                    row_idx = (int'(ptok) + r < `T) ? (int'(ptok) + r) : 0;
`ifdef LINEAR_INT8
                    begin
                        automatic logic signed [7:0] xq_q [0:`D-1];
                        automatic logic signed [7:0] xq_k [0:`D-1];
                        automatic logic signed [7:0] xq_v [0:`D-1];
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic logic signed [`WIDTH-1:0] xv16;
                            xv16    = $signed(`ELEM(norm1_r, row_idx*`D + d));
                            xq_q[d] = quantize_int8(xv16, xm_q);
                            xq_k[d] = quantize_int8(xv16, xm_k);
                            xq_v[d] = quantize_int8(xv16, xm_v);
                        end
                        for (int j = 0; j < `HEAD_DIM; j = j + 1) begin
                            automatic int ch;
                            ch = base_d + j;
                            for (int d = 0; d < `D; d = d + 1) begin
                                automatic int idx_q, idx_k, idx_v;
                                automatic logic signed [7:0] wq8, wk8, wv8;
                                idx_q = ((r * 3 + 0) * `HEAD_DIM + j) * `D + d;
                                idx_k = ((r * 3 + 1) * `HEAD_DIM + j) * `D + d;
                                idx_v = ((r * 3 + 2) * `HEAD_DIM + j) * `D + d;
                                wq8 = $signed(`ELEM_W(wq8_flat, ch*`D + d, 8));
                                wk8 = $signed(`ELEM_W(wk8_flat, ch*`D + d, 8));
                                wv8 = $signed(`ELEM_W(wv8_flat, ch*`D + d, 8));
                                mul_a[idx_q] = {xq_q[d][7], xq_q[d]};
                                mul_b[idx_q] = {wq8[7], wq8};
                                mul_a[idx_k] = {xq_k[d][7], xq_k[d]};
                                mul_b[idx_k] = {wk8[7], wk8};
                                mul_a[idx_v] = {xq_v[d][7], xq_v[d]};
                                mul_b[idx_v] = {wv8[7], wv8};
                            end
                        end
                    end
`else
                    for (int j = 0; j < `HEAD_DIM; j = j + 1) begin
                        automatic int ch;
                        ch = base_d + j;
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic int m_q, m_k, m_v;
                            automatic logic signed [15:0] xv16, wq16, wk16, wv16;
                            xv16 = $signed(`ELEM(norm1_r, row_idx*`D + d));
                            wq16 = $signed(`ELEM(wq_flat, ch*`D + d));
                            wk16 = $signed(`ELEM(wk_flat, ch*`D + d));
                            wv16 = $signed(`ELEM(wv_flat, ch*`D + d));
                            m_q = 4 * (((r * 3 + 0) * `HEAD_DIM + j) * `D + d);
                            m_k = 4 * (((r * 3 + 1) * `HEAD_DIM + j) * `D + d);
                            m_v = 4 * (((r * 3 + 2) * `HEAD_DIM + j) * `D + d);
                            mul_a[m_q + 0] = {xv16[15], xv16[15:8]}; mul_b[m_q + 0] = {wq16[15], wq16[15:8]};
                            mul_a[m_q + 1] = {xv16[15], xv16[15:8]}; mul_b[m_q + 1] = {1'b0,     wq16[7:0]};
                            mul_a[m_q + 2] = {1'b0,     xv16[7:0]};  mul_b[m_q + 2] = {wq16[15], wq16[15:8]};
                            mul_a[m_q + 3] = {1'b0,     xv16[7:0]};  mul_b[m_q + 3] = {1'b0,     wq16[7:0]};

                            mul_a[m_k + 0] = {xv16[15], xv16[15:8]}; mul_b[m_k + 0] = {wk16[15], wk16[15:8]};
                            mul_a[m_k + 1] = {xv16[15], xv16[15:8]}; mul_b[m_k + 1] = {1'b0,     wk16[7:0]};
                            mul_a[m_k + 2] = {1'b0,     xv16[7:0]};  mul_b[m_k + 2] = {wk16[15], wk16[15:8]};
                            mul_a[m_k + 3] = {1'b0,     xv16[7:0]};  mul_b[m_k + 3] = {1'b0,     wk16[7:0]};

                            mul_a[m_v + 0] = {xv16[15], xv16[15:8]}; mul_b[m_v + 0] = {wv16[15], wv16[15:8]};
                            mul_a[m_v + 1] = {xv16[15], xv16[15:8]}; mul_b[m_v + 1] = {1'b0,     wv16[7:0]};
                            mul_a[m_v + 2] = {1'b0,     xv16[7:0]};  mul_b[m_v + 2] = {wv16[15], wv16[15:8]};
                            mul_a[m_v + 3] = {1'b0,     xv16[7:0]};  mul_b[m_v + 3] = {1'b0,     wv16[7:0]};
                        end
                    end
`endif
                end
            end

            S_H2_SCORE: begin
                for (int r = 0; r < H2_ROWS; r = r + 1) begin
                    automatic int row_idx;
                    row_idx = (int'(ptok) + r < `T) ? (int'(ptok) + r) : 0;
`ifdef ATT_INT8
                    for (int j = 0; j < `T; j = j + 1) begin
                        for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                            automatic int m;
                            automatic logic signed [7:0] a8, b8;
                            m  = (r * `T + j) * `HEAD_DIM + c;
                            a8 = q8_h[row_idx*`HEAD_DIM + c];
                            b8 = k8_h[j*`HEAD_DIM + c];
                            mul_a[m] = {a8[7], a8};
                            mul_b[m] = {b8[7], b8};
                        end
                    end
`else
                    for (int j = 0; j < `T; j = j + 1) begin
                        for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                            automatic logic signed [63:0] qv64, kv64;
                            qv64 = `ELEM_W(q_h_r, row_idx*`HEAD_DIM + c, 64);
                            kv64 = `ELEM_W(k_h_r, j*`HEAD_DIM + c, 64);
`ifdef LINEAR_INT8
                            begin
                                automatic int m_base;
                                automatic logic signed [15:0] q16, k16;
                                q16 = qv64[`FRAC + `WIDTH - 1 : `FRAC];
                                k16 = kv64[`FRAC + `WIDTH - 1 : `FRAC];
                                m_base = 4 * ((r * `T + j) * `HEAD_DIM + c);
                                mul_a[m_base + 0] = {q16[15], q16[15:8]}; mul_b[m_base + 0] = {k16[15], k16[15:8]};
                                mul_a[m_base + 1] = {q16[15], q16[15:8]}; mul_b[m_base + 1] = {1'b0,    k16[7:0]};
                                mul_a[m_base + 2] = {1'b0,    q16[7:0]};  mul_b[m_base + 2] = {k16[15], k16[15:8]};
                                mul_a[m_base + 3] = {1'b0,    q16[7:0]};  mul_b[m_base + 3] = {1'b0,    k16[7:0]};
                            end
`else
                            begin
                                automatic int m_base;
                                m_base = ((r * `T + j) * `HEAD_DIM + c) * 25;
                                for (int u = 0; u < 5; u = u + 1) begin
                                    automatic logic signed [8:0] qa;
                                    qa = (u == 4) ? {qv64[39], qv64[39:32]} : {1'b0, qv64[u*8 +: 8]};
                                    for (int v = 0; v < 5; v = v + 1) begin
                                        automatic logic signed [8:0] kb;
                                        kb = (v == 4) ? {kv64[39], kv64[39:32]} : {1'b0, kv64[v*8 +: 8]};
                                        mul_a[m_base + u*5 + v] = qa;
                                        mul_b[m_base + u*5 + v] = kb;
                                    end
                                end
                            end
`endif
                        end
                    end
`endif
                end
            end

            S_H6_PV: begin
                for (int r = 0; r < H6_ROWS; r = r + 1) begin
                    automatic int row_idx;
                    row_idx = (int'(ptok) + r < `T) ? (int'(ptok) + r) : 0;
`ifdef ATT_INT8
                    for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                        for (int t = 0; t < `T; t = t + 1) begin
                            automatic int m;
                            automatic logic [`WIDTH-1:0] p8;
                            automatic logic signed [7:0] b8;
                            m  = (r * `HEAD_DIM + c) * `T + t;
                            p8 = (`ELEM(prob_h_r, row_idx*`T + t) + `WIDTH'(16)) >> 5;   // 0 .. 128
                            b8 = v8_h[t*`HEAD_DIM + c];
                            mul_a[m] = p8[8:0];
                            mul_b[m] = {b8[7], b8};
                        end
                    end
`else
                    for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                        for (int t = 0; t < `T; t = t + 1) begin
                            automatic int m_base;
                            automatic logic signed [15:0] p16, v16;
                            p16 = $signed(`ELEM(prob_h_r, row_idx*`T + t));
                            v16 = $signed(`ELEM(v_h_r, t*`HEAD_DIM + c));
                            m_base = 4 * ((r * `HEAD_DIM + c) * `T + t);
                            mul_a[m_base + 0] = {p16[15], p16[15:8]}; mul_b[m_base + 0] = {v16[15], v16[15:8]};
                            mul_a[m_base + 1] = {p16[15], p16[15:8]}; mul_b[m_base + 1] = {1'b0,    v16[7:0]};
                            mul_a[m_base + 2] = {1'b0,    p16[7:0]};  mul_b[m_base + 2] = {v16[15], v16[15:8]};
                            mul_a[m_base + 3] = {1'b0,    p16[7:0]};  mul_b[m_base + 3] = {1'b0,    v16[7:0]};
                        end
                    end
`endif
                end
            end

            S_FC1: begin
                for (int r = 0; r < FC1_ROWS; r = r + 1) begin
                    automatic int row_idx;
                    row_idx = (int'(ptok) + r < `T) ? (int'(ptok) + r) : 0;
`ifdef LINEAR_INT8
                    begin
                        automatic logic signed [7:0] xq [0:`D-1];
                        for (int d = 0; d < `D; d = d + 1)
                            xq[d] = quantize_int8($signed(`ELEM(norm2_r, row_idx*`D + d)), xm_fc1);
                        for (int j = 0; j < `DFF; j = j + 1) begin
                            for (int d = 0; d < `D; d = d + 1) begin
                                automatic int idx;
                                automatic logic signed [7:0] w8;
                                idx = (r * `DFF + j) * `D + d;
                                w8  = $signed(`ELEM_W(fc1_w8_flat, j*`D + d, 8));
                                mul_a[idx] = {xq[d][7], xq[d]};
                                mul_b[idx] = {w8[7], w8};
                            end
                        end
                    end
`else
                    for (int j = 0; j < `DFF; j = j + 1) begin
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic int m_base;
                            automatic logic signed [15:0] xv16, w16;
                            xv16 = $signed(`ELEM(norm2_r, row_idx*`D + d));
                            w16  = $signed(`ELEM(fc1_w_flat, j*`D + d));
                            m_base = 4 * ((r * `DFF + j) * `D + d);
                            mul_a[m_base + 0] = {xv16[15], xv16[15:8]}; mul_b[m_base + 0] = {w16[15], w16[15:8]};
                            mul_a[m_base + 1] = {xv16[15], xv16[15:8]}; mul_b[m_base + 1] = {1'b0,     w16[7:0]};
                            mul_a[m_base + 2] = {1'b0,     xv16[7:0]};  mul_b[m_base + 2] = {w16[15], w16[15:8]};
                            mul_a[m_base + 3] = {1'b0,     xv16[7:0]};  mul_b[m_base + 3] = {1'b0,     w16[7:0]};
                        end
                    end
`endif
                end
            end

            S_FC2: begin
                for (int r = 0; r < FC2_ROWS; r = r + 1) begin
                    automatic int row_idx;
                    row_idx = (int'(ptok) + r < `T) ? (int'(ptok) + r) : 0;
`ifdef LINEAR_INT8
                    begin
                        automatic logic signed [7:0] xq [0:`DFF-1];
                        for (int d = 0; d < `DFF; d = d + 1)
                            xq[d] = quantize_int8($signed(`ELEM(gelu_r, row_idx*`DFF + d)), xm_fc2);
                        for (int j = 0; j < `D; j = j + 1) begin
                            for (int d = 0; d < `DFF; d = d + 1) begin
                                automatic int idx;
                                automatic logic signed [7:0] w8;
                                idx = (r * `D + j) * `DFF + d;
                                w8  = $signed(`ELEM_W(fc2_w8_flat, j*`DFF + d, 8));
                                mul_a[idx] = {xq[d][7], xq[d]};
                                mul_b[idx] = {w8[7], w8};
                            end
                        end
                    end
`else
                    for (int j = 0; j < `D; j = j + 1) begin
                        for (int d = 0; d < `DFF; d = d + 1) begin
                            automatic int m_base;
                            automatic logic signed [15:0] xv16, w16;
                            xv16 = $signed(`ELEM(gelu_r, row_idx*`DFF + d));
                            w16  = $signed(`ELEM(fc2_w_flat, j*`DFF + d));
                            m_base = 4 * ((r * `D + j) * `DFF + d);
                            mul_a[m_base + 0] = {xv16[15], xv16[15:8]}; mul_b[m_base + 0] = {w16[15], w16[15:8]};
                            mul_a[m_base + 1] = {xv16[15], xv16[15:8]}; mul_b[m_base + 1] = {1'b0,     w16[7:0]};
                            mul_a[m_base + 2] = {1'b0,     xv16[7:0]};  mul_b[m_base + 2] = {w16[15], w16[15:8]};
                            mul_a[m_base + 3] = {1'b0,     xv16[7:0]};  mul_b[m_base + 3] = {1'b0,     w16[7:0]};
                        end
                    end
`endif
                end
            end

            default: ;
        endcase
    end

    // Stage 2 of shared pool: the single physical array of 81,920 signed 9x9 multipliers.
    always_comb begin
        for (int m = 0; m < N_MUL9; m = m + 1)
            mul_p[m] = mul_a[m] * mul_b[m];
    end

    // Stage 3 of shared pool: balanced adder-tree reductions and post-accumulation scaling.
    always_comb begin
        for (int r = 0; r < H1_ROWS; r = r + 1) begin
            q_row_full[r] = '0;
            k_row_full[r] = '0;
            v_row[r]      = '0;
        end
        for (int r = 0; r < H2_ROWS; r = r + 1)
            score_rows_comb[r] = '0;
        for (int r = 0; r < H6_ROWS; r = r + 1)
            ctx_rows_comb[r] = '0;
        for (int r = 0; r < FC1_ROWS; r = r + 1)
            fc1_row[r] = '0;
        for (int r = 0; r < FC2_ROWS; r = r + 1)
            fc2_row[r] = '0;

        case (pstate)
            S_H1_QKV: begin
                for (int r = 0; r < H1_ROWS; r = r + 1) begin
                    for (int j = 0; j < `HEAD_DIM; j = j + 1) begin
                        automatic int ch;
                        automatic logic signed [63:0] terms_q [0:`D-1];
                        automatic logic signed [63:0] terms_k [0:`D-1];
                        automatic logic signed [63:0] terms_v [0:`D-1];
                        automatic logic signed [63:0] acc_q, acc_k, acc_v;
                        ch = base_d + j;
`ifdef LINEAR_INT8
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic logic signed [17:0] pq, pk, pv;
                            pq = mul_p[((r * 3 + 0) * `HEAD_DIM + j) * `D + d];
                            pk = mul_p[((r * 3 + 1) * `HEAD_DIM + j) * `D + d];
                            pv = mul_p[((r * 3 + 2) * `HEAD_DIM + j) * `D + d];
                            terms_q[d] = $signed({{46{pq[17]}}, pq});
                            terms_k[d] = $signed({{46{pk[17]}}, pk});
                            terms_v[d] = $signed({{46{pv[17]}}, pv});
                        end
                        begin
                            automatic logic signed [`WIDTH-1:0] y16_q, y16_k, y16_v;
                            acc_q = tree_sum_64(terms_q);
                            acc_k = tree_sum_64(terms_k);
                            acc_v = tree_sum_64(terms_v);
                            y16_q = rescale_int8(acc_q, `ELEM_W(ym_q_flat, ch, 32), $signed(`ELEM(bq_flat, ch)));
                            y16_k = rescale_int8(acc_k, `ELEM_W(ym_k_flat, ch, 32), $signed(`ELEM(bk_flat, ch)));
                            y16_v = rescale_int8(acc_v, `ELEM_W(ym_v_flat, ch, 32), $signed(`ELEM(bv_flat, ch)));
                            `ELEM_W(q_row_full[r], j, 64) = $signed({{48{y16_q[15]}}, y16_q}) <<< `FRAC;
                            `ELEM_W(k_row_full[r], j, 64) = $signed({{48{y16_k[15]}}, y16_k}) <<< `FRAC;
                            `ELEM(v_row[r], j)            = y16_v;
                        end
`else
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic int m_q, m_k, m_v;
                            m_q = 4 * (((r * 3 + 0) * `HEAD_DIM + j) * `D + d);
                            m_k = 4 * (((r * 3 + 1) * `HEAD_DIM + j) * `D + d);
                            m_v = 4 * (((r * 3 + 2) * `HEAD_DIM + j) * `D + d);
                            terms_q[d] = unpack_prod16(mul_p[m_q + 0], mul_p[m_q + 1], mul_p[m_q + 2], mul_p[m_q + 3]);
                            terms_k[d] = unpack_prod16(mul_p[m_k + 0], mul_p[m_k + 1], mul_p[m_k + 2], mul_p[m_k + 3]);
                            terms_v[d] = unpack_prod16(mul_p[m_v + 0], mul_p[m_v + 1], mul_p[m_v + 2], mul_p[m_v + 3]);
                        end
                        begin
                            automatic logic signed [63:0] bq64, bk64, bv64;
                            bq64  = $signed(`ELEM(bq_flat, ch));
                            bk64  = $signed(`ELEM(bk_flat, ch));
                            bv64  = $signed(`ELEM(bv_flat, ch));
                            acc_q = tree_sum_64(terms_q) + (bq64 <<< `FRAC);
                            acc_k = tree_sum_64(terms_k) + (bk64 <<< `FRAC);
                            acc_v = tree_sum_64(terms_v) + (bv64 <<< `FRAC);
                            `ELEM_W(q_row_full[r], j, 64) = acc_q;
                            `ELEM_W(k_row_full[r], j, 64) = acc_k;
                            `ELEM(v_row[r], j)            = sat16(acc_v >>> `FRAC);
                        end
`endif
                    end
                end
            end

            S_H2_SCORE: begin
                for (int r = 0; r < H2_ROWS; r = r + 1) begin
                    for (int j = 0; j < `T; j = j + 1) begin
                        automatic logic signed [63:0] terms_c [0:`HEAD_DIM-1];
                        automatic logic signed [63:0] score_acc;
`ifdef ATT_INT8
                        for (int c = 0; c < `HEAD_DIM; c = c + 1)
                            terms_c[c] = 64'(mul_p[(r * `T + j) * `HEAD_DIM + c]);
                        score_acc = tree_sum_16(terms_c);
                        `ELEM_W(score_rows_comb[r], j, `SCORE_WIDTH) = sat32(shift_round(score_acc, 14 - nq - nk));
`else
                        for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
`ifdef LINEAR_INT8
                            automatic int m_base;
                            m_base = 4 * ((r * `T + j) * `HEAD_DIM + c);
                            terms_c[c] = unpack_prod16(
                                mul_p[m_base + 0], mul_p[m_base + 1],
                                mul_p[m_base + 2], mul_p[m_base + 3]
                            ) <<< (2 * `FRAC);
`else
                            automatic int m_base;
                            automatic logic signed [63:0] p40;
                            m_base = ((r * `T + j) * `HEAD_DIM + c) * 25;
                            p40 = 64'sd0;
                            for (int u = 0; u < 5; u = u + 1) begin
                                for (int v = 0; v < 5; v = v + 1) begin
                                    if (u + v < 8) begin
                                        automatic logic signed [17:0] p_uv;
                                        automatic logic signed [63:0] p_ext;
                                        p_uv  = mul_p[m_base + u*5 + v];
                                        p_ext = $signed({{46{p_uv[17]}}, p_uv});
                                        p40   = p40 + (p_ext <<< (8 * (u + v)));
                                    end
                                end
                            end
                            terms_c[c] = p40;
`endif
                        end
                        score_acc = tree_sum_16(terms_c);
                        `ELEM_W(score_rows_comb[r], j, `SCORE_WIDTH) = sat32((score_acc >>> 36) >>> 2);
`endif
                    end
                end
            end

            S_H6_PV: begin
                for (int r = 0; r < H6_ROWS; r = r + 1) begin
                    for (int c = 0; c < `HEAD_DIM; c = c + 1) begin
                        automatic logic signed [63:0] terms_t [0:`T-1];
                        automatic logic signed [63:0] acc_pv;
`ifdef ATT_INT8
                        for (int t = 0; t < `T; t = t + 1)
                            terms_t[t] = 64'(mul_p[(r * `HEAD_DIM + c) * `T + t]);
                        acc_pv = tree_sum_50(terms_t);
                        `ELEM(ctx_rows_comb[r], c) = sat16(shift_round(acc_pv, 7 - nv));
`else
                        for (int t = 0; t < `T; t = t + 1) begin
                            automatic int m_base;
                            m_base = 4 * ((r * `HEAD_DIM + c) * `T + t);
                            terms_t[t] = unpack_prod16(
                                mul_p[m_base + 0], mul_p[m_base + 1],
                                mul_p[m_base + 2], mul_p[m_base + 3]
                            );
                        end
                        acc_pv = tree_sum_50(terms_t);
                        `ELEM(ctx_rows_comb[r], c) = sat16(acc_pv >>> `FRAC);
`endif
                    end
                end
            end

            S_FC1: begin
                for (int r = 0; r < FC1_ROWS; r = r + 1) begin
                    for (int j = 0; j < `DFF; j = j + 1) begin
                        automatic logic signed [63:0] terms_d [0:`D-1];
                        automatic logic signed [63:0] acc;
`ifdef LINEAR_INT8
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic logic signed [17:0] p;
                            p = mul_p[(r * `DFF + j) * `D + d];
                            terms_d[d] = $signed({{46{p[17]}}, p});
                        end
                        acc = tree_sum_64(terms_d);
                        `ELEM(fc1_row[r], j) = rescale_int8(acc, `ELEM_W(ym_fc1_flat, j, 32), $signed(`ELEM(fc1_b_flat, j)));
`else
                        automatic logic signed [63:0] bv64;
                        for (int d = 0; d < `D; d = d + 1) begin
                            automatic int m_base;
                            m_base = 4 * ((r * `DFF + j) * `D + d);
                            terms_d[d] = unpack_prod16(
                                mul_p[m_base + 0], mul_p[m_base + 1],
                                mul_p[m_base + 2], mul_p[m_base + 3]
                            );
                        end
                        bv64 = $signed(`ELEM(fc1_b_flat, j));
                        acc  = tree_sum_64(terms_d) + (bv64 <<< `FRAC);
                        `ELEM(fc1_row[r], j) = sat16(acc >>> `FRAC);
`endif
                    end
                end
            end

            S_FC2: begin
                for (int r = 0; r < FC2_ROWS; r = r + 1) begin
                    for (int j = 0; j < `D; j = j + 1) begin
                        automatic logic signed [63:0] terms_d [0:`DFF-1];
                        automatic logic signed [63:0] acc;
`ifdef LINEAR_INT8
                        for (int d = 0; d < `DFF; d = d + 1) begin
                            automatic logic signed [17:0] p;
                            p = mul_p[(r * `D + j) * `DFF + d];
                            terms_d[d] = $signed({{46{p[17]}}, p});
                        end
                        acc = tree_sum_128(terms_d);
                        `ELEM(fc2_row[r], j) = rescale_int8(acc, `ELEM_W(ym_fc2_flat, j, 32), $signed(`ELEM(fc2_b_flat, j)));
`else
                        automatic logic signed [63:0] bv64;
                        for (int d = 0; d < `DFF; d = d + 1) begin
                            automatic int m_base;
                            m_base = 4 * ((r * `D + j) * `DFF + d);
                            terms_d[d] = unpack_prod16(
                                mul_p[m_base + 0], mul_p[m_base + 1],
                                mul_p[m_base + 2], mul_p[m_base + 3]
                            );
                        end
                        bv64 = $signed(`ELEM(fc2_b_flat, j));
                        acc  = tree_sum_128(terms_d) + (bv64 <<< `FRAC);
                        `ELEM(fc2_row[r], j) = sat16(acc >>> `FRAC);
`endif
                    end
                end
            end

            default: ;
        endcase
    end

    // ------------------------------------------------------------------ softmax steps (H3..H5)

    // H3: subtract the row maximum, so every value is <= 0 (numerically stable softmax).
    //   Values below -8.0 (-32768) are clamped; exp(-8) is about 1 LSB.
    always_comb begin
        integer i, j;
        logic signed [63:0] maxv, sv, diff;
        centered_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            maxv = $signed(`ELEM_W(score_h_r, i*`T, `SCORE_WIDTH));
            for (j = 1; j < `T; j = j + 1) begin
                sv = $signed(`ELEM_W(score_h_r, i*`T+j, `SCORE_WIDTH));
                if (sv > maxv)
                    maxv = sv;
            end
            for (j = 0; j < `T; j = j + 1) begin
                sv = $signed(`ELEM_W(score_h_r, i*`T+j, `SCORE_WIDTH));
                diff = sv - maxv;
                if (diff < -64'sd32768)
                    diff = -64'sd32768;
                `ELEM(centered_h_comb, i*`T+j) = diff[`WIDTH-1:0];
            end
        end
    end

    // H4: exp by lookup table (Q4.12, at most 1.0 = 4096) and the sum of each row.
    always_comb begin
        integer i, j;
        logic signed [`WIDTH-1:0] exp_val;
        logic [31:0] sum_val;
        exp_h_comb = '0;
        sum_exp_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            sum_val = 32'd0;
            for (j = 0; j < `T; j = j + 1) begin
                exp_val = exp_lut_lookup($signed(`ELEM(centered_h_r, i*`T+j)));
                `ELEM(exp_h_comb, i*`T+j) = exp_val;
                sum_val = sum_val + {16'd0, exp_val};
            end
            `ELEM_W(sum_exp_h_comb, i, 32) = sum_val;
        end
    end

    // H5: P_h = (exp << 12) / row_sum, Q4.12 in [0, 1]. The division truncates.
    always_comb begin
        integer i, j;
        logic [31:0] num, den;
        prob_h_comb = '0;
        for (i = 0; i < `T; i = i + 1) begin
            den = `ELEM_W(sum_exp_h_r, i, 32);
            for (j = 0; j < `T; j = j + 1) begin
                num = {16'd0, `ELEM(exp_h_r, i*`T+j)} << `FRAC;
                if (den == 32'd0)
                    `ELEM(prob_h_comb, i*`T+j) = {`WIDTH{1'b0}};
                else
                    `ELEM(prob_h_comb, i*`T+j) = num / den;
            end
        end
    end

    // ------------------------------------------------------------------ element-wise steps
    norm_stage_50x64 u_norm1 (.x_flat(x_r), .w_flat(n1w_flat), .b_flat(n1b_flat), .y_flat(norm1_comb));
    residual_add_50x64 u_residual1 (.a_flat(x_r), .b_flat(ctx_r), .y_flat(att_out_comb));
    norm_stage_50x64 u_norm2 (.x_flat(att_out_r), .w_flat(n2w_flat), .b_flat(n2b_flat), .y_flat(norm2_comb));
    gelu_stage_50x128 u_gelu (.x_flat(fc1_r), .y_flat(gelu_comb));
    residual_add_50x64 u_residual2 (.a_flat(att_out_r), .b_flat(fc2_r), .y_flat(y_comb));

    // ------------------------------------------------------------------ state machine
    // Each state stores the result of its micro-step. Token-serial states advance tok and
    // move on after the last token row.
    always_ff @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE;
            tok <= '0;
            h_cur <= '0;
            mask_r <= '0;
            image_id_r <= 16'd0;
            x_r <= '0;
            norm1_r <= '0;
            q_h_r <= '0; k_h_r <= '0; v_h_r <= '0; v_h_r2 <= '0;
            ac <= '0;
            score_h_r <= '0; centered_h_r <= '0;
            exp_h_r <= '0; sum_exp_h_r <= '0; prob_h_r <= '0;
            ctx_r <= '0;
            att_out_r <= '0;
            norm2_r <= '0;
            fc1_r <= '0;
            gelu_r <= '0;
            fc2_r <= '0;
            y_r <= '0;
        end else begin
            case (state)
                S_IDLE: begin
                    if (in_valid) begin
                        x_r <= x_flat;
                        image_id_r <= in_image_id;
                        mask_r <= head_mask;
                        ctx_r <= '0;
                        tok <= '0;
                        state <= S_LN1;
                    end
                end
                S_LN1: begin
                    norm1_r <= norm1_comb;
                    // First kept head, or straight to residual 1 if every head of this
                    // block is pruned.
                    h_cur <= first_head;
                    ac <= '0;
`ifdef HEAD_OVERLAP
                    state <= (first_head < `HEADS) ? S_ATT : S_RES1;
`else
                    state <= (first_head < `HEADS) ? S_H1_QKV : S_RES1;
`endif
                end
                S_H1_QKV: begin
                    for (int r = 0; r < H1_ROWS; r = r + 1)
                        if (int'(tok) + r < `T) begin
                            q_h_r[(int'(tok)+r)*`HEAD_DIM*64 +: `HEAD_DIM*64] <= q_row_full[r];
                            k_h_r[(int'(tok)+r)*`HEAD_DIM*64 +: `HEAD_DIM*64] <= k_row_full[r];
                            v_h_r[(int'(tok)+r)*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH] <= v_row[r];
                        end
                    if (int'(tok) + H1_ROWS >= `T) begin
                        tok <= '0;
                        state <= S_H2_SCORE;
                    end else begin
                        tok <= tok + 7'(H1_ROWS);
                    end
                end
                S_H2_SCORE: begin
                    for (int r = 0; r < H2_ROWS; r = r + 1)
                        if (int'(tok) + r < `T)
                            score_h_r[(int'(tok)+r)*`T*`SCORE_WIDTH +: `T*`SCORE_WIDTH] <= score_rows_comb[r];
                    if (int'(tok) + H2_ROWS >= `T) begin
                        tok <= '0;
                        state <= S_H3_CENTER;
                    end else begin
                        tok <= tok + 7'(H2_ROWS);
                    end
                end
                S_H3_CENTER: begin
                    centered_h_r <= centered_h_comb;
                    state <= S_H4_EXP;
                end
                S_H4_EXP: begin
                    exp_h_r <= exp_h_comb;
                    sum_exp_h_r <= sum_exp_h_comb;
                    state <= S_H5_PROB;
                end
                S_H5_PROB: begin
                    prob_h_r <= prob_h_comb;
                    state <= S_H6_PV;
                end
                S_H6_PV: begin
                    for (int r = 0; r < H6_ROWS; r = r + 1)
                        if (int'(tok) + r < `T)
                            ctx_r[((int'(tok)+r)*`D + base_d)*`WIDTH +: `HEAD_DIM*`WIDTH] <= ctx_rows_comb[r];
                    if (int'(tok) + H6_ROWS >= `T) begin
                        tok <= '0;
                        // Next kept head, or on to residual 1 after the last one.
                        h_cur <= next_head;
                        state <= (next_head < `HEADS) ? S_H1_QKV : S_RES1;
                    end else begin
                        tok <= tok + 7'(H6_ROWS);
                    end
                end
`ifdef HEAD_OVERLAP
                S_ATT: begin
                    if (pstate == S_H1_QKV)
                        for (int r = 0; r < H1_ROWS; r = r + 1)
                            if (int'(ptok) + r < `T) begin
                                q_h_r[(int'(ptok)+r)*`HEAD_DIM*64 +: `HEAD_DIM*64] <= q_row_full[r];
                                k_h_r[(int'(ptok)+r)*`HEAD_DIM*64 +: `HEAD_DIM*64] <= k_row_full[r];
                                if (vw)
                                    v_h_r2[(int'(ptok)+r)*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH] <= v_row[r];
                                else
                                    v_h_r[(int'(ptok)+r)*`HEAD_DIM*`WIDTH +: `HEAD_DIM*`WIDTH] <= v_row[r];
                            end
                    if (pstate == S_H2_SCORE)
                        for (int r = 0; r < H2_ROWS; r = r + 1)
                            score_h_r[r*`T*`SCORE_WIDTH +: `T*`SCORE_WIDTH] <= score_rows_comb[r];
                    if (pstate == S_H6_PV)
                        for (int r = 0; r < H6_ROWS; r = r + 1)
                            ctx_r[(r*`D + base_d)*`WIDTH +: `HEAD_DIM*`WIDTH] <= ctx_rows_comb[r];
                    if (en3)
                        centered_h_r <= centered_h_comb;
                    if (en4) begin
                        exp_h_r <= exp_h_comb;
                        sum_exp_h_r <= sum_exp_h_comb;
                    end
                    if (en5)
                        prob_h_r <= prob_h_comb;
                    ac <= ac + 5'd1;
                    if (att_last)
                        state <= S_RES1;
                end
`endif
                S_RES1: begin
                    att_out_r <= att_out_comb;
                    state <= S_LN2;
                end
                S_LN2: begin
                    norm2_r <= norm2_comb;
                    state <= S_FC1;
                end
                S_FC1: begin
                    for (int r = 0; r < FC1_ROWS; r = r + 1)
                        if (int'(tok) + r < `T)
                            fc1_r[(int'(tok)+r)*`DFF*`WIDTH +: `DFF*`WIDTH] <= fc1_row[r];
                    if (int'(tok) + FC1_ROWS >= `T) begin
                        tok <= '0;
                        state <= S_GELU;
                    end else begin
                        tok <= tok + 7'(FC1_ROWS);
                    end
                end
                S_GELU: begin
                    gelu_r <= gelu_comb;
                    state <= S_FC2;
                end
                S_FC2: begin
                    for (int r = 0; r < FC2_ROWS; r = r + 1)
                        if (int'(tok) + r < `T)
                            fc2_r[(int'(tok)+r)*`D*`WIDTH +: `D*`WIDTH] <= fc2_row[r];
                    if (int'(tok) + FC2_ROWS >= `T) begin
                        tok <= '0;
                        state <= S_RES2;
                    end else begin
                        tok <= tok + 7'(FC2_ROWS);
                    end
                end
                S_RES2: begin
                    y_r <= y_comb;
                    state <= S_DONE;
                end
                S_DONE: begin
                    if (out_ready)
                        state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
