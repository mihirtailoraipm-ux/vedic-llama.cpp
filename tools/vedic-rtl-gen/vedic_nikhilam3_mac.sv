// =============================================================================
// vedic_nikhilam3_mac.sv — Zero-Multiplier Three-Anchor Binary Nikhilam BF16 MAC
//                          with Vinculum Carry-Save Accumulator
// =============================================================================
//
// Part of vedic-llama.cpp (Milestone 3 / Step 3.4 Custom-Silicon RTL Library)
// Bit-exact match with: ggml/src/ggml-vedic/vedic-sim.c :: vedic_sim_nikhilam3_bf16_bits()
//
// Mathematical Foundation (Sutra 2: Nikhilam Navatashcaramam Dashatah):
//   For normalized mantissas Ma, Mb in [1.0, 2.0), pick nearest anchor A, B in {1.0, 1.5, 2.0}
//   purely from top 2 fraction bits:
//     top2 == 2'b00 -> anchor 1.0  (2*A = 2)
//     top2 == 2'b01 -> anchor 1.5  (2*A = 3)
//     top2 == 2'b10 -> anchor 1.5  (2*A = 3)
//     top2 == 2'b11 -> anchor 2.0  (2*A = 4)
//   Linearized Nikhilam product (ZERO hardware multipliers!):
//     Ma * Mb ~= A * Mb + B * Ma - A * B   (exact up to (Ma - A)*(Mb - B), |err| <= 4.0%, RMS 1.02%)
//   Evaluated in exact integer Q2.9 fixed-point:
//     P_q9 = 4*(A*Mb + B*Ma - A*B) in [512..2040] using ONLY shifts, one 12-bit add/sub,
//     and a 9-entry constant anchor ROM.
//
// License: MIT (matching llama.cpp / vedic-llama.cpp)
// =============================================================================

`timescale 1ns/1ps

/* verilator lint_off DECLFILENAME */
module vedic_nikhilam3_bf16_mul (
    input  logic [15:0] a_bf16,
    input  logic [15:0] b_bf16,
    output logic [31:0] prod_fp32,   // Bit-identical to vedic_sim_nikhilam3_bf16_bits()
    output logic        prod_sign,
    output logic [11:0] prod_q9,     // Raw Q2.9 unsigned mantissa in [512..2040] (0 if special)
    output logic signed [9:0] prod_exp_unb, // Unbiased exponent (ea + eb - 254)
    output logic        prod_is_zero
);
    // 1. Unpack IEEE BF16 fields
    logic        sa, sb;
    logic [7:0]  ea, eb;
    logic [6:0]  fa, fb;
    assign sa = a_bf16[15];
    assign ea = a_bf16[14:7];
    assign fa = a_bf16[6:0];
    assign sb = b_bf16[15];
    assign eb = b_bf16[14:7];
    assign fb = b_bf16[6:0];

    // Special / zero / subnormal guard (exact match to vedic-sim.c)
    logic is_zero;
    assign is_zero = (ea == 8'h00) || (eb == 8'h00) || (ea == 8'hFF) || (eb == 8'hFF);

    // 2. Implicit leading 1 -> Q1.7 mantissas in [128..255]
    logic [7:0] ma, mb;
    assign ma = {1'b1, fa};
    assign mb = {1'b1, fb};

    // 3. Top-2-bit anchor decode: 00 -> 1.0 (2), 01/10 -> 1.5 (3), 11 -> 2.0 (4)
    logic [1:0] top2_a, top2_b;
    assign top2_a = fa[6:5];
    assign top2_b = fb[6:5];

    // 4. Zero-multiplier shift-and-add partial terms (12-bit unsigned)
    //    term_a = (2*A) * 2 * mb = (4*A) * mb
    //    term_b = (2*B) * 2 * ma = (4*B) * ma
    logic [11:0] term_a, term_b, term_c;

    always_comb begin
        unique case (top2_a)
            2'b00:   term_a = {2'b00, mb, 2'b00};                       // mb << 2  (A = 1.0)
            2'b11:   term_a = {1'b0,  mb, 3'b000};                      // mb << 3  (A = 2.0)
            default: term_a = {2'b00, mb, 2'b00} + {3'b000, mb, 1'b0};  // 6 * mb   (A = 1.5)
        endcase

        unique case (top2_b)
            2'b00:   term_b = {2'b00, ma, 2'b00};                       // ma << 2  (B = 1.0)
            2'b11:   term_b = {1'b0,  ma, 3'b000};                      // ma << 3  (B = 2.0)
            default: term_b = {2'b00, ma, 2'b00} + {3'b000, ma, 1'b0};  // 6 * ma   (B = 1.5)
        endcase
    end

    // 5. Constant 9-entry ROM for term_c = (anc_a2 * anc_b2) << 7
    logic [1:0] anc_code_a, anc_code_b;
    assign anc_code_a = (top2_a == 2'b00) ? 2'd0 : ((top2_a == 2'b11) ? 2'd2 : 2'd1);
    assign anc_code_b = (top2_b == 2'b00) ? 2'd0 : ((top2_b == 2'b11) ? 2'd2 : 2'd1);

    always_comb begin
        unique case ({anc_code_a, anc_code_b})
            4'b00_00: term_c = 12'd512;   // 2 * 2 * 128
            4'b00_01: term_c = 12'd768;   // 2 * 3 * 128
            4'b00_10: term_c = 12'd1024;  // 2 * 4 * 128
            4'b01_00: term_c = 12'd768;   // 3 * 2 * 128
            4'b01_01: term_c = 12'd1152;  // 3 * 3 * 128
            4'b01_10: term_c = 12'd1536;  // 3 * 4 * 128
            4'b10_00: term_c = 12'd1024;  // 4 * 2 * 128
            4'b10_01: term_c = 12'd1536;  // 4 * 3 * 128
            4'b10_10: term_c = 12'd2048;  // 4 * 4 * 128
            default:  term_c = 12'd0;
        endcase
    end

    // Exact Q2.9 Nikhilam product in [512..2040]
    logic [11:0] p_q9;
    assign p_q9 = term_a + term_b - term_c;

    // Raw outputs for direct Vinculum Carry-Save Accumulation
    assign prod_sign    = sa ^ sb;
    assign prod_q9      = is_zero ? 12'd0 : p_q9;
    assign prod_exp_unb = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd254;
    assign prod_is_zero = is_zero;

    // 6. Exact IEEE-754 FP32 packing (matches ldexpf((float)p_q9, exp_sum - 9) bit-for-bit!)
    //    p_q9 is always in [512..2040] -> MSB is either bit 10 or bit 9 (1-mux normalize!)
    logic        msb10;
    logic [22:0] norm_frac;
    logic signed [10:0] exp_biased;

    assign msb10      = p_q9[10];
    assign norm_frac  = msb10 ? {p_q9[9:0], 13'b0} : {p_q9[8:0], 14'b0};
    assign exp_biased = $signed({3'b000, ea}) + $signed({3'b000, eb})
                      - (msb10 ? 11'sd126 : 11'sd127);

    // Subnormal & overflow handling matching IEEE-754 round-to-nearest-even
    logic [23:0] sig24;
    logic [4:0]  sub_shift;
    logic [23:0] shifted_sig;
    logic [23:0] mask_lo;
    logic        guard_bit, round_sticky, lsb_bit, round_up;
    logic [23:0] sub_rounded;

    always_comb begin
        sig24        = {1'b1, norm_frac};
        sub_shift    = 5'd0;
        shifted_sig  = 24'd0;
        mask_lo      = 24'd0;
        guard_bit    = 1'b0;
        round_sticky = 1'b0;
        lsb_bit      = 1'b0;
        round_up     = 1'b0;
        sub_rounded  = 24'd0;

        if (is_zero) begin
            prod_fp32 = 32'h0000_0000;
        end else if (exp_biased >= 11'sd255) begin
            // IEEE-754 +/- Inf
            prod_fp32 = {prod_sign, 8'hFF, 23'd0};
        end else if (exp_biased >= 11'sd1) begin
            // Normal FP32 (exact, zero rounding error!)
            prod_fp32 = {prod_sign, exp_biased[7:0], norm_frac};
        end else if (exp_biased >= -11'sd23) begin
            // Subnormal FP32 with IEEE-754 round-to-nearest-even
            sub_shift    = 5'(11'sd1 - exp_biased); // in [1..24]
            shifted_sig  = sig24 >> sub_shift;
            guard_bit    = sig24[sub_shift - 5'd1];
            if (sub_shift > 5'd1) begin
                mask_lo      = (24'd1 << (sub_shift - 5'd1)) - 24'd1;
                round_sticky = |(sig24 & mask_lo);
            end else begin
                round_sticky = 1'b0;
            end
            lsb_bit      = shifted_sig[0];
            round_up     = guard_bit && (round_sticky || lsb_bit);
            sub_rounded  = shifted_sig + {23'd0, round_up};
            if (sub_rounded[23]) begin
                // Rounded up across min-normal boundary
                prod_fp32 = {prod_sign, 8'h01, 23'd0};
            end else begin
                prod_fp32 = {prod_sign, 8'h00, sub_rounded[22:0]};
            end
        end else begin
            // Underflow to signed zero
            prod_fp32 = {prod_sign, 31'd0};
        end
    end
endmodule
/* verilator lint_on DECLFILENAME */

// =============================================================================
// Pipelined Zero-Multiplier Nikhilam-3 MAC with Vinculum Carry-Save Accumulator
//   - Stage 1: Zero-multiplier Nikhilam-3 Q2.9 product
//   - Stage 2: Redundant Vinculum (acc_pos, acc_neg) accumulation (carry-free!)
//   - Tile End: Single final subtraction acc_out = acc_pos - acc_neg
// =============================================================================
module vedic_nikhilam3_mac #(
    parameter int ACC_WIDTH = 48,   // Wide Q24.24 fixed-point super-accumulator
    parameter int FRAC_BITS = 24
) (
    input  logic                        clk,
    input  logic                        rst_n,
    input  logic                        valid_in,
    input  logic                        tile_clear,
    input  logic                        tile_done,
    input  logic [15:0]                 a_bf16,
    input  logic [15:0]                 b_bf16,
    output logic                        valid_out,
    output logic signed [ACC_WIDTH-1:0] acc_out,
    output logic [31:0]                 last_prod_fp32
);
    // Stage 1 combinational multiplier
    logic [31:0]        s1_fp32;
    logic               s1_sign;
    logic [11:0]        s1_q9;
    logic signed [9:0]  s1_exp_unb;
    logic               s1_is_zero;

    vedic_nikhilam3_bf16_mul u_mul (
        .a_bf16       (a_bf16),
        .b_bf16       (b_bf16),
        .prod_fp32    (s1_fp32),
        .prod_sign    (s1_sign),
        .prod_q9      (s1_q9),
        .prod_exp_unb (s1_exp_unb),
        .prod_is_zero (s1_is_zero)
    );

    // Stage 1 -> Stage 2 pipeline registers
    logic               r1_valid, r1_clear, r1_done;
    logic               r1_sign, r1_is_zero;
    logic [11:0]        r1_q9;
    logic signed [9:0]  r1_exp_unb;
    logic [31:0]        r1_fp32;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            r1_valid   <= 1'b0;
            r1_clear   <= 1'b0;
            r1_done    <= 1'b0;
            r1_sign    <= 1'b0;
            r1_is_zero <= 1'b1;
            r1_q9      <= 12'd0;
            r1_exp_unb <= 10'sd0;
            r1_fp32    <= 32'd0;
        end else begin
            r1_valid   <= valid_in;
            r1_clear   <= tile_clear;
            r1_done    <= tile_done;
            r1_sign    <= s1_sign;
            r1_is_zero <= s1_is_zero;
            r1_q9      <= s1_q9;
            r1_exp_unb <= s1_exp_unb;
            r1_fp32    <= s1_fp32;
        end
    end

    // Align Q2.9 product to Q(ACC_WIDTH-FRAC_BITS).FRAC_BITS
    localparam logic signed [10:0] FRAC_MINUS_9  = 11'(FRAC_BITS - 9);
    localparam logic signed [10:0] ACC_WIDTH_S11 = 11'(ACC_WIDTH);
    logic [ACC_WIDTH-1:0] aligned_mag;
    logic signed [10:0]   net_shift;
    logic [10:0]          abs_neg_shift;

    always_comb begin
        // value = r1_q9 * 2^(r1_exp_unb - 9); in FRAC_BITS scaling shift = r1_exp_unb + (FRAC_BITS - 9)
        net_shift     = {r1_exp_unb[9], r1_exp_unb} + FRAC_MINUS_9;
        abs_neg_shift = 11'(-net_shift);
        if (r1_is_zero) begin
            aligned_mag = '0;
        end else if (net_shift >= 11'sd0) begin
            if (net_shift < ACC_WIDTH_S11)
                aligned_mag = {{(ACC_WIDTH-12){1'b0}}, r1_q9} << net_shift[5:0];
            else
                aligned_mag = {1'b0, {(ACC_WIDTH-1){1'b1}}}; // saturate
        end else begin
            if (abs_neg_shift < 11'd12)
                aligned_mag = {{(ACC_WIDTH-12){1'b0}}, r1_q9} >> abs_neg_shift[3:0];
            else
                aligned_mag = '0;
        end
    end

    // Stage 2: Redundant Vinculum Signed-Digit Accumulator (positive & negative channels!)
    logic [ACC_WIDTH-1:0] acc_pos, acc_neg;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_pos        <= '0;
            acc_neg        <= '0;
            acc_out        <= '0;
            valid_out      <= 1'b0;
            last_prod_fp32 <= 32'd0;
        end else begin
            last_prod_fp32 <= r1_fp32;
            valid_out      <= r1_done;

            if (r1_clear) begin
                acc_pos <= (r1_valid && !r1_sign) ? aligned_mag : '0;
                acc_neg <= (r1_valid &&  r1_sign) ? aligned_mag : '0;
            end else if (r1_valid) begin
                if (!r1_sign)
                    acc_pos <= acc_pos + aligned_mag;
                else
                    acc_neg <= acc_neg + aligned_mag;
            end

            // Single de-vinculation subtraction ONLY when tile_done asserts
            if (r1_done) begin
                if (r1_clear)
                    acc_out <= (r1_valid && !r1_sign) ? $signed(aligned_mag) :
                               (r1_valid &&  r1_sign) ? -$signed(aligned_mag) : '0;
                else if (r1_valid)
                    acc_out <= $signed(acc_pos + (!r1_sign ? aligned_mag : '0))
                             - $signed(acc_neg + ( r1_sign ? aligned_mag : '0));
                else
                    acc_out <= $signed(acc_pos) - $signed(acc_neg);
            end
        end
    end
endmodule
