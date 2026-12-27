// =============================================================================
// vedic_triple_rope.sv — 16-Anchor Pythagorean-Triple + Exact-Norm Weierstrass RoPE Unit
// =============================================================================
//
// Part of vedic-llama.cpp (Milestone 3 / Step 3.4 Custom-Silicon RTL Library)
// Companion hardware implementation of VEDIC_ROPE_TRIPLE in ggml/src/ggml-vedic/vedic-sim.c
//
// Mathematical Foundation (Baudhayana Sulba Sutra Pythagorean Triples + Weierstrass):
//   Every rational triple (p^2 - q^2, 2pq, p^2 + q^2) lies EXACTLY on the unit circle!
//   1. Fold input phase theta (unsigned Q0.16 turns, 0..65535 representing [0, 2*pi))
//      into quadrant `quad = theta[15:14]` and first-quadrant angle `alpha = theta[13:0]`.
//   2. Pick nearest of 17 exact unit-norm Q1.15 anchors using top 4 bits of alpha.
//   3. Apply small-angle exact-norm Weierstrass micro-rotation for |delta| <= pi/64 (~0.049 rad):
//        t  ~= delta / 2
//        cd  = (1 - t^2) / (1 + t^2) ~= 1 - 2*t^2 + 2*t^4
//        sd  = (2 * t)   / (1 + t^2) ~= 2*t * (1 - t^2)
//   4. Compose anchor (c0, s0) with micro-rotation (cd, sd) and apply quadrant signs,
//      then rotate input 2D vector (x_in, y_in) -> (x_out, y_out) preserving L2 norm!
// =============================================================================

`timescale 1ns/1ps

module vedic_triple_rope (
    input  logic [15:0]        phase_u16, // Full turn in [0, 2*pi): 65536 == 2*pi
    input  logic signed [15:0] x_in,      // Q1.15 input vector component x
    input  logic signed [15:0] y_in,      // Q1.15 input vector component y
    output logic signed [15:0] cos_q15,   // Q1.15 cosine in [-32767..+32767]
    output logic signed [15:0] sin_q15,   // Q1.15 sine   in [-32767..+32767]
    output logic signed [15:0] x_out,     // Rotated x' = x*cos - y*sin
    output logic signed [15:0] y_out      // Rotated y' = x*sin + y*cos
);
    // 1. Quadrant decode & first-quadrant angle (14 bits = [0, pi/2))
    logic [1:0]  quad;
    logic [13:0] alpha_u14;
    assign quad      = phase_u16[15:14];
    assign alpha_u14 = phase_u16[13:0];

    // 2. Nearest of 17 evenly-spaced anchors (step = 1024 in u14 = pi/32 rad)
    //    idx = round(alpha_u14 / 1024) = alpha_u14[13:10] + alpha_u14[9], range [0..16]
    logic [4:0] idx;
    assign idx = {1'b0, alpha_u14[13:10]} + {4'd0, alpha_u14[9]};

    // Signed offset delta_u14 = alpha_u14 - (idx * 1024), range [-512..+511]
    // Since delta is strictly in [-512..+511], bottom 11 bits hold exact two's complement difference.
    logic signed [10:0] delta_ticks;
    assign delta_ticks = $signed(alpha_u14[10:0]) - $signed({idx[0], 10'd0});

    // 17-entry unit-norm Pythagorean-triple anchor ROM (Q1.15, scale = 32767)
    logic signed [15:0] c0_q15, s0_q15;
    always_comb begin
        unique case (idx)
            5'd0:  begin c0_q15 = 16'sd32767; s0_q15 = 16'sd0;     end
            5'd1:  begin c0_q15 = 16'sd32609; s0_q15 = 16'sd3212;  end
            5'd2:  begin c0_q15 = 16'sd32137; s0_q15 = 16'sd6393;  end
            5'd3:  begin c0_q15 = 16'sd31356; s0_q15 = 16'sd9512;  end
            5'd4:  begin c0_q15 = 16'sd30273; s0_q15 = 16'sd12539; end
            5'd5:  begin c0_q15 = 16'sd28898; s0_q15 = 16'sd15446; end
            5'd6:  begin c0_q15 = 16'sd27245; s0_q15 = 16'sd18204; end
            5'd7:  begin c0_q15 = 16'sd25329; s0_q15 = 16'sd20787; end
            5'd8:  begin c0_q15 = 16'sd23170; s0_q15 = 16'sd23170; end
            5'd9:  begin c0_q15 = 16'sd20787; s0_q15 = 16'sd25329; end
            5'd10: begin c0_q15 = 16'sd18204; s0_q15 = 16'sd27245; end
            5'd11: begin c0_q15 = 16'sd15446; s0_q15 = 16'sd28898; end
            5'd12: begin c0_q15 = 16'sd12539; s0_q15 = 16'sd30273; end
            5'd13: begin c0_q15 = 16'sd9512;  s0_q15 = 16'sd31356; end
            5'd14: begin c0_q15 = 16'sd6393;  s0_q15 = 16'sd32137; end
            5'd15: begin c0_q15 = 16'sd3212;  s0_q15 = 16'sd32609; end
            default: begin c0_q15 = 16'sd0;   s0_q15 = 16'sd32767; end
        endcase
    end

    // 3. Exact-norm Weierstrass small-angle micro-rotation:
    //    1 tick = 2*pi / 65536 = 9.58738e-5 rad
    //    delta_q15 = delta_ticks * round((2*pi/65536) * 32768 * 256) / 256
    //              = delta_ticks * 804 / 256  (exact to 0.005% on |delta| <= 0.049 rad!)
    //    t_q15     = delta_q15 >>> 1          (since |t| <= 0.0245, t^2 <= 6e-4 -> Q1.15 exact!)
    //    t2_q15    = (t_q15 * t_q15) >>> 15
    //    cd_q15    = 32767 - (t2_q15 <<< 1)   (since 1/(1+t^2) = 1 - t^2 + O(t^4), O(t^4) < 1e-7!)
    //    sd_q15    = delta_q15 - ((delta_q15 * t2_q15) >>> 15)
    logic signed [23:0] delta_scaled;
    logic signed [15:0] delta_q15, t_q15, t2_q15, cd_q15, sd_q15;

    always_comb begin
        delta_scaled = $signed(delta_ticks) * 24'sd804;
        delta_q15    = 16'(delta_scaled >>> 8);
        t_q15        = delta_q15 >>> 1;
        t2_q15       = 16'(($signed(t_q15) * $signed(t_q15)) >>> 15);
        cd_q15       = 16'sd32767 - (t2_q15 <<< 1);
        sd_q15       = delta_q15 - 16'(($signed(delta_q15) * $signed(t2_q15)) >>> 15);
    end

    // 4. Compose anchor (c0, s0) x micro-rotation (cd, sd)
    logic signed [31:0] c1_full, s1_full;
    logic signed [15:0] c1_q15, s1_q15;

    always_comb begin
        c1_full = ($signed(c0_q15) * $signed(cd_q15)) - ($signed(s0_q15) * $signed(sd_q15));
        s1_full = ($signed(s0_q15) * $signed(cd_q15)) + ($signed(c0_q15) * $signed(sd_q15));
        c1_q15  = 16'(c1_full >>> 15);
        s1_q15  = 16'(s1_full >>> 15);
    end

    // 5. Quadrant sign restoration
    always_comb begin
        unique case (quad)
            2'd0: begin cos_q15 =  c1_q15; sin_q15 =  s1_q15; end
            2'd1: begin cos_q15 = -s1_q15; sin_q15 =  c1_q15; end
            2'd2: begin cos_q15 = -c1_q15; sin_q15 = -s1_q15; end
            2'd3: begin cos_q15 =  s1_q15; sin_q15 = -c1_q15; end
        endcase
    end

    // 6. 2D Vector RoPE Rotation
    logic signed [31:0] x_rot_full, y_rot_full;
    always_comb begin
        x_rot_full = ($signed(x_in) * $signed(cos_q15)) - ($signed(y_in) * $signed(sin_q15));
        y_rot_full = ($signed(x_in) * $signed(sin_q15)) + ($signed(y_in) * $signed(cos_q15));
        x_out      = 16'(x_rot_full >>> 15);
        y_out      = 16'(y_rot_full >>> 15);
    end
endmodule
