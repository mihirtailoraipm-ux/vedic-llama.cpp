// =============================================================================
// vedic_duplex_squarer.sv — Parameterized Folded Binary Duplex (Dvandvayoga) Squarer
// =============================================================================
//
// Part of vedic-llama.cpp (Milestone 3 / Step 3.4 Custom-Silicon RTL Library)
// Target hardware units: RMSNorm (sum x_i^2), LayerNorm variance, AdamW v_t = g_t^2
//
// Mathematical Foundation (Upasutra 7: Dvandvayoga / Duplex):
//   X = sum_{i=0}^{n-1} x_i * 2^i
//   X^2 = sum_{i=0}^{n-1} (x_i & x_i) * 2^{2i}
//       + sum_{0 <= i < j < n} 2 * (x_i & x_j) * 2^{i+j}
//       = sum_{i=0}^{n-1} x_i * 2^{2i}                       (0 AND gates — direct wires!)
//       + sum_{0 <= i < j < n} (x_i & x_j) * 2^{i+j+1}       (n*(n-1)/2 AND gates!)
//
// Gate-Count Reduction vs. General n x n Array Multiplier (n^2 AND gates):
//   WIDTH =  4:   6 vs  16 AND gates  (62.50% fewer AND gates!)
//   WIDTH =  8:  28 vs  64 AND gates  (56.25% fewer AND gates!)
//   WIDTH = 11:  55 vs 121 AND gates  (54.55% fewer AND gates!)
//   WIDTH = 24: 276 vs 576 AND gates  (52.08% fewer AND gates!)
//
// Exact bit-for-bit algebraic identity: sq_out == x_in * x_in for ALL inputs.
// =============================================================================

`timescale 1ns/1ps

module vedic_duplex_squarer #(
    parameter int WIDTH = 8
) (
    input  logic [WIDTH-1:0]     x_in,
    output logic [2*WIDTH-1:0]   sq_out
);
    // Diagonal terms: x_i * 2^(2i) require ZERO AND gates (pure bit placement)
    logic [2*WIDTH-1:0] diag_vec;
    always_comb begin
        diag_vec = '0;
        for (int i = 0; i < WIDTH; i++) begin
            diag_vec[2*i] = x_in[i];
        end
    end

    // Folded off-diagonal duplex partial products:
    //   For each row i in [0 .. WIDTH-2], pack all cross-terms (x_i & x_j) for j > i
    //   shifted left by (i + j + 1). Since j spans [i+1 .. WIDTH-1], bits never collide
    //   within row i! Total partial-product rows to reduce = WIDTH (1 diag + WIDTH-1 folded)
    //   with only WIDTH*(WIDTH-1)/2 total 2-input AND gates.
    logic [2*WIDTH-1:0] folded_rows [0:WIDTH-1];

    always_comb begin
        folded_rows[0] = diag_vec;
        for (int i = 0; i < WIDTH - 1; i++) begin
            folded_rows[i + 1] = '0;
            for (int j = i + 1; j < WIDTH; j++) begin
                folded_rows[i + 1][i + j + 1] = x_in[i] & x_in[j];
            end
        end
    end

    // Carry-save / adder-tree reduction of the WIDTH folded partial-product vectors
    always_comb begin
        sq_out = '0;
        for (int r = 0; r < WIDTH; r++) begin
            sq_out = sq_out + folded_rows[r];
        end
    end
endmodule
