// =============================================================================
// vedic_bijanka_checker.sv — Parameterized Binary Bijanka (Digital Root) Residue Checker
// =============================================================================
//
// Part of vedic-llama.cpp (Milestone 3 / Step 3.4 Custom-Silicon RTL Library)
//
// Mathematical Foundation (Bijanka / Casting-Out-Nines generalized to base 2^K):
//   In binary, modulo M = (2^K - 1) is the exact digital root in radix 2^K!
//   Because 2^K == 1 (mod 2^K - 1), computing X mod (2^K - 1) requires ZERO dividers:
//   simply sum K-bit chunks of X with end-around carry!
//
//   For any multiplier/ALU producing P = A * B:
//     res(P) MUST EQUAL res(res(A) * res(B))  mod (2^K - 1)
//   Any single-bit flip in P shifts P by +/- 2^b, and since gcd(2^b, 2^K - 1) == 1,
//   2^b != 0 (mod 2^K - 1) ALWAYS -> 100.0% SINGLE-BIT FAULT DETECTION!
// =============================================================================

`timescale 1ns/1ps

/* verilator lint_off DECLFILENAME */
module vedic_bijanka_reduce #(
    parameter int IN_W  = 32,
    parameter int MOD_K = 4   // Modulus M = 2^MOD_K - 1 (e.g. K=4 -> mod 15, K=8 -> mod 255)
) (
    input  logic [IN_W-1:0]  val_in,
    output logic [MOD_K-1:0] res_out  // Canonical residue in [0 .. 2^MOD_K - 2]
);
    localparam int NUM_CHUNKS = (IN_W + MOD_K - 1) / MOD_K;
    localparam logic [MOD_K-1:0] MOD_VAL = {MOD_K{1'b1}}; // 2^K - 1

    // End-around-carry iterative reduction over K-bit chunks
    logic [MOD_K:0]   acc;
    logic [MOD_K-1:0] chunk;

    always_comb begin
        acc = '0;
        for (int c = 0; c < NUM_CHUNKS; c++) begin
            chunk = '0;
            for (int b = 0; b < MOD_K; b++) begin
                if (c * MOD_K + b < IN_W)
                    chunk[b] = val_in[c * MOD_K + b];
            end
            acc = {1'b0, acc[MOD_K-1:0]} + {1'b0, chunk};
            // End-around carry: if acc >= 2^K, wrap carry back into bit 0
            if (acc[MOD_K])
                acc = {1'b0, acc[MOD_K-1:0]} + {{MOD_K{1'b0}}, 1'b1};
            // Normalize (2^K - 1) -> 0
            if (acc[MOD_K-1:0] == MOD_VAL)
                acc = '0;
        end
        res_out = acc[MOD_K-1:0];
    end
endmodule
/* verilator lint_on DECLFILENAME */

module vedic_bijanka_checker #(
    parameter int OP_W  = 16,
    parameter int MOD_K = 4   // mod 15 (only 4-bit checker ALU!) or mod 255 (K=8)
) (
    input  logic [OP_W-1:0]     a_in,
    input  logic [OP_W-1:0]     b_in,
    input  logic [2*OP_W-1:0]   prod_in,        // Observed multiplier output (possibly SDC-corrupted)
    output logic [MOD_K-1:0]    expected_res,
    output logic [MOD_K-1:0]    observed_res,
    output logic                fault_detected  // High iff res(prod_in) != res(res(a)*res(b))
);
    logic [MOD_K-1:0]   res_a, res_b;
    logic [2*MOD_K-1:0] res_prod_raw;

    vedic_bijanka_reduce #(.IN_W(OP_W),     .MOD_K(MOD_K)) u_red_a (.val_in(a_in),         .res_out(res_a));
    vedic_bijanka_reduce #(.IN_W(OP_W),     .MOD_K(MOD_K)) u_red_b (.val_in(b_in),         .res_out(res_b));
    vedic_bijanka_reduce #(.IN_W(2*OP_W),   .MOD_K(MOD_K)) u_red_p (.val_in(prod_in),      .res_out(observed_res));

    assign res_prod_raw = res_a * res_b;

    vedic_bijanka_reduce #(.IN_W(2*MOD_K),  .MOD_K(MOD_K)) u_red_e (.val_in(res_prod_raw), .res_out(expected_res));

    assign fault_detected = (expected_res != observed_res);
endmodule
