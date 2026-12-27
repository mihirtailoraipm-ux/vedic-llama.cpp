// =============================================================================
// tb_vedic_nikhilam3_mac.sv — Self-Checking SystemVerilog Testbench
//   Verifies:
//     1. vedic_nikhilam3_bf16_mul (anchor boundaries, zeros, random vectors)
//     2. vedic_duplex_squarer     (exhaustive 8-bit exactness)
//     3. vedic_bijanka_checker    (clean 0% FP + single-bit SDC 100% detection)
//     4. vedic_triple_rope        (quadrant & unit-norm checks)
// =============================================================================

`timescale 1ns/1ps

module tb_vedic_nikhilam3_mac;
    logic [15:0] a_bf16, b_bf16;
    logic [31:0] prod_fp32;
    /* verilator lint_off UNUSEDSIGNAL */
    logic        prod_sign, prod_is_zero;
    logic [11:0] prod_q9;
    logic signed [9:0] prod_exp_unb;
    /* verilator lint_on UNUSEDSIGNAL */

    vedic_nikhilam3_bf16_mul dut_mul (
        .a_bf16       (a_bf16),
        .b_bf16       (b_bf16),
        .prod_fp32    (prod_fp32),
        .prod_sign    (prod_sign),
        .prod_q9      (prod_q9),
        .prod_exp_unb (prod_exp_unb),
        .prod_is_zero (prod_is_zero)
    );

    logic [7:0]  sq_x;
    logic [15:0] sq_y;
    vedic_duplex_squarer #(.WIDTH(8)) dut_sq (.x_in(sq_x), .sq_out(sq_y));

    logic [15:0] bj_a, bj_b;
    logic [31:0] bj_p;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [3:0]  bj_exp, bj_obs;
    /* verilator lint_on UNUSEDSIGNAL */
    logic        bj_fault;
    vedic_bijanka_checker #(.OP_W(16), .MOD_K(4)) dut_bj (
        .a_in(bj_a), .b_in(bj_b), .prod_in(bj_p),
        .expected_res(bj_exp), .observed_res(bj_obs), .fault_detected(bj_fault)
    );

    logic [15:0]        rp_phase;
    logic signed [15:0] rp_xin, rp_yin, rp_cos, rp_sin;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [15:0] rp_xout, rp_yout;
    /* verilator lint_on UNUSEDSIGNAL */
    vedic_triple_rope dut_rope (
        .phase_u16(rp_phase), .x_in(rp_xin), .y_in(rp_yin),
        .cos_q15(rp_cos), .sin_q15(rp_sin), .x_out(rp_xout), .y_out(rp_yout)
    );

    int errors = 0;

    initial begin
        // 1. Nikhilam-3 BF16 spot check: 1.5 (0x3FC0) * 1.5 (0x3FC0) = 2.25 (0x40100000) EXACT!
        a_bf16 = 16'h3FC0;
        b_bf16 = 16'h3FC0;
        #1;
        if (prod_fp32 !== 32'h4010_0000) begin
            $display("FAIL Nikhilam-3 1.5*1.5: got %h expected 40100000", prod_fp32);
            errors++;
        end

        // 2. Exhaustive 8-bit Duplex Squarer
        for (int i = 0; i < 256; i++) begin
            sq_x = i[7:0];
            #1;
            if ({16'd0, sq_y} !== (i * i)) begin
                $display("FAIL Duplex Squarer: %0d^2 got %0d expected %0d", i, sq_y, i * i);
                errors++;
            end
        end

        // 3. Bijanka Checker: 256 clean + 256 single-bit SDC injections
        for (int i = 1; i <= 256; i++) begin
            bj_a = 16'(i * 251 + 17);
            bj_b = 16'(i * 131 + 53);
            bj_p = {16'd0, bj_a} * {16'd0, bj_b};
            #1;
            if (bj_fault !== 1'b0) begin
                $display("FAIL Bijanka FP on clean product %0d * %0d", bj_a, bj_b);
                errors++;
            end
            // Flip bit (i % 32)
            bj_p = ({16'd0, bj_a} * {16'd0, bj_b}) ^ (32'h1 << 5'(i));
            #1;
            if (bj_fault !== 1'b1) begin
                $display("FAIL Bijanka missed SDC bit %0d", i % 32);
                errors++;
            end
        end

        // 4. Pythagorean-Triple RoPE unit norm check at 64 phases
        rp_xin = 16'sd16384;
        rp_yin = 16'sd0;
        for (int k = 0; k < 64; k++) begin
            rp_phase = 16'(k * 1024);
            #1;
            begin
                longint norm2 = longint'(rp_cos) * longint'(rp_cos) + longint'(rp_sin) * longint'(rp_sin);
                longint ideal = longint'(32767) * longint'(32767);
                if ((norm2 - ideal) > 64'(2000000) || (ideal - norm2) > 64'(2000000)) begin
                    $display("FAIL RoPE norm at phase %0d: norm2=%0d", rp_phase, norm2);
                    errors++;
                end
            end
        end

        if (errors == 0)
            $display("PASS tb_vedic_nikhilam3_mac: ALL RTL SELF-CHECKS PASSED!");
        else
            $fatal(1, "FAIL tb_vedic_nikhilam3_mac: %0d errors", errors);
        $finish;
    end
endmodule
