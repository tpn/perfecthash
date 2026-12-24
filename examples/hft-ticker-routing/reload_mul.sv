// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Unsigned 32x32, six edges from registered operands to result.
// Keep each 16x16 product within one DSP, with two product registers.
module reload_mul #(
    parameter bit HIGH = 0,
    parameter integer OUT_BITS = 32
) (
    input logic clk,
    input logic [31:0] a, b,
    output logic [OUT_BITS-1:0] result
);
    logic [31:0] ll_m, ll_p, lh_m, lh_p, hl_m, hl_p, hh_m, hh_p;
    logic [32:0] cross_sum;
    logic [31:0] ll_q, ll_qq, hh_q, upper, upper_q;
    logic [32:0] lower;
    logic [15:0] cross_low;

    always_ff @(posedge clk) begin
        ll_m <= a[15:0]  * b[15:0];
        hl_m <= a[31:16] * b[15:0];
        lh_m <= a[15:0]  * b[31:16];
        hh_m <= a[31:16] * b[31:16];

        ll_p <= ll_m;
        hl_p <= hl_m;
        lh_p <= lh_m;
        hh_p <= hh_m;

        cross_sum <= {1'b0, hl_p} + {1'b0, lh_p};
        ll_q <= ll_p;
        hh_q <= hh_p;

        upper <= hh_q + {15'b0, cross_sum[32:16]};
        cross_low <= cross_sum[15:0];
        ll_qq <= ll_q;

        lower <= {1'b0, ll_qq} + {1'b0, cross_low, 16'b0};
        upper_q <= upper;

        result <= OUT_BITS'(HIGH ? upper_q + {31'b0, lower[32]} : lower[31:0]);
    end
endmodule
