// SPDX-FileCopyrightText: Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// Six stages. All DSP inputs are unsigned 16-bit limbs. Register both
// the products and the DSP outputs before combining the cross terms.
module pilot_mul (
    input logic clk,
    input logic [31:0] a, b,
    output logic [63:0] product
);
    logic [31:0] x, y, ll, lh, hl, hh, ll_q, lh_q, hl_q, hh_q;
    logic [32:0] cross_sum, low;
    logic [63:0] diagonal;
    logic [31:0] upper;
    logic [16:0] offset;

    always_ff @(posedge clk) begin
        x <= a;
        y <= b;
        ll <= x[15:0] * y[15:0];
        lh <= x[15:0] * y[31:16];
        hl <= x[31:16] * y[15:0];
        hh <= x[31:16] * y[31:16];
        ll_q <= ll;
        lh_q <= lh;
        hl_q <= hl;
        hh_q <= hh;
        diagonal <= {hh_q, ll_q};
        cross_sum <= {1'b0, lh_q} + {1'b0, hl_q};
        low <= {1'b0, diagonal[31:0]} + {1'b0, cross_sum[15:0], 16'b0};
        upper <= diagonal[63:32];
        offset <= cross_sum[32:16];
        product <= {upper + 32'(offset) + 32'(low[32]), low[31:0]};
    end
endmodule
